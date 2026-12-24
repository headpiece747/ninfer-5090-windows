#!/usr/bin/env python3
"""Mechanically enforce Windows/MSVC portability and runtime-safety invariants.

Replaces prose-only rules from AGENTS.md (MSVC __int128/setenv/prefetch/fadvise guards,
PowerShell Set-Content UTF-8 BOM hazard, dangling string_view temporaries, POST_BUILD DLL
staging for ninfer_ops, and slotted KV store_value() usage in materialize_nvfp4.cu).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

REPO = Path(__file__).resolve().parents[2]

CPP_EXTS = {".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".inl"}
PS_EXTS = {".ps1", ".cmd", ".bat", ".yml", ".yaml"}
EXEMPT_INT128_FILES = {Path("src/core/uint128.h")}
EXEMPT_POSIX_FILES = {Path("src/distributed/launch.cpp")}

INT128_RE = re.compile(r"\b(?:unsigned\s+)?__int128\b")
SETENV_RE = re.compile(r"\bsetenv\s*\(")
POSIX_FADVISE_RE = re.compile(r"\bposix_fadvise\s*\(")
BUILTIN_PREFETCH_RE = re.compile(r"\b__builtin_prefetch\s*\(")
SET_CONTENT_UTF8_RE = re.compile(r"Set-Content\b[^\r\n]*-Encoding\s+utf8\b", re.IGNORECASE)
DANGLING_SV_RE = re.compile(
    r"\bstd::string_view\s+\w+\s*=\s*(?:trim\s*\(\s*render_content|std::string\s*\()"
)
IF_GUARD_RE = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef)\b")
WIN_GUARD_RE = re.compile(r"_WIN32|_MSC_VER")
ELSE_RE = re.compile(r"^\s*#\s*(?:else|elif)\b")
ENDIF_RE = re.compile(r"^\s*#\s*endif\b")


def _strip_cpp_comment(line: str) -> str:
    idx = line.find("//")
    return line[:idx] if idx != -1 else line


def scan_cpp_file(path: Path, text: str) -> list[str]:
    """Return portability/safety violations for a single C++/CUDA source file."""
    if (
        "__int128" not in text
        and "setenv" not in text
        and "posix_fadvise" not in text
        and "__builtin_prefetch" not in text
        and "string_view" not in text
    ):
        return []
    violations: list[str] = []
    # Track preprocessor guard stack: each entry is (win_guard, else_branch, inverted)
    guard_stack: list[tuple[bool, bool, bool]] = []

    def _in_non_windows_branch() -> bool:
        for is_win, in_else, is_inv in guard_stack:
            if not is_win:
                continue
            # `#ifndef _WIN32` / `#if !defined(_WIN32)` -> non-windows in if-branch, windows in else
            # `#ifdef _WIN32` / `#ifdef _MSC_VER` -> windows in if-branch, non-windows in else
            if (is_inv and not in_else) or (not is_inv and in_else):
                return True
        return False

    for lineno, raw_line in enumerate(text.splitlines(), 1):
        if IF_GUARD_RE.match(raw_line):
            is_win = bool(WIN_GUARD_RE.search(raw_line))
            is_inv = bool(
                re.search(r"^\s*#\s*ifndef\b|!\s*defined\s*\(", raw_line)
            )
            guard_stack.append((is_win, False, is_inv))
            continue
        if ELSE_RE.match(raw_line) and guard_stack:
            is_win, _, is_inv = guard_stack[-1]
            guard_stack[-1] = (is_win, True, is_inv)
            continue
        if ENDIF_RE.match(raw_line) and guard_stack:
            guard_stack.pop()
            continue

        code = _strip_cpp_comment(raw_line)
        if not code.strip():
            continue

        if INT128_RE.search(code) and path not in EXEMPT_INT128_FILES:
            violations.append(f"{path}:{lineno}: uses __int128 (use ninfer::Uint128)")
        if path not in EXEMPT_POSIX_FILES:
            if SETENV_RE.search(code) and not _in_non_windows_branch():
                violations.append(f"{path}:{lineno}: unguarded setenv() (guard with _WIN32 / _putenv_s)")
            if POSIX_FADVISE_RE.search(code) and not _in_non_windows_branch():
                violations.append(f"{path}:{lineno}: unguarded posix_fadvise() (guard with #ifndef _WIN32)")
            if BUILTIN_PREFETCH_RE.search(code) and not _in_non_windows_branch():
                violations.append(
                    f"{path}:{lineno}: unguarded __builtin_prefetch() (guard with _MSC_VER / _mm_prefetch)"
                )
        if DANGLING_SV_RE.search(code):
            violations.append(f"{path}:{lineno}: std::string_view bound to temporary")
    return violations


def check_cmake_dll_staging(repo: Path) -> list[str]:
    """Verify ninfer_ops SHARED library stages its DLL beside executables on Windows."""
    ops_cmake = repo / "src" / "ops" / "CMakeLists.txt"
    if not ops_cmake.exists():
        return []
    text = ops_cmake.read_text(encoding="utf-8", errors="replace")
    if "add_library(ninfer_ops SHARED" in text and (
        "POST_BUILD" not in text or "copy_if_different" not in text
    ):
        return ["src/ops/CMakeLists.txt: ninfer_ops SHARED missing POST_BUILD copy_if_different"]
    return []


def check_kv_store_value(repo: Path) -> list[str]:
    """Verify materialize_nvfp4.cu writes V-cache via store_value()."""
    target = repo / "src" / "ops" / "kv_cache" / "context_materialize" / "materialize_nvfp4.cu"
    if not target.exists():
        return []
    text = target.read_text(encoding="utf-8", errors="replace")
    if "store_value(" not in text:
        return [
            "src/ops/kv_cache/context_materialize/materialize_nvfp4.cu: "
            "must write slotted V-cache through store_value()"
        ]
    return []


def run_checks(repo: Path) -> list[str]:
    """Run all portability and safety checks across the repository."""
    violations: list[str] = []
    for root_name in ("src", "tests", "include"):
        root = repo / root_name
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.suffix.lower() in CPP_EXTS and p.is_file():
                rel = p.relative_to(repo)
                violations.extend(scan_cpp_file(rel, p.read_text(encoding="utf-8", errors="replace")))

    for root_name in ("tools", ".github"):
        root = repo / root_name
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.suffix.lower() in PS_EXTS and p.is_file():
                text = p.read_text(encoding="utf-8", errors="replace")
                if "set-content" not in text.lower():
                    continue
                for lineno, line in enumerate(text.splitlines(), 1):
                    if SET_CONTENT_UTF8_RE.search(line):
                        violations.append(
                            f"{p.relative_to(repo)}:{lineno}: "
                            "PowerShell Set-Content -Encoding utf8 writes a BOM; use WriteAllText"
                        )

    violations.extend(check_cmake_dll_staging(repo))
    violations.extend(check_kv_store_value(repo))
    return violations


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=REPO)
    args = parser.parse_args()
    violations = run_checks(args.repo)
    if violations:
        print(f"FAIL: {len(violations)} Windows portability/safety violation(s):", file=sys.stderr)
        for v in violations[:40]:
            print(f"  {v}", file=sys.stderr)
        return 1
    print(f"  windows portability: ok ({args.repo})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
