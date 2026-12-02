"""Tests for check_port_delta schema/drop classification and check_upstream_merge scanning."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "release"))

from check_port_delta import classify_stale, validate_baseline_schema  # noqa: E402
import check_port_delta  # noqa: E402
from check_upstream_merge import _collect_hazards, scan_diff_hazards  # noqa: E402


def test_validate_baseline_schema_rejects_prose_review_and_empty_reason() -> None:
    bad = {
        "paths": {
            "a.cpp": {"status": "M", "disposition": "windows", "review": "prose review", "reason": "ok"},
            "b.cpp": {"status": "M", "disposition": "product", "review": "product", "reason": "   "},
            "c.cpp": {"status": "M", "disposition": "windows", "review": "windows", "reason": "valid"},
        }
    }
    errors = validate_baseline_schema(bad)
    assert len(errors) == 2
    assert "a.cpp: invalid `review`" in errors[0]
    assert "b.cpp: `review` is 'product' but `reason` is empty" in errors[1]

    good = {"paths": {"c.cpp": {"status": "M", "disposition": "windows", "review": "windows", "reason": "valid"}}}
    assert validate_baseline_schema(good) == []


def test_scan_diff_hazards_catches_windows_and_cmake_triggers() -> None:
    diff = "\n".join([
        "+++ b/include/ninfer/types.h",
        "+struct Foo {};",
        "+++ b/src/runtime/foo.cpp",
        "-#ifdef _WIN32",
        "+unsigned __int128 total = 0;",
        "+struct tm out; gmtime_r(&t, &out);",
        "+++ b/tests/models/qwen3_5/test_new_real.cpp",
        "+#include <dlfcn.h>",
        "+++ b/tests/models/qwen3_5/tests.cmake",
        "+add_test(NAME ninfer_qwen3_5_new_real_test COMMAND ninfer_qwen3_5_new_real_test)",
        "-ninfer_add_test(ninfer_qwen3_5_old_real_test SOURCES test_old_real.cpp)",
        "+++ b/tools/release/new_tool.py",
        "+subprocess.run(['git', 'status'], text=True, check=False)",
    ])
    hazards, tests, triggers = scan_diff_hazards(diff)
    kinds = {(h.path, h.kind) for h in hazards}
    assert ("src/runtime/foo.cpp", "int128") in kinds
    assert ("src/runtime/foo.cpp", "posix_call") in kinds
    assert ("tests/models/qwen3_5/test_new_real.cpp", "dlfcn") in kinds
    assert ("tools/release/new_tool.py", "subprocess_encoding") in kinds
    assert tests["added_tests"] == ["ninfer_qwen3_5_new_real_test"]
    assert tests["removed_tests"] == ["ninfer_qwen3_5_old_real_test"]
    assert any("include/ninfer/types.h" in t for t in triggers)


def test_collect_hazards_ast_catches_multiline_subprocess_call() -> None:
    sources = {
        "tools/release/multi.py": (
            "import subprocess\n"
            "subprocess.call(\n"
            "    ['git', 'status'],\n"
            "    text=True,\n"
            ")\n"
        )
    }
    hazards, _, _ = _collect_hazards("", ["tools/release/multi.py"], lambda p: sources.get(p, ""))
    assert [(h.path, h.kind) for h in hazards] == [("tools/release/multi.py", "subprocess_encoding")]


def test_classify_stale_distinguishes_converged_vs_dropped(monkeypatch) -> None:
    monkeypatch.setattr(
        "check_port_delta.git",
        lambda *args: "src/dropped.cpp\n",
    )
    converged, dropped = classify_stale(["src/converged.cpp", "src/dropped.cpp"], "HEAD")
    assert converged == ["src/converged.cpp"]
    assert dropped == ["src/dropped.cpp"]


def test_lost_since_invokes_check_without_explicit_check_flag(monkeypatch) -> None:
    called: list[str | None] = []
    monkeypatch.setattr(sys, "argv", ["check_port_delta.py", "--lost-since", "pre-merge-1234"])
    monkeypatch.setattr("check_port_delta.collect", lambda against: [])
    monkeypatch.setattr("check_port_delta.divergences", lambda entries: {})

    class _Done:
        returncode = 0
        stdout = "deadbeef"
        stderr = ""

    monkeypatch.setattr("check_port_delta.subprocess.run", lambda *a, **kw: _Done())

    def _fake_check(paths, against, *, lost_since=None):
        called.append(lost_since)
        return 1

    monkeypatch.setattr(check_port_delta, "check", _fake_check)
    assert check_port_delta.main() == 1
    assert called == ["pre-merge-1234"]
