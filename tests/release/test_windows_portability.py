"""Tests for tools/release/check_windows_portability.py."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "release"))

import check_windows_portability as cwp


def test_rejects_int128_and_unguarded_posix() -> None:
    bad = (
        "__int128 x = 0;\n"
        "void f() { posix_fadvise(0, 0, 0, 0); }\n"
        "void g(const char* p) { __builtin_prefetch(p, 0, 3); }\n"
        "void h() { setenv(\"A\", \"B\", 1); }\n"
    )
    hits = cwp.scan_cpp_file(Path("src/bad.cpp"), bad)
    assert len(hits) == 4


def test_allows_guarded_posix_and_uint128() -> None:
    good = (
        "#ifndef _WIN32\n"
        "void f() { posix_fadvise(0, 0, 0, 0); }\n"
        "void h() { setenv(\"A\", \"B\", 1); }\n"
        "#endif\n"
        "#ifdef _MSC_VER\n"
        "void g(const char* p) { _mm_prefetch(p, _MM_HINT_T0); }\n"
        "#else\n"
        "void g(const char* p) { __builtin_prefetch(p, 0, 3); }\n"
        "#endif\n"
    )
    assert cwp.scan_cpp_file(Path("src/good.cpp"), good) == []


def test_rejects_dangling_string_view_temporary() -> None:
    bad = "std::string_view v = trim(render_content(msg));\n"
    hits = cwp.scan_cpp_file(Path("src/sv.cpp"), bad)
    assert len(hits) == 1


def test_repo_passes() -> None:
    assert cwp.run_checks(ROOT) == []
