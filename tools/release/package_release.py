#!/usr/bin/env python3
"""Package a NInfer Windows release.

Reusable so the next release is one command. It stages an explicit file set (not a glob of
the build directory, which also holds cmake_install.cmake and unused DLLs), writes
SHA256SUMS over the staged files, archives with bsdtar so large files compress in parallel,
and prints the archive digest.

Layout follows the v1.0.x releases, with three deliberate changes:
  * one archive instead of a separate vision one -- the v3 engine enables Vision with a flag
    rather than a second binary;
  * five FFmpeg DLLs, matching the five components cmake/Dependencies.cmake links
    (avcodec, avformat, avutil, swscale, swresample), rather than everything staged locally;
  * NOTICE ships from the repository root like the other root files, not from a second
    checkout: the archive is the distribution, so the attribution has to travel with it, and
    reading it from another clone made the archive depend on that clone existing and current.

Packaging runs tools/release/check_doc_links.py, tools/release/check_cache_capacity.py and
tools/release/check_test_baseline.py first, and
refuses to build an archive when either fails. It also refuses a Debug build of any shipped
executable, which is what the v1.0.6 vision package contained. The link check is here because a
rename left two
links in docs/maintainer pointing at files that no longer existed and the release was about to
carry them. The test gate compares against a recorded baseline rather than trusting a bare run,
because a previous release was cut while a test was failing and nobody noticed; any
non-baselined failure or missing required test blocks the archive. Pass --skip-test-gate to
override deliberately.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from profiles import PROFILES  # noqa: E402
from pe_audit import audit_binary_dependencies  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
BUILD = REPO / "build" / "apps"
RELEASES = Path(r"C:\AI\releases")

EXES = ["ninfer-serve.exe", "ninfer.exe", "ninfer-perplexity.exe"]
DLLS = ["avcodec-63.dll", "avformat-63.dll", "avutil-61.dll",
        "swscale-10.dll", "swresample-7.dll",
        # The engine's own shared libraries (ninfer_ops and ninfer_moe_cpu are SHARED since
        # 35aede69); every executable above imports ninfer_ops.dll and exits 0xC0000135 without it.
        "ninfer_ops.dll", "ninfer_moe_cpu.dll", "jpeg62.dll"]
ROOT_FILES = ["README.md", "RELEASE_NOTES.md", "LICENSE", "NOTICE"]
# The four start_*.bat are generated from the table, so they are derived from it here rather
# than restated; the other three are hand-written and ship as they are.
LAUNCHER_FILES = [
    "launcher_env.bat", "download_model.bat", "download_model.py", "build_model.py",
    *[profile["file"] for profile in PROFILES],
]

# Shipped from tools/ rather than the root. Both artifacts are published as v3 now, so nothing
# downloads into this path any more; the upgrader stays for a copy fetched before the republish,
# which a v3 engine rejects outright.
TOOL_FILES = ["upgrade_ninfer_v2_to_v3.py", "chat_templates"]

# The converter, so an extracted archive can build an image from the sources it fetches: `python -m
# tools.convert` needs both packages under `tools/`.
TOOL_PACKAGES = ["convert", "artifact"]
# Data the converter reads from elsewhere under tools/: the proposal head's token ranking
# (tools/convert/proposal.py DEFAULT_RANKING). Without it every build_model.py line fails.
TOOL_DATA = ["freq_corpus/fixtures/ranking/ranking.train.counts.i64"]


def _notes_version() -> str:
    """The version RELEASE_NOTES.md titles, e.g. "v1.2.0" from "# NInfer Windows v1.2.0 (RTX 5090)".

    Read from the notes rather than restated, because a restated default is how the packager came to
    disagree with them. The historical sections below the title carry their own headings, so this
    takes the first one only.
    """
    import re

    text = (REPO / "RELEASE_NOTES.md").read_text(encoding="utf-8")
    match = re.search(r"^# NInfer Windows (v[0-9]+\.[0-9]+\.[0-9]+)", text, re.MULTILINE)
    if match is None:
        raise SystemExit("RELEASE_NOTES.md has no '# NInfer Windows vX.Y.Z' title to version from")
    return match.group(1)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


# The v1.0.6 vision package shipped a Debug build of ninfer-serve.exe, which exits with 0xC0000135
# on any machine without Visual Studio, because MSVCP140D.dll and its siblings are not installed
# there. The import names sit in the image, so this needs neither dumpbin nor a developer prompt: a
# debug build is refused before it can be staged. Issue #2 asked for exactly this guard.
DEBUG_CRT = (b"MSVCP140D.dll", b"VCRUNTIME140D.dll", b"VCRUNTIME140_1D.dll", b"ucrtbased.dll")


def debug_crt_import(path: Path) -> str | None:
    """The debug CRT DLL this image imports, or None when it is a release build."""
    data = path.read_bytes()
    for name in DEBUG_CRT:
        if name in data:
            return name.decode()
    return None


def main() -> int:
    # Asked for help, print it and stop. This script gates and packages as soon as it is invoked, so a
    # bare `--help` used to fall through to a full ctest run -- minutes of the card, and no usage line.
    if {"-h", "--help"} & set(sys.argv[1:]):
        print(__doc__.strip())
        print()
        print("Usage: python tools/release/package_release.py [version] [--skip-test-gate]")
        return 0
    positional = [argument for argument in sys.argv[1:] if not argument.startswith("--")]
    skip_gate = "--skip-test-gate" in sys.argv[1:]
    # Default to the version RELEASE_NOTES.md titles. That default used to be v1.1.0, which the notes
    # had moved past, so packaging with no argument would have produced an archive carrying a version
    # number three releases stale -- and overwriting a published archive's name. Derived from the notes
    # rather than restated so the two cannot drift again.
    version = positional[0] if positional else _notes_version()

    # The archive carries RELEASE_NOTES.md, so packaging a version whose notes name a different release
    # ships stale notes. That happened once and the archive had to be re-cut; this refuses instead.
    notes = (REPO / "RELEASE_NOTES.md").read_text(encoding="utf-8").splitlines()
    if not notes or version not in notes[0]:
        print(f"  RELEASE REFUSED: RELEASE_NOTES.md is titled {notes[0] if notes else '<empty>'!r} "
              f"but this packages {version}.")
        print("  The archive carries those notes, so update them before packaging.")
        return 1

    print("  doc links  : running tools/release/check_doc_links.py")
    links = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parent / "check_doc_links.py")],
        cwd=REPO, check=False)
    if links.returncode != 0:
        print("  RELEASE REFUSED: a relative link in the documentation does not resolve.")
        return 1

    if skip_gate:
        print("  test gate  : SKIPPED (--skip-test-gate)")
    else:
        gate_env = os.environ.copy()
        default_artifact = r"C:\AI\models\qwen3_8_27b_nvfp4qat.v3.ninfer"
        if not gate_env.get("NINFER_TEST_ARTIFACT") and Path(default_artifact).exists():
            gate_env["NINFER_TEST_ARTIFACT"] = default_artifact
        print("  test gate  : running tools/release/check_test_baseline.py")
        gate = subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parent / "check_test_baseline.py")],
            cwd=REPO, env=gate_env, check=False)
        if gate.returncode != 0:
            print("  RELEASE REFUSED: the suite regressed against the recorded baseline.")
            print("  Fix the regression, or pass --skip-test-gate to accept it deliberately.")
            return 1
        print("  mutation   : running tools/release/check_test_mutation.py")
        mutation = subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parent / "check_test_mutation.py")],
            cwd=REPO, check=False)
        if mutation.returncode != 0:
            print("  RELEASE REFUSED: an Op perturbation test failed to catch its mutation.")
            return 1

    print("  profiles   : running tools/release/check_profile_consistency.py")
    profiles_gate = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parent / "check_profile_consistency.py")],
        cwd=REPO, check=False)
    if profiles_gate.returncode != 0:
        print("  RELEASE REFUSED: profile tables, launchers, or docs disagree with profiles.py.")
        return 1

    print("  figures    : running tools/release/check_lane_figures.py --serve build\\apps\\ninfer-serve.exe")
    figures_gate = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parent / "check_lane_figures.py"),
         "--serve", str(BUILD / "ninfer-serve.exe")],
        cwd=REPO, check=False)
    if figures_gate.returncode != 0:
        print("  RELEASE REFUSED: lane_figures.json / MEASURED_ENGINE do not match the packaged binary.")
        return 1

    print("  cache hold : running tools/release/check_cache_capacity.py")
    cache = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parent / "check_cache_capacity.py")],
        cwd=REPO, check=False)
    if cache.returncode != 0:
        print("  RELEASE REFUSED: the shipped cache bounds do not retain the working set the")
        print("  documentation claims. Sizing them is a measurement, not a packaging decision.")
        return 1

    for name in EXES + ["ninfer_ops.dll", "ninfer_moe_cpu.dll"]:
        image = BUILD / name
        if not image.exists():
            continue
        imported = debug_crt_import(image)
        if imported:
            print(f"  RELEASE REFUSED: {name} imports {imported}.")
            print("  It is a Debug build and will not start without Visual Studio installed.")
            return 1

    stage = RELEASES / f"stage-{version}"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    missing: list[str] = []
    total = 0
    for group, location, dest in ((EXES + DLLS, BUILD, stage),
                                  (ROOT_FILES, REPO, stage),
                                  (LAUNCHER_FILES, REPO, stage),
                                  (TOOL_FILES, REPO / "tools", stage),
                                  (TOOL_PACKAGES, REPO / "tools", stage / "tools"),
                                  (TOOL_DATA, REPO / "tools", stage / "tools")):
        for name in group:
            source = location / name
            if not source.exists():
                missing.append(f"{name} (from {location})")
                continue
            if source.is_dir():
                # Bytecode is version-specific and never ships; the converter's package tree carries
                # __pycache__ from whatever interpreters have imported it on this machine.
                shutil.copytree(source, dest / name, dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
                total += sum(f.stat().st_size for f in source.rglob("*")
                             if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc")
            else:
                (dest / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, dest / name)
                total += source.stat().st_size
    # The DLLs are LGPL v3, so both LGPL v3 and its companion GPL v3 licence texts travel with them.
    ffmpeg_license = REPO / "ffmpeg" / "LICENSE.txt"
    if ffmpeg_license.exists():
        shutil.copy2(ffmpeg_license, stage / "FFMPEG-LICENSE.txt")
        total += ffmpeg_license.stat().st_size
    else:
        missing.append("ffmpeg/LICENSE.txt (the runtime DLLs' licence text)")
    ffmpeg_gpl_license = Path(__file__).resolve().parent / "FFMPEG-GPL3-LICENSE.txt"
    if ffmpeg_gpl_license.exists():
        shutil.copy2(ffmpeg_gpl_license, stage / "FFMPEG-GPL3-LICENSE.txt")
        total += ffmpeg_gpl_license.stat().st_size
    else:
        missing.append("tools/release/FFMPEG-GPL3-LICENSE.txt (GPL v3 companion for LGPL v3)")

    if missing:
        print("  MISSING:")
        for item in missing:
            print(f"    {item}")
        return 1

    staged_binaries = {
        p.relative_to(stage).as_posix(): p.read_bytes()
        for p in stage.rglob("*")
        if p.is_file() and p.suffix.lower() in (".exe", ".dll")
    }
    dep_errors = audit_binary_dependencies(staged_binaries)
    if dep_errors:
        print("  RELEASE REFUSED: staged binaries have unresolved DLL dependencies:")
        for err in dep_errors:
            print(f"    {err}")
        return 1

    staged = sorted(p for p in stage.rglob("*") if p.is_file())
    names = [p.relative_to(stage).as_posix() for p in staged]
    lines = [f"{sha256(path)}  {name}" for path, name in zip(staged, names)]
    (stage / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")

    archive = RELEASES / f"ninfer-windows-{version}-rtx5090.zip"
    archive.unlink(missing_ok=True)
    result = subprocess.run(["tar", "-a", "-c", "-f", str(archive), "-C", str(stage), "."],
                            capture_output=True, text=True, encoding="utf-8", check=False)
    if result.returncode != 0 or not archive.exists():
        print(f"  ARCHIVE FAILED: {result.stderr[:300]}")
        return 1

    print("  gate check : running tools/release/check_archive_contents.py on archive")
    check_result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parent / "check_archive_contents.py"), str(archive)],
        cwd=REPO, check=False)
    shutil.rmtree(stage, ignore_errors=True)
    if check_result.returncode != 0:
        print("  RELEASE REFUSED: newly created archive failed check_archive_contents.py!")
        archive.unlink(missing_ok=True)
        return 1

    print(f"  staged {len(names) + 1} files from {total / (1024 ** 2):.0f} MB of inputs")
    for name in names:
        print(f"    {name}")
    print("    SHA256SUMS")
    print(f"  archive : {archive}")
    print(f"  size    : {archive.stat().st_size / (1024 ** 2):.1f} MB")
    print(f"  sha256  : {sha256(archive)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
