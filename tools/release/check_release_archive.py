#!/usr/bin/env python3
"""Acceptance test for the release archive.

Extracts the published zip to a fresh directory and runs a launcher from there, which is
what a user does. The launcher must resolve ninfer-serve.exe beside itself (the archive is
extracted somewhere with no source tree), start, answer /v1/models, and complete a chat
request. The artifact is expected to come from the launcher's absolute fallback path, since
this archive deliberately ships no model.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import kill_servers, stop_engine, wait_ready  # noqa: E402
from v3_profile_matrix import wait_free, wait_host_memory  # noqa: E402
from verify_launchers_v3 import make_png_data_uri  # noqa: E402

def _noted_version() -> str:
    """The version RELEASE_NOTES.md is titled for.

    A frozen v1.1.0 sat in the default below, so this acceptance test quietly ran against the
    previous release's archive and reported a chat and a prompt token count from the wrong binary.
    Reading the version from the notes means a release bump cannot leave it stale.
    """
    first = (Path(__file__).resolve().parents[2] / "RELEASE_NOTES.md").read_text(
        encoding="utf-8").splitlines()[0]
    for token in first.split():
        if token.startswith("v") and token[1:2].isdigit():
            return token
    raise SystemExit(f"  RELEASE REFUSED: no version in RELEASE_NOTES.md title: {first!r}")


DEFAULT_ARCHIVE = Path(r"C:\AI\releases") / f"ninfer-windows-{_noted_version()}-rtx5090.zip"
ARCHIVE = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ARCHIVE
EXTRACT = Path(tempfile.gettempdir()) / "opencode" / "release check"
PORT = 8086
BASE = f"http://127.0.0.1:{PORT}"


def _run_tool_smoke(extract_dir: Path) -> bool:
    for label, cmd in (
        ("build_model --list", [sys.executable, str(extract_dir / "build_model.py"), "--list"]),
        ("tools.convert --help", [sys.executable, "-m", "tools.convert", "--help"]),
    ):
        proc = subprocess.run(cmd, cwd=str(extract_dir), capture_output=True, text=True,
                              encoding="utf-8", errors="replace", check=False)
        if proc.returncode != 0:
            print(f"   {label:28s}: FAILED (exit {proc.returncode})")
            if proc.stderr:
                print(f"   | {proc.stderr.strip()[:200]}")
            return False
        print(f"   {label:28s}: PASS")
    return True


def main() -> int:
    if not ARCHIVE.exists():
        print(f"   missing archive: {ARCHIVE}")
        return 1
    if EXTRACT.exists():
        shutil.rmtree(EXTRACT)
    EXTRACT.mkdir(parents=True)
    with zipfile.ZipFile(ARCHIVE) as zf:
        zf.extractall(EXTRACT)
    names = sorted(p.name for p in EXTRACT.iterdir())
    print(f"   extracted {len(names)} entries to {EXTRACT}")
    print(f"   engine beside the launcher: {(EXTRACT / 'ninfer-serve.exe').exists()}")
    if not _run_tool_smoke(EXTRACT):
        return 1

    kill_servers()
    wait_free()
    if not wait_host_memory():
        print("   FAIL: timed out waiting for host commit memory before starting extracted server")
        shutil.rmtree(EXTRACT, ignore_errors=True)
        return 1
    launcher = EXTRACT / "start_quasar_v3_dflash2_vision.bat"
    log = EXTRACT / "run.log"
    proc: subprocess.Popen | None = None
    handle = None
    ids: list[str] = []
    chat_ok = False
    vision_ok = False
    ready = False
    try:
        for attempt in range(5):
            handle = log.open("wb")
            proc = subprocess.Popen(
                ["cmd", "/c", str(launcher)],
                cwd=str(EXTRACT),
                stdin=subprocess.DEVNULL,
                stdout=handle,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
            )
            ready = wait_ready(PORT, proc, timeout=240)
            if ready:
                break
            text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
            stop_engine(proc, handle)
            proc = None
            handle = None
            if "cudaMallocHost: out of memory" not in text or attempt == 4:
                break
            time.sleep(5 * (attempt + 1))
            wait_free()
            if not wait_host_memory():
                print("   FAIL: timed out waiting for host commit memory during retry")
                break

        if ready:
            with urllib.request.urlopen(f"{BASE}/v1/models", timeout=5) as r:
                ids = [m["id"] for m in json.loads(r.read())["data"]]

        print(f"   serves from the extracted copy : {bool(ids)}  {ids}")
        if ids:
            body = {"model": ids[0],
                    "messages": [{"role": "user", "content": "Reply with the single word OK."}],
                    "max_tokens": 16}
            req = urllib.request.Request(BASE + "/v1/chat/completions",
                                         data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    resp = json.loads(r.read())
                print(f"   chat                          : HTTP 200, "
                      f"{resp['usage']['completion_tokens']} tokens")
                chat_ok = True
            except Exception as error:  # noqa: BLE001
                print(f"   chat                          : FAILED {type(error).__name__}")

            vision_body = {
                "model": ids[0],
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": make_png_data_uri()}},
                        {"type": "text", "text": "Reply with OK."},
                    ],
                }],
                "max_tokens": 16,
            }
            vreq = urllib.request.Request(BASE + "/v1/chat/completions",
                                          data=json.dumps(vision_body).encode(),
                                          headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(vreq, timeout=600) as r:
                    vresp = json.loads(r.read())
                print(f"   vision                        : HTTP 200, "
                      f"{vresp['usage']['completion_tokens']} tokens")
                vision_ok = True
            except Exception as error:  # noqa: BLE001
                print(f"   vision                        : FAILED {type(error).__name__}")
        else:
            for line in log.read_text(encoding="utf-8", errors="replace").splitlines()[-6:]:
                print(f"   | {line.strip()[:150]}")
    finally:
        stop_engine(proc, handle)
        shutil.rmtree(EXTRACT, ignore_errors=True)
    return 0 if (ids and chat_ok and vision_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
