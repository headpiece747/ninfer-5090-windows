"""Assert the shipped context-cache bounds retain the working set they are documented to retain.

The README's bounds claim is measured on "five distinct ~530-token prompts sent and resent". That
claim went stale once already and nothing noticed: the same bounds gave 5/5 on 2026-09-17, the
retention rework landed on 2026-09-19, and from then on the same bounds gave 3/5 -- silent, with no
error and no signal beyond the cache column. So the shape is repeated here, through the profile
table's own `launcher_args`, on every release check. Ten requests, about twenty seconds.

Exit code 1 if fewer than four of the five resends reuse anything.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import profiles  # noqa: E402
from engine import kill_servers, stop_engine, wait_ready  # noqa: E402
from tools.ninfer_serve.request_log import records  # noqa: E402
from v3_profile_matrix import wait_free, wait_host_memory  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SERVE = REPO / "build" / "apps" / "ninfer-serve.exe"
SERVE_FALLBACK = Path(r"C:\AI\ninfer-v3-windows\build\apps\ninfer-serve.exe")
DEFAULT_MODEL = Path(r"C:\AI\models\qwen3_8_27b_nvfp4qat.v3.ninfer")
LOG = Path(tempfile.gettempdir()) / "opencode" / "check_cache_capacity.jsonl"
SERVER_LOG = Path(tempfile.gettempdir()) / "opencode" / "check_cache_capacity.server.log"
MODEL_ID = "qwen3.8-27b-quasar-v3-dflash2-vision"
PROBE_PORT = 8115
REQUIRED_HITS = 4

WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet"]


def filler(tag: int) -> str:
    return " ".join("%s%d" % (WORDS[(i * 7 + tag) % len(WORDS)], i) for i in range(115))


def send(port: int, tag: int) -> None:
    payload = {
        "model": MODEL_ID,
        "messages": [
            {"role": "system", "content": "Reply with a single word."},
            {"role": "user",
             "content": "Topic %d.\n%s\n\nReply with the word ok." % (tag, filler(tag))},
        ],
        "max_tokens": 4,
        "temperature": 0,
    }
    request = urllib.request.Request(
        "http://127.0.0.1:%d/v1/chat/completions" % port,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        json.loads(response.read().decode("utf-8"))


def main() -> int:
    serve = SERVE if SERVE.exists() else SERVE_FALLBACK
    model_env = os.environ.get("NINFER_TEST_ARTIFACT", "").strip()
    model = Path(model_env) if model_env else DEFAULT_MODEL
    profile = profiles.by_model_id(MODEL_ID)
    port = PROBE_PORT
    LOG.parent.mkdir(parents=True, exist_ok=True)
    argv = [str(serve), str(model)] + profiles.launcher_args(profile, port=port) + [
        "--request-log-jsonl", str(LOG)]
    env = profiles.launcher_environment(profile)
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0

    kill_servers()
    wait_free()
    wait_host_memory()
    server: subprocess.Popen | None = None
    log_handle = None
    ready = False
    try:
        for attempt in range(5):
            LOG.unlink(missing_ok=True)
            log_handle = SERVER_LOG.open("w", encoding="utf-8", errors="replace")
            server = subprocess.Popen(
                argv, stdout=log_handle, stderr=subprocess.STDOUT, env=env, creationflags=flags
            )
            ready = wait_ready(port, server, timeout=180)
            if ready:
                break
            text = SERVER_LOG.read_text(encoding="utf-8", errors="replace") if SERVER_LOG.exists() else ""
            stop_engine(server, log_handle)
            server = None
            log_handle = None
            if "cudaMallocHost: out of memory" not in text or attempt == 4:
                break
            time.sleep(5 * (attempt + 1))
            wait_free()
            wait_host_memory()
        if not ready:
            print("  FAIL: the server did not become ready")
            return 1

        for tag in range(5):
            send(port, tag)
        for tag in range(5):
            send(port, tag)
        time.sleep(7)  # the request log flushes per interval

        done = records(LOG)
        resends = [record for record in done if record.get("event") == "request_done"][5:]
        hits = sum(1 for record in resends if record["result"]["prefix_cache_hit_tokens"] > 0)
        cached = sum(record["result"]["prefix_cache_hit_tokens"] for record in resends)
        prompts = sum(record["result"]["prompt_tokens"] for record in resends)
        rate = 100.0 * cached / prompts if prompts else 0.0
        bounds = dict(profiles.ordered_flags(profile))
        print("  bounds  host-cache-capacity=%s" % bounds.get("--host-cache-capacity"))
        print("  resend  %d/5 hits, token-level %.1f%%" % (hits, rate))
        if hits < REQUIRED_HITS:
            print("  FAIL: the shipped bounds retain fewer prefixes than they are documented to")
            return 1
        print("  PASS")
        return 0
    finally:
        stop_engine(server, log_handle)
        wait_host_memory()


if __name__ == "__main__":
    sys.exit(main())
