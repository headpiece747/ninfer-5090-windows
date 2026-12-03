#!/usr/bin/env python3
"""How much host context does a lane need before its conversations keep their prefixes?

Host context is pinned system RAM, not VRAM, so it costs the GPU nothing. It holds offloaded and
cached conversation states, which is what a prefix hit reuses. Upstream b9114396 replaced the old
slot and prefix bounds -- --host-state-slots, --host-kv-mib, --max-shared-prefixes,
--max-private-continuations and --max-long-anchors-per-continuation -- with one shared quota, so the
knob this harness varies is --host-cache-capacity and the shipped value is profiles.py's 8192 MiB.

Method mirrors the prefix-cache test that produced the 99.1% figure: five distinct ~530
token prompts, sent then resent, counting how many get a cache hit and what fraction of
prompt tokens were cached.

Usage: check_host_kv.py [host-cache-capacity-mib]
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from profiles import PROFILES, launcher_args, launcher_environment  # noqa: E402

CWD = r"C:\AI\ninfer-v3-windows"
EXE = CWD + r"\build\apps\ninfer-serve.exe"
PROFILE = PROFILES[0]  # QUASAR DFlash2, the profile the cache bounds were measured on
MODEL = rf"C:\AI\models\{PROFILE['art']}"
MODEL_ID = "hostkv-probe"
PORT = 8106
BASE = f"http://127.0.0.1:{PORT}"

BODY = (
    "Review this module and answer in one short sentence.\n\n"
    "def schedule(items, budget):\n"
    "    total = 0\n"
    "    chosen = []\n"
    "    for item in sorted(items, key=lambda i: i.cost):\n"
    "        if total + item.cost > budget:\n"
    "            continue\n"
    "        total += item.cost\n"
    "        chosen.append(item)\n"
    "    return chosen, total\n\n"
)


from engine import kill_servers, stop_engine, wait_ready  # noqa: E402


def main() -> int:
    host_mib = sys.argv[1] if len(sys.argv) > 1 else "8192"

    kill_servers()
    time.sleep(3)
    log = Path(r"C:\AI\bench") / f"hostkv_{host_mib}.txt"
    log.parent.mkdir(parents=True, exist_ok=True)
    # The profile's shipped flags, with this harness's own port and model id. The quota under test is
    # appended, since it is what this script varies.
    args = [EXE, MODEL] + launcher_args(PROFILE, port=PORT, model_id=MODEL_ID)
    idx = args.index("--host-cache-capacity")
    args[idx + 1] = f"{host_mib}MiB"
    handle = log.open("w", encoding="utf-8", errors="replace")
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    proc = subprocess.Popen(args, cwd=CWD, stdin=subprocess.DEVNULL, stdout=handle,
                            stderr=subprocess.STDOUT,
                            env=launcher_environment(PROFILE),
                            creationflags=flags)
    ready = wait_ready(PORT, proc, timeout=240)
    try:
        if not ready:
            print(f"   host-cache-capacity={host_mib}MiB: FAILED TO START")
            return 1

        cache_line = ""
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if "context cache |" in line:
                cache_line = line.strip()

        prompts = [BODY + f"# variant {i}\n" + (f"value = process(record, index={i})\n" * 40)
                   for i in range(5)]

        def send(text: str):
            body = {"model": MODEL_ID, "messages": [{"role": "user", "content": text}],
                    "max_tokens": 8}
            req = urllib.request.Request(BASE + "/v1/chat/completions",
                                         data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.loads(r.read())

        for prompt in prompts:
            send(prompt)

        hits, cached_total, prompt_total = 0, 0, 0
        for prompt in prompts:
            response = send(prompt)
            details = response["usage"].get("prompt_tokens_details") or {}
            cached = details.get("cached_tokens", 0)
            hits += 1 if cached > 0 else 0
            cached_total += cached
            prompt_total += response["usage"]["prompt_tokens"]

        tail = cache_line.split("states")[-1].strip() if "states" in cache_line else cache_line[-60:]
        rate = 100.0 * cached_total / prompt_total if prompt_total else 0.0
        print(f"   host-cache-capacity={host_mib}MiB  hits {hits}/5  "
              f"token hit rate {rate:5.1f}%   | {tail[:60]}")
        return 0
    finally:
        stop_engine(proc, handle)


if __name__ == "__main__":
    raise SystemExit(main())
