#!/usr/bin/env python3
"""Find the best opencode settings per model.

Every earlier measurement was engine throughput. This measures what opencode actually
cares about: given a coding task, does the model produce code that passes tests, how long
does it take, and does reasoning_effort change either.

Scoring is objective and automatic: each task ships hidden assertions, the model's reply is
executed against them, and the run is scored pass/fail. No LLM judge.

The dial is `reasoning_effort`, the one per-request setting our engine exposes
(none|minimal|low|medium|high|max|xhigh, per src/serve/openai_chat_request.cpp:780,845) and the one
opencode can set per model via options.reasoningEffort.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

CWD = r"C:\AI\ninfer-v3-windows"
EXE = CWD + r"\build\apps\ninfer-serve.exe"
MODELS = r"C:\AI\models"
RECORDS = Path(r"C:\AI\bench\opencode_settings.jsonl")

# The shipped profiles, keyed for this harness. The values come from profiles.py, so this is a
# view rather than a second copy: the harness needs its own ports (a launcher may already hold
# the shipped one) and short keys for --models, and nothing else differs.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import kill_servers, start_lane, stop_engine, wait_ready  # noqa: E402
from profiles import PROFILES as SHIPPED  # noqa: E402
from v3_profile_matrix import wait_free, wait_host_memory  # noqa: E402

# The harness binds its own ports, because a launcher may already hold the shipped one. Derived
# from the table's length rather than kept as a literal list: a hand-kept list zipped against
# SHIPPED silently drops every profile past its end.
_HARNESS_PORT_BASE = 8101
PROFILES = {
    re.sub(r"(?:_vision)?\.bat$", "", profile["file"].removeprefix("start_")).replace("_", "-"):
        dict(profile, port=_HARNESS_PORT_BASE + index)
    for index, profile in enumerate(SHIPPED)
}

# The template the launchers pass maps every value the engine advertises onto one of the three
# levels it renders, so `minimal` and `high` no longer raise "Unexpected reasoning effort". This
# bench keeps its own scope to the values that render a distinct prompt: the aliases collapse onto
# `low` and `xhigh`, and `medium` injects no instruction at all.
EFFORTS = ["none", "low", "medium", "xhigh"]

TASKS = [
    dict(
        name="lru_cache",
        prompt=(
            "Write a Python function `lru( capacity )` returning a `get(key, loader)`/"
            " `put(key, value)` pair implementing a fixed-capacity LRU cache. `get` calls "
            "`loader(key)` on a miss and returns None if there is no loader. Evict the "
            "least-recently-used entry when over capacity; a hit or a put refreshes "
            "recency. Reply with one ```python code block only."
        ),
        tests="""
get, put = lru(2)
put("a", 1); put("b", 2)
assert get("a", None) == 1, "hit"
put("c", 3)
assert get("b", None) is None, "b should have been evicted"
assert get("a", None) == 1 and get("c", None) == 3, "a and c must survive"
get2, _ = lru(1)
assert get2("z", lambda k: k.upper()) == "Z", "loader on miss"
assert get2("z", None) == "Z", "then cached from the loader"
""",
    ),
    dict(
        name="merge_intervals",
        prompt=(
            "Write a Python function `merge(intervals)` taking a list of [start, end] pairs "
            "(unordered, possibly touching or nested, possibly empty) and returning the "
            "minimal list of merged intervals sorted by start. Treat touching intervals "
            "([1,2] and [2,3]) as mergeable. Reply with one ```python code block only."
        ),
        tests="""
assert merge([]) == []
assert merge([[1, 2]]) == [[1, 2]]
assert merge([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]
assert merge([[5, 6], [1, 2]]) == [[1, 2], [5, 6]], "unordered input"
assert merge([[1, 2], [2, 3]]) == [[1, 3]], "touching must merge"
assert merge([[1, 10], [2, 3]]) == [[1, 10]], "nested"
""",
    ),
    dict(
        name="parse_duration",
        prompt=(
            "Write a Python function `seconds(text)` converting strings like '1h30m', '45s', "
            "'2d5h', '10m' into a total number of seconds (int). Parts may repeat in any "
            "order and must be summed; unknown units, a missing number, or an empty string "
            "must raise ValueError. Reply with one ```python code block only."
        ),
        tests="""
assert seconds("45s") == 45
assert seconds("10m") == 600
assert seconds("1h30m") == 5400
assert seconds("2d5h") == 190800
assert seconds("1m1h") == 3660, "order independent"
assert seconds("1h1h") == 7200, "repeat must sum"
for bad in ["", "5", "5x", "h", "1h30"]:
    try:
        seconds(bad); raise AssertionError(f"{bad!r} should raise")
    except ValueError:
        pass
""",
    ),
    dict(
        name="fix_off_by_one",
        prompt=(
            "This function is meant to return the indices of the k largest values in `xs`, "
            "descending by value, but it is wrong. Reply with one ```python code block only "
            "containing the corrected function, keeping the name and signature.\n\n"
            "def top_k(xs, k):\n"
            "    ordered = sorted(range(len(xs)), key=lambda i: xs[i])\n"
            "    return ordered[:k]\n"
        ),
        tests="""
assert top_k([1, 5, 3], 2) == [1, 2], "descending by value"
assert top_k([1, 5, 3], 0) == []
assert top_k([1, 5, 3], 5) == [1, 2, 0], "k larger than input"
assert top_k([], 2) == []
""",
    ),
    dict(
        name="alloc_budget",
        prompt=(
            "Write a Python function `schedule(items, budget)` where each item is a "
            "(cost, value) tuple. Return the maximum total value achievable with total cost "
            "<= budget, choosing each item at most once (0/1 knapsack). Costs and the budget "
            "are positive ints; value may be 0. Items with a cost above the budget are "
            "unusable. An empty list yields 0. Reply with one ```python code block only."
        ),
        tests="""
assert schedule([], 10) == 0
assert schedule([(5, 10)], 4) == 0, "unaffordable"
assert schedule([(5, 10)], 5) == 10, "exact fit"
# The optimum is (3,5)+(5,9): cost 8, value 14. It is admitted because the task's own contract is
# "total cost <= budget", so cost 8 against budget 8 fits -- which is the boundary this case exists
# to test. This assertion read 12, which is (3,5)+(4,7) at cost 7: the worse subset. The task was
# therefore unpassable, and it showed as one: 0 successes in 116 runs across eight models and four
# efforts, every failure carrying this line. An expectation that no correct answer satisfies is a
# defect in the expectation rather than a finding about the model, and it depressed every published
# pass rate by one task's worth. Corrected 2026-10-13 against a reference 0/1 knapsack written from
# the stated contract, not from what the models produced.
assert schedule([(3, 5), (4, 7), (5, 9)], 8) == 14, "3+5 vs 5+9: cost 8 fits the bound, so 14 wins"
assert schedule([(1, 1)] * 5, 3) == 3
assert schedule([(2, 3), (2, 3), (2, 3)], 4) == 6, "two of three fit"
assert schedule([(10, 100), (1, 60), (1, 60)], 2) == 120, "cheap pair beats one costly"
""",
    ),
    dict(
        name="tokenize_expr",
        prompt=(
            "Write a Python function `tokens(text)` that splits an arithmetic expression into "
            "a list of tokens: multi-digit integers become int, operators + - * / ( ) each "
            "become their own string token, and whitespace is ignored. Any other character "
            "must raise ValueError. Negative numbers are NOT part of a numeric token (treat "
            "'-' as an operator). Reply with one ```python code block only."
        ),
        tests="""
assert tokens("1+2") == [1, "+", 2]
assert tokens("12 * 34") == [12, "*", 34]
assert tokens("(1 + 2) * 3") == ["(", 1, "+", 2, ")", "*", 3]
assert tokens("  7  ") == [7]
assert tokens("") == []
assert tokens("1-2") == [1, "-", 2], "minus is an operator"
assert tokens("10/2") == [10, "/", 2]
assert tokens("1+2*3") == [1, "+", 2, "*", 3], "precedence is not this function's job"
for bad in ["1a", "1.5", "1+@", "$"]:
    try:
        tokens(bad); raise AssertionError(f"{bad!r} should raise")
    except ValueError:
        pass
""",
    ),
    # --- harder, multi-step tasks: these need real work, not recall -------------
    dict(
        name="evaluate",
        prompt=(
            "Write a Python function `evaluate(text)` evaluating an arithmetic expression "
            "given as a string, supporting + - * / , parentheses, and standard precedence with "
            "left associativity. Return an int when the result is integral, else a float. "
            "Reject malformed input (empty string, unbalanced parentheses, dangling or doubled "
            "operators, unknown characters) with ValueError. Unary minus is allowed at the "
            "start of the expression or right after '('. Reply with one ```python code block "
            "only."
        ),
        tests="""
assert evaluate("1+2*3") == 7
assert evaluate("(1+2)*3") == 9
assert evaluate("2*(3+4)-5") == 9
assert evaluate("10/4") == 2.5
assert evaluate("8/2/2") == 2
assert evaluate("7") == 7
assert evaluate("  3 + 4  ") == 7
assert evaluate("-5+2") == -3, "unary minus"
assert evaluate("2*(-3)") == -6, "unary minus after paren"
assert evaluate("((2))") == 2
assert evaluate("1+2*3-4") == 3
for bad in ["", "1+", "(1", "1+*2", "abc", "1..2", "()", "1/"]:
    try:
        evaluate(bad); raise AssertionError(f"{bad!r} should raise")
    except ValueError:
        pass
""",
    ),
    dict(
        name="edit_distance",
        prompt=(
            "Write a Python function `distance(a, b)` returning the Levenshtein edit distance "
            "between two strings: the minimum number of single-character insertions, deletions "
            "or substitutions to turn a into b. Reply with one ```python code block only."
        ),
        tests="""
assert distance("", "") == 0
assert distance("abc", "") == 3
assert distance("", "abc") == 3
assert distance("abc", "abc") == 0
assert distance("kitten", "sitting") == 3
assert distance("flaw", "lawn") == 2
assert distance("ab", "ba") == 2
assert distance("a", "b") == 1
assert distance("intention", "execution") == 5
""",
    ),
    dict(
        name="rooms_needed",
        prompt=(
            "Write a Python function `rooms(meetings)` taking a list of [start, end] intervals "
            "and returning the minimum number of rooms needed so no two meetings in the same "
            "room overlap. A meeting ending at t and another starting at t do NOT overlap and "
            "may share a room. An empty list needs 0 rooms; a zero-length meeting still needs "
            "a room. Reply with one ```python code block only."
        ),
        tests="""
assert rooms([]) == 0
assert rooms([[1, 2]]) == 1
assert rooms([[1, 5], [2, 6], [3, 7]]) == 3
assert rooms([[1, 2], [2, 3]]) == 1, "touching may share"
assert rooms([[1, 10], [2, 3], [4, 5]]) == 2
assert rooms([[5, 6], [1, 2]]) == 1, "unordered input"
assert rooms([[1, 4], [2, 5], [7, 9]]) == 2
assert rooms([[1, 1]]) == 1, "a zero-length meeting needs one room"
assert rooms([[1, 1], [5, 5]]) == 1, "zero-length meetings at different times share"
""",
    ),
    dict(
        name="debug_first_index",
        prompt=(
            "This function should return the index of the FIRST occurrence of target in a "
            "sorted list, or -1 when it is absent, but it has a bug. Reply with one ```python "
            "code block only containing the corrected function, keeping the name and "
            "signature.\n\n"
            "def first_index(sorted_xs, target):\n"
            "    lo, hi = 0, len(sorted_xs) - 1\n"
            "    while lo <= hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if sorted_xs[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return lo\n"
        ),
        tests="""
assert first_index([1, 2, 2, 3], 2) == 1, "first of duplicates"
assert first_index([1, 2, 2, 3], 9) == -1, "absent must be -1"
assert first_index([1, 2, 2, 3], 0) == -1
assert first_index([], 1) == -1, "empty"
assert first_index([5], 5) == 0
assert first_index([5], 1) == -1
assert first_index([1, 1, 1], 1) == 0
assert first_index([1, 3], 2) == -1
""",
    ),
]


def start(profile: dict, thinking_budget: int = 4096) -> tuple[subprocess.Popen | None, object, Path]:
    kill_servers()
    wait_free()
    wait_host_memory()
    port = profile["port"]
    log = Path(r"C:\AI\bench") / f"settings_{port}.txt"
    jsonl = Path(r"C:\AI\bench") / f"settings_{port}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        jsonl.unlink(missing_ok=True)
        proc, handle = start_lane(
            profile,
            Path(EXE),
            Path(MODELS) / profile["art"],
            port=port,
            log_path=log,
            extra_flags=["--request-log-jsonl", str(jsonl), "--thinking-budget", str(thinking_budget)],
        )
        if wait_ready(port, proc, timeout=240):
            return proc, handle, jsonl
        text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
        stop_engine(proc, handle)
        if "cudaMallocHost: out of memory" not in text or attempt == 4:
            return None, None, jsonl
        time.sleep(5 * (attempt + 1))
        wait_free()
        wait_host_memory()
    return None, None, jsonl


def extract_code(text: str) -> str:
    match = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return match.group(1) if match else text


def score(task: dict, code: str) -> tuple[bool, str]:
    namespace: dict = {}
    try:
        exec(compile(code, "<model>", "exec"), namespace)  # noqa: S102
    except Exception as error:  # noqa: BLE001
        return False, f"exec: {type(error).__name__}: {str(error)[:70]}"
    try:
        exec(compile(task["tests"], "<tests>", "exec"), namespace)  # noqa: S102
    except AssertionError as error:
        return False, f"assert: {str(error)[:80]}"
    except Exception as error:  # noqa: BLE001
        return False, f"test error: {type(error).__name__}: {str(error)[:70]}"
    return True, "pass"


def ask(port: int, prompt: str, effort: str, output_tokens: int = 2048,
        timeout: int = 900, seed: int | None = None) -> tuple[str, float, dict]:
    body = {"model": "settings-probe",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": output_tokens, "temperature": 0.2}
    if effort != "default":
        body["reasoning_effort"] = effort
    # A fixed seed makes every cell of this grid reproducible, and the engine is exactly
    # deterministic given one -- measured, not assumed: four repeats of one prompt at temperature 1.0
    # produced four distinct answers unseeded and one distinct answer seeded. Without a seed the grid
    # carried a 37-point noise floor, which is what made the effort and budget comparisons
    # unreadable: `evaluate` scored [False False False True True True False True] across eight runs
    # at identical settings. Sampling at temperature 0.2 is still sampling, so the seed is what
    # removes the variance, not the low temperature.
    #
    # Comparison across cells is therefore a paired one: the same seed is sent everywhere, so two
    # settings differ only in what was changed. Vary the seed to sample the model's behaviour, and
    # use several seeds rather than several unseeded runs -- the variance is already gone.
    if seed is not None:
        body["seed"] = seed
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    started = time.time()
    with urllib.request.urlopen(request, timeout=timeout) as r:
        response = json.loads(r.read())
    elapsed = time.time() - started
    message = response["choices"][0]["message"]
    text = (message.get("content") or "")
    reasoning = message.get("reasoning_content") or ""
    usage = response.get("usage", {})
    return text, elapsed, {"reasoning_chars": len(reasoning),
                           "completion": usage.get("completion_tokens", 0),
                           "prompt": usage.get("prompt_tokens", 0)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=list(PROFILES))
    ap.add_argument("--efforts", nargs="*", default=EFFORTS)
    ap.add_argument("--tasks", nargs="*", default=[t["name"] for t in TASKS])
    ap.add_argument("--thinking-budget", type=int, default=4096,
                    help="server cap on reasoning tokens; the chat template sets none")
    ap.add_argument("--output-tokens", type=int, default=2048,
                    help="completion cap; reasoning tokens are billed against it")
    ap.add_argument("--seed", type=int, default=20261013,
                    help="sampling seed, sent on every request; a fixed seed makes each cell "
                         "reproducible, since the engine is deterministic given one")
    args = ap.parse_args()

    # Reject unknown model keys before starting anything. Without this a typo exits 0, prints a
    # summary, and records nothing: an eight-arm grid silently became seven, and the missing model
    # read as a result rather than as a name that was never found.
    unknown = [name for name in args.models if name not in PROFILES]
    if unknown:
        print(f"unknown model(s): {', '.join(unknown)}")
        print(f"available: {', '.join(PROFILES)}")
        return 2
    missing_tasks = [t for t in args.tasks if t not in {task["name"] for task in TASKS}]
    if missing_tasks:
        print(f"unknown task(s): {', '.join(missing_tasks)}")
        print(f"available: {', '.join(task['name'] for task in TASKS)}")
        return 2

    wanted = [t for t in TASKS if t["name"] in args.tasks]
    results: list[dict] = []
    for name in args.models:
        profile = PROFILES[name]
        print(f"\n=== {name} ({profile['spec']} d{profile['draft']}, {profile['ctx']:,} ctx)")
        proc, handle, _jsonl = start(profile, args.thinking_budget)
        if proc is None:
            print("   FAILED to start")
            continue
        try:
            for effort in args.efforts:
                for task in wanted:
                    try:
                        text, elapsed, extra = ask(profile["port"], task["prompt"], effort,
                                                   args.output_tokens, seed=args.seed)
                        ok, detail = score(task, extract_code(text))
                    except Exception as error:  # noqa: BLE001
                        ok, detail, elapsed, extra = False, f"{type(error).__name__}", 0.0, {}
                    record = dict(model=name, effort=effort, task=task["name"], pass_=ok,
                                  detail=detail, seconds=round(elapsed, 1),
                                  output_tokens=args.output_tokens, thinking_budget=args.thinking_budget,
                                  seed=args.seed, **extra)
                    results.append(record)
                    mark = "PASS" if ok else "FAIL"
                    print(f"   {effort:<6} {task['name']:<18} {mark}  {elapsed:5.1f}s  "
                          f"reason={extra.get('reasoning_chars', 0):>5}  {detail[:44]}")
                    RECORDS.parent.mkdir(parents=True, exist_ok=True)
                    with RECORDS.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(record) + "\n")
        finally:
            stop_engine(proc, handle)

    print("\n=== summary (pass count / mean seconds by effort) ===")
    for model in args.models:
        for effort in args.efforts:
            rows = [r for r in results if r["model"] == model and r["effort"] == effort]
            if not rows:
                continue
            passed = sum(1 for r in rows if r["pass_"])
            mean = sum(r["seconds"] for r in rows) / len(rows)
            reason = sum(r.get("reasoning_chars", 0) for r in rows) / len(rows)
            print(f"   {model:<16} {effort:<6} {passed}/{len(rows)} pass  "
                  f"{mean:5.1f}s mean  {reason:6.0f} reasoning chars")
    return 0


if __name__ == "__main__":
    sys.exit(main())
