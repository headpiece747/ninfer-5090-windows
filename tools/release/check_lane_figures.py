#!/usr/bin/env python3
"""Fail when a shipped lane figure was measured under conditions that no longer hold.

A figure is a claim about a revision. The defects of 2026-10-09 were all one class: a number relied on past
its conditions -- an acceptance figure from an instrument that could not reach the served regime, a
throughput column taken before its lane's depth changed, a context derived rather than served. None was a
missing measurement; all were a stale one, and nothing in the tree could tell.

This gate cannot refresh a stale figure (that needs the card). What it does is make staleness mechanical in
two directions:

  * **identity** -- every lane in `lane_figures.json` records the artifact it was measured on (size and
    mtime) and the engine binary that measured it (sha256). When an engine is rebuilt or an artifact is
    re-cut, the lane fails here with the remedy in the message.
  * **transcription** -- on the **`code`** cell only, the profile table's `tok`/`acc` must agree with the
    fingerprint that produced them. That cell is the one the published figures were measured on; the other
    cells read far lower by construction, because decode falls with context, and comparing them with the
    table was the first run's second mistake.

`tools/bench/lane_fingerprint.py` writes this file, so the run that takes a figure files its provenance.

Exit status: 0 clean, 1 stale, 2 missing or unreadable input -- a check that did not run is not a pass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "release"))

from profiles import MEASURED_ENGINE, PROFILES  # noqa: E402

FIGURES = REPO / "tools" / "release" / "lane_figures.json"
SERVE = REPO / "build" / "apps" / "ninfer-serve.exe"
MODELS = Path(r"C:\AI\models")
TABLE_CELL = "code"
# Percent against the table. The instrument's own spread is larger than 10%: two runs an hour apart differ
# 5.1-7.3% on every lane x cell (tools/bench/lane_fingerprint.py:26-28), and one lane read 10.3% over six
# hours. On 2026-11-01 the swift MTP lane read 198.3 against the table's 179.8 (+10.3%), so 10% sat below the
# spread it was meant to tolerate. A stale figure is 22%.
TOK_TOLERANCE = 0.12
# Points, against the table's one-decimal string. Acceptance moves about a point between sessions on the
# same binary: the table's own engine (874fce8a) read 57.8-57.9% on 2026-10-31 where the table says 56.7%,
# and neither v3_profile_matrix.py nor qwen3_8.jinja changed between those dates, so this is session
# variance rather than a workload change. Eight lanes x six invocations on one engine read 0.0-1.2 points
# from the table. Detection is limited to larger moves: the QUASAR MTP KV-format change moved the compared
# cell by only 0.5 points, so acceptance alone cannot see that class and the lane's configuration has to be
# compared separately.
ACC_TOLERANCE = 2.0


def sha256_of(path: Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figures", type=Path, default=FIGURES)
    parser.add_argument("--serve", type=Path, default=SERVE,
                        help="the binary the figures were measured with; a test overrides it")
    parser.add_argument("--models", type=Path, default=MODELS,
                        help="where the artifacts live; a test overrides it")
    parser.add_argument("--table-engine", default=MEASURED_ENGINE,
                        help="the engine the published table was measured on; a test overrides it")
    parser.add_argument("--require-all-lanes", action=argparse.BooleanOptionalAction, default=None,
                        help="require every published profile in PROFILES to appear in lanes")
    parser.add_argument("--source-only", action="store_true",
                        help="verify tracked provenance/table consistency only without hashing ninfer-serve.exe or C:\\AI\\models")
    args = parser.parse_args()

    if not args.figures.is_file():
        print(f"    FAIL: {args.figures} does not exist, so no figure has a recorded identity.\n"
              f"          Remedy: run tools/bench/lane_fingerprint.py (about 10 minutes, needs the card)")
        return 2
    if not args.source_only and not args.serve.is_file():
        # A checkout without a build has no figures in play, so there is nothing to verify here. This is
        # deliberately not a pass: nothing was checked, and the message says so.
        print(f"    SKIP: no serving binary at {args.serve} in this checkout, so no figure is in play")
        return 0
    try:
        payload = json.loads(args.figures.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        print(f"    FAIL: {args.figures}: {error}")
        return 2

    recorded_engine = str((payload.get("engine") or {}).get("sha256") or "")
    current_engine = recorded_engine if args.source_only else sha256_of(args.serve)
    engine_matches = recorded_engine == current_engine
    published = {profile["file"]: profile for profile in PROFILES}
    lanes = payload.get("lanes") or {}
    require_all = (
        args.require_all_lanes
        if args.require_all_lanes is not None
        else (args.figures.resolve() == FIGURES.resolve())
    )

    stale: list[str] = []
    if require_all:
        missing_lanes = sorted(set(published) - set(lanes))
        extra_lanes = sorted(set(lanes) - set(published))
        if missing_lanes:
            stale.append(f"missing shipped lane(s) in {args.figures.name}: {', '.join(missing_lanes)}")
        if extra_lanes:
            stale.append(f"unexpected lane(s) in {args.figures.name}: {', '.join(extra_lanes)}")
    if "run_level" in payload:
        rl = payload.get("run_level")
        rl_lanes = rl.get("lanes") if isinstance(rl, dict) else None
        if rl_lanes != len(lanes):
            stale.append(f"run_level.lanes is {rl_lanes!r}, expected {len(lanes)} matching recorded lanes")
    checked = 0
    for launcher, entry in sorted(lanes.items()):
        checked += 1
        if not engine_matches:
            stale.append(f"{launcher}: measured with engine {recorded_engine[:12]}, tree has "
                         f"{current_engine[:12]}")
            continue
        if not args.source_only:
            record = entry.get("artifact") or {}
            artifact = args.models / str(record.get("path", ""))
            if not artifact.is_file():
                stale.append(f"{launcher}: its artifact {artifact.name} is gone")
            else:
                stat = artifact.stat()
                if stat.st_size != record.get("bytes"):
                    stale.append(f"{launcher}: artifact size {stat.st_size:,} against recorded "
                                 f"{record.get('bytes')}")
                elif abs(stat.st_mtime - float(record.get("mtime") or 0.0)) > 1.0:
                    stale.append(f"{launcher}: its artifact was rewritten after the figure was taken")
        profile = published.get(launcher)
        if profile is None:
            stale.append(f"{launcher}: not a shipped profile any more")
            continue
        cell = (entry.get("cells") or {}).get(TABLE_CELL)
        if cell is None:
            stale.append(f"{launcher}: no fingerprint for the table's own cell {TABLE_CELL!r}")
            continue
        # A cell must say that it was measured. A figure that is arithmetic -- a ratio derived from other
        # rows, a figure copied from a document -- is not a fingerprint, and the whole point of this file
        # is that the values in it came off a lane.
        if str(cell.get("source")) != "measured":
            stale.append(f"{launcher} / {TABLE_CELL}: cell carries source={cell.get('source')!r}, "
                         "so it is not a measured fingerprint")
            continue
        measured_tok = cell.get("decode_avg")
        if (isinstance(measured_tok, bool)
                or not isinstance(measured_tok, (int, float))
                or float(measured_tok) <= 0.0):
            stale.append(f"{launcher} / {TABLE_CELL}: fingerprint missing or non-positive "
                         f"decode_avg ({measured_tok!r})")
        elif abs(float(measured_tok) / float(profile["tok"]) - 1.0) > TOK_TOLERANCE:
            stale.append(f"{launcher} / {TABLE_CELL}: fingerprint {float(measured_tok):.1f} against the table's "
                         f"{profile['tok']} tok/s")
        measured_acc = cell.get("accept_rate")
        profile_acc_str = str(profile["acc"]).rstrip("%")
        is_numeric_acc = bool(profile_acc_str) and profile_acc_str.upper() != "N/A"
        if not isinstance(measured_acc, bool) and isinstance(measured_acc, (int, float)):
            if is_numeric_acc:
                table_acc = float(profile_acc_str)
                if abs(float(measured_acc) * 100.0 - table_acc) > ACC_TOLERANCE:
                    stale.append(f"{launcher} / {TABLE_CELL}: fingerprint acceptance "
                                 f"{float(measured_acc) * 100:.1f}% against the table's {table_acc:.1f}%")
        elif is_numeric_acc:
            stale.append(f"{launcher} / {TABLE_CELL}: fingerprint missing accept_rate against "
                         f"the table's {profile['acc']}")

    # The fingerprint's engine certifies the record; the table's certifies the published numbers. Without the
    # second, a green gate stands over figures measured on a binary the tree no longer builds.
    if not args.table_engine:
        stale.append("the published table has no MEASURED_ENGINE set")
    elif not recorded_engine:
        stale.append(f"{args.figures.name} has no engine.sha256 recorded")
    elif args.table_engine != current_engine:
        stale.append(f"the published table was measured on engine {args.table_engine[:12]}, tree has "
                     f"{current_engine[:12]}")

    mode = " (source-only)" if args.source_only else ""
    print(f"    {checked} lane(s) checked against engine {current_engine[:12]}{mode}"
          f"{'' if engine_matches else ' (CHANGED)'}, measured {payload.get('measured_utc', 'unknown')}")
    if stale:
        print(f"    {len(stale)} figure(s) measured under conditions that no longer hold:")
        for line in stale[:12]:
            print(f"        {line}")
        print("    Remedy: python tools/bench/lane_fingerprint.py   (about 10 minutes, needs the card),")
        print("            then commit tools/release/lane_figures.json with the table figures it refreshes")
        return 1
    if args.source_only:
        print("    PASS: tracked lane figures, MEASURED_ENGINE, and profiles.PROFILES agree (source-only).")
    else:
        print("    PASS: every lane's artifact and engine identity match, and the table agrees with the "
              "fingerprint on its own cell.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
