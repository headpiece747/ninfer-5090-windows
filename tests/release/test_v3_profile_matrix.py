"""Regression tests for v3_profile_matrix log and request-JSONL parsers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "release"))
sys.path.insert(0, str(REPO / "tools" / "bench"))

from fold_lane_figures import pair_pattern  # noqa: E402
from lane_fingerprint import acceptance_rate  # noqa: E402
from v3_profile_matrix import parse_capacity, parse_spec_jsonl, per_position_profile  # noqa: E402


def test_parse_capacity_three_line_banner_with_zero_bytes() -> None:
    banner = "\n".join([
        "2026-11-26 10:56:10.278  INFO  capacity | kv fp8 | linear state fp32 | 1 ranks | 1 active lanes",
        "2026-11-26 10:56:10.278  INFO  context | device 11.6 GiB across 1 rank | host 8.00 GiB | KV ~337,042 tokens | ~1.3 x 262144-token contexts",
        "2026-11-26 10:56:10.278  INFO  rank 0 | node 0 device 0 | budget 30.3 GiB | runtime 12.9 GiB | startup free 0 B",
    ])
    assert parse_capacity(banner) == {
        "kv_tokens": 337042,
        "runtime_gib": 12.9,
        "free_gib": 0.0,
    }


def test_parse_capacity_three_line_banner_mib_and_legacy() -> None:
    modern = "\n".join([
        "context | device 10.4 GiB | host 8.00 GiB | KV ~403,843 tokens | ~1.5 x 262144",
        "rank 0 | node 0 device 0 | budget 30.3 GiB | runtime 12.0 GiB | startup free 212.0 MiB",
    ])
    assert parse_capacity(modern) == {
        "kv_tokens": 403843,
        "runtime_gib": 12.0,
        "free_gib": 0.207,
    }
    legacy = "capacity | KV 382,720 tokens | runtime 9.49 GiB | free 584.7 MiB | pages 4096/4096"
    assert parse_capacity(legacy) == {
        "kv_tokens": 382720,
        "runtime_gib": 9.49,
        "free_gib": 0.571,
        "pages": "4096/4096",
    }


def test_parse_spec_jsonl_ignores_throughput_and_skips_probe_and_warmup(tmp_path: Path) -> None:
    jsonl = tmp_path / "req.jsonl"
    rows = [
        {"event": "startup_config", "configuration": {"speculative.length_policy": "adaptive"}},
        {"event": "server_start", "engine": {"speculative_length_policy": "fixed"}},
        # req#1: 16-token probe now emits speculative stats
        {"event": "request_done", "speculative": {
            "backend": "dflash2", "draft_window": 9, "rounds": 4,
            "proposed_tokens": 36, "drafted_tokens": 28, "accepted_tokens": 10,
            "committed_draft_tokens": 9, "bypass_steps": 1, "fallback_steps": 1,
            "attempted_per_position": [4, 4, 3],
            "accepted_per_position": [3, 1, 1],
        }},
        # periodic 2s throughput snapshot must NOT be counted
        {"event": "throughput", "speculative": {
            "accepted_tokens": 190, "drafted_tokens": 454, "proposed_tokens": 500,
            "committed_draft_tokens": 180, "bypass_steps": 9, "rounds": 52, "fallback_steps": 1,
        }},
        # req#2: discarded warmup (high acceptance) must be skipped by skip=2
        {"event": "request_done", "speculative": {
            "backend": "dflash2", "draft_window": 9, "rounds": 69,
            "proposed_tokens": 621, "drafted_tokens": 613, "accepted_tokens": 330,
            "committed_draft_tokens": 325, "bypass_steps": 4, "fallback_steps": 0,
            "attempted_per_position": [69, 69, 69],
            "accepted_per_position": [61, 52, 45],
        }},
        # req#3..5: measured runs (298 / 909 each)
        *[
            {"event": "request_done", "speculative": {
                "backend": "dflash2", "draft_window": 9, "rounds": 101,
                "proposed_tokens": 909, "drafted_tokens": 909, "accepted_tokens": 298,
                "committed_draft_tokens": 295, "bypass_steps": 2, "fallback_steps": 0,
                "attempted_per_position": [101, 90, 80],
                "accepted_per_position": [72, 56, 42],
            }}
            for _ in range(3)
        ],
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    parsed = parse_spec_jsonl(jsonl, skip=2)
    assert parsed["gen_records"] == 3
    assert parsed["spec_rounds"] == 303
    assert parsed["spec_accepted"] == 894
    assert parsed["spec_drafted"] == 2727
    assert parsed["spec_proposed"] == 2727
    assert parsed["spec_committed_draft"] == 885
    assert parsed["spec_bypass_steps"] == 6
    assert parsed["spec_fallback_steps"] == 0
    assert parsed["spec_length_policy"] == "adaptive"
    assert parsed["accept_rate"] == round(894 / 2727, 4)
    assert parsed["accept_per_position"] == [216, 168, 126]
    assert parsed["attempt_per_position"] == [303, 270, 240]


def test_parse_spec_jsonl_skip_counts_non_speculative_probe(tmp_path: Path) -> None:
    jsonl = tmp_path / "probe_no_spec.jsonl"
    rows = [
        {"event": "request_done"},
        {"event": "request_done", "speculative": {
            "backend": "dflash2", "draft_window": 9, "rounds": 50,
            "accepted_tokens": 300, "drafted_tokens": 500, "fallback_steps": 0,
        }},
        {"event": "request_done", "speculative": {
            "backend": "dflash2", "draft_window": 9, "rounds": 100,
            "accepted_tokens": 200, "drafted_tokens": 800, "fallback_steps": 0,
        }},
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    parsed = parse_spec_jsonl(jsonl, skip=2)
    assert parsed["gen_records"] == 1
    assert parsed["spec_accepted"] == 200
    assert parsed["spec_drafted"] == 800
    assert parsed["accept_rate"] == 0.25


def test_acceptance_rate_handles_zero_and_rejects_bool() -> None:
    assert acceptance_rate({"accept_rate": 0.0}) == 0.0
    assert acceptance_rate({"accept_rate": 0}) == 0.0
    assert acceptance_rate({"accept_rate": 0.56}) == 0.56
    assert acceptance_rate({"accept_rate": True}) is None
    assert acceptance_rate({"accept_rate": False}) is None
    assert acceptance_rate({"accept_rate": 1.5}) is None


def test_fold_regex_does_not_cross_dict_entries() -> None:
    sample = (
        'dict(file="lane_a.bat", tok=100.0, acc="N/A", runtime="10.0 GiB", free="1.0 GiB"),\n'
        'dict(file="lane_b.bat", tok=200.0, acc="50.0%", runtime="11.0 GiB", free="2.0 GiB"),\n'
    )
    assert pair_pattern("lane_a.bat").search(sample) is None


def test_per_position_profile_uses_attempted_counts_and_keeps_backend_on_none(tmp_path: Path) -> None:
    # Regression guard: attempted_per_position can exceed prior accepted+1 when DFlash2 skips or falls back,
    # and a record with `"backend": null` must not clobber a previously seen backend string.
    profile = per_position_profile([{
        "spec_rounds": 4,
        "accept_per_position": [4, 2, 1],
        "attempt_per_position": [8, 4, 2],
    }])
    assert profile == "50/50/50"

    jsonl = tmp_path / "req.jsonl"
    rows = [
        {"event": "request_done", "speculative": {
            "backend": "dflash2", "accepted_tokens": 4, "drafted_tokens": 8, "rounds": 1,
        }},
        {"event": "request_done", "speculative": {
            "backend": None, "accepted_tokens": 2, "drafted_tokens": 4, "rounds": 1,
        }},
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    parsed = parse_spec_jsonl(jsonl, skip=0)
    assert parsed["spec_backend"] == "dflash2"
