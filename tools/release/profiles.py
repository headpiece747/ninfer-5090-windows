#!/usr/bin/env python3
"""The profile table: one source of truth for what ships.

A **profile** is one shippable combination of artifact, spec route, vision and ceiling. This
module holds the table and the serve argument list, so the launcher generator, the measurement
harnesses and the verifier all describe the same thing instead of restating it.

Measured 2026-09-28 on an RTX 5090 (32 GB) through the shipped launcher's own flag set: the
`profile` mode of v3_profile_matrix.py, which composes profiles.ordered_flags. Each value therefore
describes the configuration a launcher actually starts, including its --device-state-slots. An
earlier probe omitted that flag and published a runtime/free pair for a configuration no launcher
starts.

The eight values come from ONE interleaved window, three rounds, each round visiting all eight lanes
in a rotated order so every lane held a different position. Interleaving is not optional here: this
machine's decode varies by up to ~9% between windows, and both an earlier "state slots cost 14% of
decode" and an earlier "the fused artifact is 9% faster" were time-ordered comparisons -- they
measured the window, not the variable. Compare alternatives by alternating them; never measure one,
then the other. With the harness corrected (below), every lane's three rounds span 1.5% or less, each
returns one digest across all three, and no position effect: position 0 and position 7 read the same.

**The harness used to measure its own warmup.** The first full-length decode after a server start is a
transient: it returns faster than every later identical request, and different and shorter text, while
requests 2..n are byte-identical. On the NVIDIA MTP5 lane it read 261.7 tok/s against 169.8 for
requests 2-7, so averaging it into three runs published ~200 tok/s for a lane that delivers ~166 --
and that inflated figure is the one this table used to carry. A 16-token probe does not reach the
state the transient affects, so `measure_decode` now discards one full-length warmup and
`parse_spec_jsonl` skips it, because the engine appends to its request log for the whole session. That
harness fix, not a change in the lanes, is the whole difference between the 2026-09-20 numbers and
these. Every acceptance figure moved for the same reason: the transient request was in the
denominator and the numerator.

--device-state-slots is 1 for every profile, from a record: the reclaim that landed 2026-09-19
removed the #251 cliff, so all twelve conversations reuse at 1 as well as at 8 (`slots_sweep_*.txt`
under the bench records). Interleaved against 8, the value 1 costs 1.3 GiB less runtime and raises
acceptance (62.5% against 58.6%) at the same decode. **That record is about the pre-b9114396 context
cache.** The reclaim it measured was a change to that cache, and upstream's replacement does not carry
it: at HEAD `can_release_continuation` and the reclaim have zero occurrences, and
`resource_manager.h` is upstream's plus the Uint128 fix. The re-test upstream's #366 asks for was run
on 2026-10-06 with `tools/release/repro_251.py`, and **the cliff is back when the pools fill**: reuse
holds for 1 conversation with no host backing, for 2 with a ~2-image host quota, and for all six only
because 8 GiB of quota is more than six conversations need -- which is capacity, not reclamation
The cause is a policy rather than a missing
path: probes located every rejection at the value gate that forbids displacing a reused endpoint for an
admission with no demonstrated reuse, so it is a stream of *distinct* conversations that hits it, not a
single agent session with many turns. So the cliff is bounded by
`--host-cache-capacity` now rather than by `--device-state-slots`, and this file's own quotas have not
been re-derived against that. A larger value buys retained-state
capacity for interleaved conversations, which nothing in this repo measures -- treat raising it as an
unverified trade, not as a fix.
Decode varies ~10% between windows, and free VRAM ~0.2 GiB with whatever else holds the card. Within
one interleaved window, with the warmup transient excluded, it varies 1.5% or less.
Re-measured 2026-10-08 in this same protocol -- profile mode, the default `code` domain, the
default sampling, three rounds, one interleaved window -- because the artifacts were rebuilt after
this table was recorded and the rule above is that every value describes the published artifact.
Every figure moved: the four DFlash2 lanes now read 365.3 / 331.3 / 314.0 / 250.8 tok/s against
319.2 / 296.4 / 362.0 / 337.5, and acceptance moved with them, including nvidia's 43.5% against
56.2%. The difference is NOT attributed: acceptance depends on the rendered prompt, the rebuild
changed the chat templates, and nothing here separates that from an engine change. Every value is
backed by rows appended to `matrix_v3.jsonl` under the launcher's own file name, as the rule above
requires.
Re-measured 2026-10-30 across all eight lanes, because upstream's 824bd3a41 replaced the FP8 cache
encoding (row-256 FP16 scales -> group-128 UE8M0). Every lane ships `fp8` except QUASAR's DFlash2
(`k8v4`), whose keys use the same encoding, so all eight moved. **This fold is from
`tools/bench/lane_fingerprint.py`, not from the three-round protocol above**: the fingerprint's
sequential pass (one warm-up lane, then table order) is the instrument `check_lane_figures.py`
compares against, and `fold_lane_figures.py` names it as the gate's remedy. Its run-level median was
-10.2% against the previous table, range -23.5% to -2.9%; acceptance is deterministic at this
sampling, so the acceptance movement is the encoding change, while decode carries that window's
condition. A three-round interleaved window was attempted the same day and abandoned: the same lane
read 98.2, 97.4 and 174.3 tok/s with acceptance steady at 0.464-0.465, so the card was the variable
and that window could not replace anything. Treat the decode column as this window's reading and
re-measure before quoting it as the engine's current speed.
Re-folded 2026-11-03 on engine `f3bc4e01ca39` after the rebuild and upstream merge: lane fingerprint
figures folded onto this engine's record.
Re-folded 2026-11-11 on engine `b4ea73c5e91e` after merging upstream/dev (`1fdb37160`), restoring alignas(128) TMA descriptor bundles via TmaKernelParam, and setting `--memory-headroom 1024MiB` in `INVARIANT_FLAGS` to prevent Windows WDDM Shared System Memory eviction. Re-folded on engine `3959d3d68b6e` after integrating upstream/dev through `d9ad9dea4`, and re-folded 2026-11-26 on engine `0c64f4419c33` after post-merge multi-tool fixes, fixing `parse_spec_jsonl` (`event == "request_done"` + `skip=2` for probe and warmup), and raising `--memory-headroom` to `1536MiB` in `INVARIANT_FLAGS` (2026-11-26 fold on `0c64f4419c33`: 24/24 cells, 295,432-403,701 KV tokens, 1.04-1.48 GiB free VRAM, median +5.1% vs previous table; re-folded 2026-12-02 on `a1ead19af170` across all 8 lanes: 295,432-403,701 KV tokens, 1.22-1.57 GiB free VRAM, median +1.2%, range -4.9% to +14.6%). `MEASURED_ENGINE` records the engine these
values came from, so `check_lane_figures.py` fails when the table and the tree disagree on that as well as
on the fingerprint's own identity. Treat the decode column as this window's reading, as above.
After the 2026-10-30 fold every value below is backed by `tools/release/lane_figures.json` (the
fingerprint record), not by `matrix_v3.jsonl`; the rows appended to `matrix_v3.jsonl` on that date
describe the abandoned interleaved window and are not the source of the table. Every value is
measured on the **published** artifact -- the one `download_model.py`'s pin resolves
to, hash-verified. A locally-upgraded copy is not a substitute: it binds the DFlash2 draft attention
differently (ADR-0003), so it produces different tokens. Its throughput is the same -- but do not
compare A against B by measuring one after the other, or this machine's ~8% between-window drift
will read as a finding. That happened here; ADR-0003's amendment records it. Interleave.
The PROFILES table is the only copy: this docstring deliberately restates no further figures,
because a hand-copied number is a drift site. The example table that used to stand here was already stale by
the time the launchers gained --device-state-slots, one day after those measurements.

All eight lanes across the five artifacts are vision-only and all reach the native context; the with-vs-without-vision
comparison that justified that is recorded in docs/adr/0004. Text-only variants existed only for
the retired NVFP4 image, which charged 16,384-27,008 tokens for it.

`--proposal-head optimized` (formerly `--lm-head-draft`) is a measured choice per artifact, not a convention: all eight shipped profiles set
it today, and ADR-0005 records what it is worth on each -- including the one where it costs
headroom to buy speed. Route, depth and this flag are measurements, never convention.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable


def template_path() -> str:
    """The lane's template in the source tree.

    A launcher resolves `%TEMPLATE%` beside itself; a harness runs in the source tree, so it points
    at the same maintained file there. Every consumer of `INVARIANT_FLAGS` must go through this:
    leaving the literal cmd variable on a command line is a startup failure, not a measurement.
    """
    return str(Path(__file__).resolve().parents[2] / "tools" / "chat_templates" / "qwen3_8.jinja")

# The QUASAR artifact is our own quantisation-aware-trained image; NVFP4-full is the fuller
# requantisation of the unsloth line. Both are built locally by this port's converter from the HF
# source checkpoints -- `converter: ninfer-v3` in each artifact's .conversion.json. "ninfer" alone is
# ambiguous and should not be used. See CONTEXT.md.
QUASAR = "qwen3_8_27b_nvfp4qat.v3.ninfer"
NVFP4FULL = "qwen3_8_27b_nvfp4full.v3.ninfer"
# The same unsloth line with its nine BF16 exception parents encoded to NVFP4. It is a separate image
# rather than a replacement because the two encodings measure better on different routes, which is
# the same rule the DFlash2 draft encodes: a pattern is measured per target. On this line the BF16
# exceptions are worth +21.4 acceptance points to the MTP head and cost the DFlash2 route 11.6, and
# only the no-exception build fits the native 262,144 with Vision.
NVFP4FULLNOEX = "qwen3_8_27b_nvfp4full_noex.v3.ninfer"
# UkisAI's Swift 1.5 finetune, re-encoded by this port. It carries both Swift lanes.
#
# Swift 1.0's image is gone from this table rather than renamed: `SWIFT` was withdrawn in the same
# wave that moved the lanes, because a constant naming a retired artifact is reachable surface that
# reads as current. Its file is kept under models/_superseded/ and the matrix harness still addresses
# it there, since every Swift 1.5 figure is quoted against it as a same-day control.
#
# Two things distinguish this build from Swift 1.0's and both are measured rather than inherited.
# Its ModelOpt export is structurally identical -- 401 sites, the same 193 NVFP4 MLP and 208 FP8
# attention/GDN names, only the producer string moved from 0.47.0rc0 to 0.47.0rc1.dev90 -- so
# qwen3_8_27b_nvfp4_swift needed no change. And its DFlash2 draft is encoded to NVFP4, which Swift
# 1.0's left at Q8 because on Swift 1.0 that change lost 3.2 acceptance points; on Swift 1.5 it wins
# on three domains of five and, more decisively, is 0.77 GiB smaller, which is exactly the margin
# that puts the native 262,144 back within reach on the DFlash2 + Vision lane.
SWIFT15 = "qwen3_8_27b_nvfp4swift15.v3.ninfer"
NVIDIA = "qwen3_8_27b_nvfp4nvidia.v3.ninfer"

# The engine the table's figures were measured on. `check_lane_figures.py` compares this with the tree, because
# the fingerprint's own engine certifies the record and not the published numbers: without this, a green gate
# stands over a table measured on a binary the tree no longer builds. `fold_lane_figures.py --apply` rewrites it
# from the record it folds.
MEASURED_ENGINE = "a086bf966af210e359683d84a34eef228b6fb7465ef1f466e010aa5ecb1dc2a5"


PROFILES: list[dict[str, Any]] = [
    dict(file="start_quasar_v3_dflash2_vision.bat", port=8086, art=QUASAR, device_state_slots=1,
         label="QUASAR QAT + DFlash2 + Vision", model_id="qwen3.8-27b-quasar-v3-dflash2-vision",
         spec="dflash2", draft=7, vision=True, lm_head=True, ctx=262144, kv_dtype="k8v4",
         tok=375.0, acc="59.9%", runtime="11.4 GiB", free="1.20 GiB",
         note="Fastest QUASAR lane at full context, at one state slot. Re-measured 2026-09-30 "
              "across all eight lanes. The 2026-09-24 figures this replaces (310.3/52.5%, runtime "
              "10.3 GiB) were taken before the workspace grew and no longer describe this lane; at "
              "that earlier 2026-09-30 configuration every DFlash2 lane at fp8 read 10.6 GiB "
              "(this lane later read 8.83 GiB and 4.09 GiB free after the KV change below; current figure beside this note), "
              "and this row is the measured one. Two earlier figures on this lane, 343.4/62.5% and "
              "the 45.7% published-file reading, had already been withdrawn as not reproducing. Depth "
              "changed from 7 to 9 on 2026-10-09, on the served regime. The 2026-09-30 short-domain "
              "sweep chose 7 by 0.9% (worst domain 146.8 against 145.5, inside its own spreads); "
              "re-measured at served length on 36,000 characters of Chinese, depth 9 leads 141.6 against "
              "130.2 tok/s, +8.8% at spreads of 2.5 and 1.8, so maximin over the combined set takes 9 "
              "because the served cell is where depth 7's worst case now sits. Acceptance is flat across "
              "the pair (16.6% against 16.8%) and tokens per round rise from 1.15 to 1.49. The second "
              "served cell disagrees: on 36,000 characters of real code depth 7 leads 175.4 against 169.8, "
              "-3.3%. Maximin over the short five and both served cells takes 9 by 8.8% on the worst case. "
              "Re-measured 2026-10-13 on the merged engine, interleaved over three rounds on this cell, "
              "which falsifies what stood here: depth 9 is FASTER on the published code cell, not slower. "
              "Drafts 5/7/9/11 read 252.1/322.4/347.7/344.6 tok/s at spreads of 0.9/0.7/0.1/0.3% and "
              "acceptance 63.9/56.9/51.7/43.1%. Depth 9 wins on decode with by far the tightest spread; "
              "depth 11 ties it on decode (-0.9%) while accepting 8.6 points less, so it does more work "
              "per round for nothing. The withdrawn figures were 319.6 tok/s and 48.5% at depth 9, which "
              "do not reproduce on this engine. KV "
              "format changed from fp8 to k8v4 on 2026-10-09 on evidence rather than preference: "
              "interleaved on this lane's published cell the two formats repeat to within 1.5% and read "
              "318.4 against 362.4 tok/s (+13.8%) with acceptance 48.50% against 57.99%, and this lane's "
              "other two cells move +27.3% and +35.2% with acceptance +8.7 and +9.0 points. Quality "
              "costs +0.144% corpus perplexity overall and +0.202% on the worst domain. A global k8v4 "
              "was refused because the effect is artifact-dependent, and kv-dtype is a per-lane field "
              "now with this lane the one measured to gain. The depth above was chosen at fp8 and "
              "re-swept under k8v4 on both served cells: long Chinese ties (188.5 against 188.9) and "
              "long code favours 9 by 15.1% (212.4 against 184.6, spreads 0.4/0.3%), so maximin takes 9 "
              "by 2.3% on the worst case and the served mean by 7.6%. Re-derived on the merged engine "
              "2026-10-12 under the owner's restated bound (CONTEXT.md, 2026-10-12: the code cells "
              "decide and the non-code cells do not veto): on the deciding cells depth 7 reads the "
              "225-character prompt 320.9 against depth 9's 346.4 (-7.4%) and 36,000 characters of real "
              "code 210.8 against 183.8 (+14.7%), so depth 7's worst deciding cell, 320.9, is the better "
              "one and this field follows it. The non-code costs are disclosed and not weighed: long "
              "Chinese 134.5 against 182.7, -26.4%, acceptance 14.5% against 21.1%. Under the previous "
              "bound, which gave the non-code cells a veto and was restated the same day, this change was "
              "refused and the field was briefly set back to 9 - the contradiction between CONTEXT.md's "
              "two paragraphs is what that reading turned on, and it is recorded there now. Depth 7's own "
              "three cells are in lane_figures.json."),
    dict(file="start_quasar_v3_mtp4_vision.bat", port=8087, art=QUASAR, device_state_slots=1,
         label="QUASAR QAT + MTP4 + Vision", model_id="qwen3.8-27b-quasar-v3-mtp4-vision",
         spec="mtp", draft=4, vision=True, lm_head=True, ctx=262144, kv_dtype="fp8",
         tok=210.6, acc="64.2%", runtime="12.3 GiB", free="1.32 GiB",
         note="KV format moved k8v4 -> fp8 on 2026-10-13, decided on the served-length code cell (fp8 136.2 against k8v4 132.7, +2.6% against a 0.7% spread, six interleaved rounds), with no disclosed cost outside the spread and a 3.1% gain on long Chinese. Depth 5 shipped here from 2026-09-28 records that no longer reproduce, and re-swept "
              "2026-09-30 over depths 1-5 on five domains at three interleaved rounds each, this "
              "depth changes to 4. d5 wins two domains and loses three, badly: code 183.0 against "
              "d4's 220.4 and chinese 113.2 against 129.0. On maximin -- the rule this table is "
              "chosen by, since the worst domain decides -- d4's worst case is 0.0% and d5's is "
              "-17.0%, so d5's best case does not buy its worst. d5 is still faster on prose (121.8 "
              "against 116.5) and dialogue (159.6 against 155.1), which is the reversal that makes "
              "the code domain alone the wrong single domain to read. KV format changed from fp8 to "
              "k8v4 on 2026-10-09 under the code-weighted rule (CONTEXT.md: the code cells decide, "
              "every other domain is disclosed). Interleaved on the three cells, each arm twice: code "
              "+1.0% decode and acceptance 63.47 -> 63.98, long code +35.6% and acceptance 31.04 -> "
              "51.05, and the disclosed cost is long Chinese at -10.2% decode and acceptance 38.19 -> "
              "31.40. Quality costs +0.144% corpus perplexity overall and +0.202% on the worst domain, "
              "the same artifact as the DFlash2 row above. Depth stays 4 under that rule too: depth 5 "
              "loses this lane's code cell by 20% (183.0 against 220.4)."),
    dict(file="start_ninfer_v3_dflash2_vision.bat", port=8088, art=NVFP4FULLNOEX, device_state_slots=1,
         label="NVFP4-full + DFlash2 + Vision", model_id="qwen3.8-27b-nvfp4-v3-dflash2-vision",
         spec="dflash2", draft=9, vision=True, lm_head=True, ctx=262144, kv_dtype="fp8",
         tok=280.2, acc="32.8%", runtime="11.4 GiB", free="1.30 GiB",
         note="This lane is REFUSED at startup on the BF16-exception image and was, until "
              "2026-09-30. The refusal's own arithmetic: at 262,144 with Vision it needs 11.63 GiB "
              "of reservation plus 1 GiB of automatic headroom against 12.33 GiB available after "
              "weights -- short by 308 MiB. Encoding the nine BF16 exception parents to NVFP4 is "
              "0.7 GiB and clears it, at 17.2 GiB of device weights against 17.9. That costs "
              "0.087 % perplexity overall (5.002751 against 4.998419, same binary same day) and "
              "buys back the native context plus 24.8 % throughput and 11.6 acceptance points on "
              "this route. The exceptions stay on the MTP lane below, where they are worth far more "
              "than they cost here. Note that the artifact fix is not the only thing standing between this lane and "
              "its context: before the tiled saturation guard, every DFlash2 lane read 11.6 GiB and "
              "about 1.50 GiB free, so the split into two images remained necessary and the margin on "
              "this class of lane was thin. The guard now returns about 1.35 GiB, and "
              "`--prefill-chunk 4096` -- measured and rejected, it returns the same memory for -2.3% "
              "prefill -- is no longer needed to improve it. Depth re-swept 2026-10-08 against depth 7 on all five domains, one invocation per domain, three rounds each: the worst domain decides, and on it (chinese) depth 9 reads 143.1 against 141.0 and repeats at 137.7 against 135.5, margins of 1.5% and 1.6% against within-run spreads of 0.3-1.2%. Code +22.6%, dialogue +31.5% and repetition +12.1% also favour depth 9; prose is the known cost at -4.2% and is not the deciding domain. Non-speculative control 80.1-84.8 tok/s. Depth re-measured 2026-10-09 through the matrix's own widths protocol with the prompts supplied from a file, the served sampling, three interleaved rounds inside one lane each: depth 9 leads on all three treatments -- the 225-character code prompt 378.4 against 352.6 tok/s (+7.3%, spreads 2.3/1.5%), 36,000 characters of real code 194.3 against 188.8 (+2.9%, 1.4/0.3%) and 36,000 characters of Chinese 252.1 against 227.5 (+10.8%, 0.5/0.4%). The greedy readings that disagreed (+1.9% on one prompt, -15% on another) were single-run comparisons whose spreads cannot resolve anything this size, which is why a paired sweep across lane restarts was withdrawn. The figures beside this note are measured at the shipped depth 9."),
    dict(file="start_ninfer_v3_mtp4_vision.bat", port=8089, art=NVFP4FULL, device_state_slots=1,
         label="NVFP4-full + MTP4 + Vision", model_id="qwen3.8-27b-nvfp4-v3-mtp4-vision",
         spec="mtp", draft=4, vision=True, lm_head=True, ctx=262144, kv_dtype="fp8",
         tok=206.9, acc="52.9%", runtime="11.6 GiB", free="1.29 GiB",
         note="KV format moved k8v4 -> fp8 on 2026-10-13, decided on the served-length code cell (fp8 149.5 against k8v4 139.1, +7.0% against a 0.8% spread, three interleaved rounds); the disclosed cost is 6.0% of long Chinese and the short code cell is flat. MTP lane on the second artifact, and the one lane where the BF16 exception "
              "projections earn their keep: encoding them to NVFP4 to fit the DFlash2 lane's "
              "context costs that lane acceptance points and throughput, measured interleaved "
              "against the no-exception build. Re-swept 2026-09-30 over depths 1-5 on five domains "
              "at three interleaved rounds each, this depth changes from 5 to 4: d4 wins prose "
              "(120.3 against 110.0), chinese (125.3 against 117.4) and dialogue (166.3 against "
              "140.9), and loses only code (190.6 against 204.8) and repetition by 2.9%, so its "
              "worst case is -2.9% against d5's -7.5%. **The first pass of this sweep read the wrong "
              "artifact**: `widths --art ninfer` resolves to cometkim's base `qwen3_8_27b_nvfp4`, "
              "which is not a shipping lane, while this lane ships `nvfp4full`. Swept on the shipped "
              "image the verdict is the same, but it had to be re-measured to be known -- the two "
              "images differ by 26 tok/s on the same configuration, which is wider than the depth "
              "effect being decided. Earlier 2.96 GiB free was the fleet's tightest, because it "
              "carries the BF16 exceptions and so has the heaviest weights at the same runtime. KV format "
              "changed from fp8 to k8v4 on 2026-10-09 under the code-weighted rule (CONTEXT.md: the code "
              "cells decide, every other domain is disclosed). Interleaved on the three cells, each arm "
              "twice: code +12.1% decode and acceptance 46.67 -> 52.71, long code +2.1% and acceptance "
              "34.07 -> 33.89 (the one cell that gives up a fifth of a point, disclosed rather than "
              "smoothed), and long Chinese +11.1% with acceptance 34.07 -> 41.10. Quality costs +0.035% "
              "corpus perplexity overall and +0.277% on the worst domain, the smallest quality cost of "
              "the five artifacts. Depth stays 4: re-read on served code at fp8, depth 5 loses long code "
              "by 26% (110.8 against 140.1), which reverses the short-domain reading that had depth 5 "
              "winning that column."),
    dict(file="start_swift_v3_dflash2_vision.bat", port=8090, art=SWIFT15, device_state_slots=1,
         label="Swift 1.5 + DFlash2 + Vision", model_id="qwen3.8-27b-swift15-v3-dflash2-vision",
         spec="dflash2", draft=7, vision=True, lm_head=True, ctx=262144, kv_dtype="fp8",
         tok=389.0, acc="63.5%", runtime="11.4 GiB", free="1.25 GiB",
         note="KV format moved k8v4 -> fp8 on 2026-10-13, decided on the served-length code cell (fp8 222.0 against k8v4 205.7, +7.3% against a 0.9% spread, three interleaved rounds); the disclosed costs are 11.0% of the short code cell - the inversion the rule warns about - and 7.6% of long Chinese. Swift 1.5 replaces Swift 1.0 on both Swift lanes; these figures are measured "
              "2026-09-30 with `profile` mode through this launcher's own flags. Width 7 was measured "
              "against every window 1-15 on the code domain and re-measured on four others: 13 is "
              "33% faster on code and slower on chinese, prose and dialogue, so the width that "
              "maximises the worst domain is the one already shipped. This image encodes the DFlash2 "
              "draft to NVFP4 where Swift 1.0's left it at Q8, which is 0.77 GiB smaller. The encoding "
              "is measured per target and it reverses here: on Swift 1.0 the same change lost 3.2 "
              "acceptance points, so it was measured rather than assumed. An earlier revision of this "
              "note said the Q8-draft build of this same checkpoint was REFUSED at 262,144 with Vision. "
              "That was true when written and is no longer: the tiled saturation guard moved the memory "
              "picture, and the claim was not re-measured until 2026-10-04, when it was falsified. "
              "Both arms were measured with `verify` minutes apart on the q8draft image already in "
              "_superseded, and the Q8 build DOES serve at 262,144 with Vision. It is no longer a "
              "capacity question. On the default `code` domain the NVFP4 draft is also the better "
              "build on all three measured axes -- 348.3 tok/s and 63.0% acceptance against 290.3 and "
              "49.3%, on 0.78 GiB MORE free memory (2.83 against 2.05 GiB) -- which reproduces this "
              "lane's recorded 2026-09-30 figures to within 0.7% five weeks later. That is the "
              "documented default domain, so the shipped encoding is settled by measurement rather "
              "than merely retained. It does NOT hold everywhere: on `chinese` the ordering reverses "
              "and Q8 is 11.7% faster with 4.6 points better acceptance. This note's figures are "
              "`code`; the `chinese` cell above is the disclosed reversal. KV format "
              "changed from fp8 to k8v4 on 2026-10-09, interleaved on the three cells with each arm "
              "twice: the deciding cells' worst improves from 196.2 to 244.4 tok/s (long code +24.6%, "
              "acceptance 31.06 -> 42.69) while the published cell gives up 7.9% decode and 6.5 "
              "acceptance points (313.5 -> 287.3, 58.32% -> 51.83%) and long Chinese 4.2% and 2.5 "
              "points -- both disclosed. Adopted under the code-weighted rule's bound: the deciding "
              "worst case improves by more than the worst disclosed non-code cell gives up. Quality "
              "costs +0.098% corpus perplexity overall and +0.257% on the worst domain. Published cell "
              "re-measured 2026-10-12: three lane fingerprints in one session read it at 312.3, 308.2 "
              "and 312.6 tok/s with acceptance identical at 51.8% in all three, so the workload is "
              "unchanged and this card's state moved about 11% -- which is the size of the tolerance "
              "both the gate and the fingerprint use, and the reason the row now carries the latest of "
              "the three. The 2026-10-09 interleaved comparison above is unaffected: it compared the "
              "two KV formats inside one session, which is the stronger protocol."),
    dict(file="start_swift_v3_mtp4_vision.bat", port=8091, art=SWIFT15, device_state_slots=1,
         label="Swift 1.5 + MTP4 + Vision", model_id="qwen3.8-27b-swift15-v3-mtp4-vision",
         spec="mtp", draft=5, vision=True, lm_head=True, ctx=262144, kv_dtype="k8v4",
         tok=246.5, acc="60.7%", runtime="12.3 GiB", free="1.21 GiB",
         note="Depth 4 re-measured 2026-09-30 against depths 1-5 on four domains. MTP is hard-capped "
              "at 5 (`include/ninfer/types.h:66`, `src/product/speculative_options.h:60`), so the window of 10 proposed on 2026-09-30 "
              "cannot be run on this tree at all. Depth 5 is faster on code and slower on prose, "
              "dialogue and repetition, so depth 4 stands. This lane is unaffected by the draft "
              "encoding above, which the measurement confirms: the Q8 and NVFP4 builds read 215.7 "
              "and 216.0 tok/s on the same configuration. KV format changed from fp8 to k8v4 on "
              "2026-10-09 under the code-weighted rule (CONTEXT.md: the code cells decide, every other "
              "domain is disclosed). Interleaved on the three cells, each arm twice: code +2.4% decode "
              "and acceptance 57.68 -> 60.20, long code +7.6% and acceptance 30.63 -> 35.49, with long "
              "Chinese the disclosed cost at -6.8% decode and acceptance 41.20 -> 35.02. Quality costs "
              "+0.098% corpus perplexity overall and +0.257% on the worst domain. Depth moved from 4 to 5 "
              "on 2026-10-09 and the arc is recorded rather than tidied: at fp8, depth 5 won long code "
              "158.2 against 140.2 tok/s and long Chinese 215.7 against 121.8, so the lane moved; at the "
              "format it now ships (k8v4) the published cell loses 7.2% decode and 9.3 acceptance points, "
              "and the move was reverted on that; it was then re-applied once the comparison was made the "
              "way the rule is written -- maximin compares each option's WORST deciding cell, and depth "
              "5's worst (long code 168.9) beats depth 4's (146.2) by 15.5%, with acceptance's worst "
              "rising too (42.8 against 35.5). The per-cell comparison was the error, not the "
              "measurement."),
    dict(file="start_nvidia_v3_dflash2_vision.bat", port=8092, art=NVIDIA, device_state_slots=1,
         label="NVIDIA ModelOpt + DFlash2 + Vision", model_id="qwen3.8-27b-nvidia-v3-dflash2-vision",
         spec="dflash2", draft=9, vision=True, lm_head=True, ctx=262144, kv_dtype="fp8",
         tok=351.0, acc="45.5%", runtime="11.4 GiB", free="1.20 GiB",
         note="NVIDIA's ModelOpt quantization of the base model, built by this port: its NVFP4 MLP "
              "imported on all 64 layers and its FP8 attention re-encoded from the BF16 base. Same "
              "full-corpus perplexity as the official stock at 20% smaller, with no FP8 tensor where "
              "that has 146, and this lane reaches the full context where it caps below. The "
              "349.2/61.5% recorded until 2026-09-30 was taken 2026-09-24, before the workspace "
              "grew; on 2026-09-30 this lane read 10.3 GiB and 2.91 GiB free at 56.2% acceptance with "
              "a byte-identical digest across the tiled saturation guard (current figures beside this note). Depth changed from 7 to 9 on 2026-10-09. The "
              "2026-09-30 sweep left 7 because its short-domain worst case was a tie (+0.3%, well "
              "inside one invocation's spread), which is no evidence either way; re-measured on the "
              "served regime at the served sampling, depth 9 leads by 13.2% on 36,000 characters of "
              "real code (258.5 against 228.3 tok/s, spreads 0.3/0.7%) and loses 8.9% on 36,000 "
              "characters of Chinese (295.9 against 324.8). Maximin over the two served domains takes "
              "depth 9, as do the short-domain mean and the mean over both sets. The proposal head was "
              "measured on this lane twice on 2026-10-10 and the two protocols disagree. At the served "
              "sampling, an interleaved four-run A/B reads 329.5/323.6 tok/s and 45.9% acceptance with "
              "`--proposal-head optimized` against 257.2/257.9 and 35.9% without, so the flag stays. At greedy the "
              "same lane reads 38.3% and 270 tok/s without it against 28.8% and 226 with it. The served "
              "protocol decides, and the greedy arm is kept in the record because the disagreement is a "
              "property of the accept rule rather than noise: a frequency-ranked shortlist truncates the "
              "argmax a greedy target asks for far more often than it truncates a sampled one; both "
              "protocols are recorded above."),
    dict(file="start_nvidia_v3_mtp4_vision.bat", port=8093, art=NVIDIA, device_state_slots=1,
         label="NVIDIA ModelOpt + MTP4 + Vision", model_id="qwen3.8-27b-nvidia-v3-mtp4-vision",
         spec="mtp", draft=4, vision=True, lm_head=True, ctx=262144, kv_dtype="k8v4",
         tok=201.1, acc="47.4%", runtime="12.3 GiB", free="1.38 GiB",
         note="KV format moved fp8 -> k8v4 on 2026-10-13, decided on the served-length code cell (k8v4 145.7 against fp8 136.3, +6.5% against a 2.4% spread, six interleaved rounds); the disclosed costs are 11.0% of the short code cell and 6.6% of long Chinese, and the code cell's acceptance reads 47.7% where the previous fp8 measurement read 52.2%. Depth 4 measured fastest of 2-5 here, and the largest correction in the table: d5 read "
              "228.3 on the 2026-09-17 records, which the warmup transient accounts for almost "
              "entirely, and measures 167.8 with it excluded. Depth 4 against depth 5 is 223.4 "
              "against 167.8, +33%, and d4 also accepts 61.4% against 38.2% -- the one lane where "
              "acceptance and throughput agree, which is why the contaminated figure looked "
              "plausible. Re-measured 2026-09-28, interleaved two rounds. **The 223.4/61.4% no "
              "longer reproduces either**: 2026-09-30 reads 208.7 at 53.1%, and 53.1% is what this "
              "lane returns at --prefill-chunk 4096 as well, with a byte-identical digest, so the "
              "depth comparison rests on the same stale population as QUASAR's and has not been "
              "re-measured since."),
]

# Flags every profile ships, in the order the launcher renders them. A value of None marks a
# flag that takes no argument. Keep this list in step with the launcher template: the generator
# renders it verbatim, and regeneration is expected to be byte-identical.
#
# `--prefill-chunk` is 8192, and 4096 was measured and rejected. It is the width the unified
# workspace reservation is maximised over (`startup.cpp`: `max_width = min(prefill_chunk,
# capacity)`), so it is a direct memory lever: 4096 takes the attention workspace from 2.246 GiB to
# 1.130 GiB and lifts free VRAM across the eight lanes from 1.51-3.43 GiB to 2.83-3.33 GiB, with KV
# capacity unchanged at 262,144 and pages 4,096/4,096. It costs prefill, measured three interleaved
# rounds per arm at depth ~19.2k: 13,077 tok/s against 12,770, so -2.3%, the two clusters disjoint
# (0.37% and 0.52% within-arm spread). Decode is unaffected -- three lanes measured at both widths
# returned identical acceptance and byte-identical digests.
#
# It is not used because **262,144 is served at 8192 on all eight lanes**, verified by starting each
# one through its own launcher. The 4096 experiment bought margin, not context, and margin was not
# the binding constraint; it traded measured throughput for headroom that nothing was short of.
# Recorded here because the margin it bought is real and the finding behind it is not the flag: the
# workspace is oversized by the split-planning rule, not by this width. See the next comment.
#
# The rule worth changing was upstream's, and it was not this one. `select_tiled_partition` selects
# splits by wave balance alone, and more splits always balance better, so it walks to its cap of 8 --
# while each split costs a full FP32 accumulator of head_dim depth per head per width. At 24 heads and
# head_dim 256 that cap held 1.62 GiB of partials for work that was never short of occupancy: 1536
# query tiles against a threshold of 136. Adding the term FlashAttention's rule carries -- 1 split
# once the tiles already fill 80% of the SMs, because "we also don't want too many splits as that
# would incur more HBM reads/writes" -- returns 1.3 GiB of free VRAM per lane at no prefill cost: three
# interleaved rounds per arm gave +3.4% prefill at depth ~45k with disjoint arms, and -0.3% at ~131k
# with overlapping arms. Output is unchanged -- identical acceptance and byte-identical digests on all
# eight lanes -- and all five KV storage types pass the FP64 oracle. The earlier attribution to
# `causal_partition_target`'s flat 2*SM budget was wrong: that governs the small-width families, whose
# buffers are tens of MiB, not the tiled prefill family that dominates.
INVARIANT_FLAGS: list[tuple[str, str | None]] = [
    ("--context-capacity", "auto"),
    # Upstream 6dd2b1b4e lowered kDefaultMemoryHeadroomBytes from 1 GiB to 512 MiB. On Windows 11
    # WDDM, CUDA graph capture + driver allocations consume ~430 MiB of planning headroom and leave
    # only ~80 MiB CUDA free, pushing VidMm into PCIe Shared System Memory eviction: measured
    # 2026-11-11 across all eight lanes with ninfer_bench.exe, 512MiB stalls every lane to
    # 31.7-86.3 tok/s, 768MiB still stalls three of four MTP4 lanes (31.2-51.5 tok/s), and 1024MiB
    # recovers bandwidth when idle desktop VRAM is high, but post-startup speculative calibration
    # consumes ~152 MiB further and pushed 1024MiB down to ~60-124 MiB cuda_free under desktop load.
    # Measured 2026-11-26 in an interleaved ladder: 1536MiB keeps all tested critical lanes >= 262,144
    # KV tokens (quasar_dflash2 382,588 @ 1061-1175 MiB free / 311.4-316.5 tok/s; quasar_mtp4 320,398 @
    # 1071 MiB free / 193.2 tok/s; swift_dflash2 301,186 @ 1478 MiB free / 349.9 tok/s) with > 1 GiB
    # free VRAM cushion. C++ kDefaultMemoryHeadroomBytes stays 512 MiB.
    ("--memory-headroom", "1536MiB"),
    # kv-dtype used to sit here and is a per-profile flag now (varying_flags, rendered from each
    # row's kv_dtype). It moved on 2026-10-09, after the A/B the previous comment here described: a
    # global k8v4 was refused because the effect is artifact-dependent, and one lane measured a gain
    # from it.
    ("--prefill-chunk", "8192"),
    ("--max-concurrency", "1"),
    # Upstream b9114396 (2026-10-04) replaced the context cache and collapsed these five bounds into
    # one shared Host quota: --host-state-slots, --host-kv-mib, --max-shared-prefixes,
    # --max-private-continuations and --max-long-anchors-per-continuation no longer exist, and
    # --context-cache-policy went with them because the new ContextCacheOptions has no policy field.
    # 8192 MiB is the value the old pair carried (16 slots out of a pinned 8 GiB), so this is the
    # direct translation rather than a new choice; it is re-measured, not assumed, because the new
    # cache sizes host State/KV, pause snapshots and in-flight destinations together.
    ("--host-cache-capacity", "8192MiB"),
    ("--preserve-thinking", None),
    ("--thinking-budget", "4096"),
    ("--pending-timeout", "600s"),
    # The template the lane renders with. The launcher resolves %TEMPLATE% beside itself; a harness
    # gets the source-tree path from launcher_args. Without this the lane inherits whichever template
    # its artifact happens to embed, and the two shipped artifacts embed different ones.
    ("--chat-template", "%TEMPLATE%"),
]


def by_file(name: str) -> dict[str, Any]:
    for profile in PROFILES:
        if profile["file"] == name:
            return profile
    raise KeyError(f"no profile shipping {name}")


def by_model_id(model_id: str) -> dict[str, Any]:
    for profile in PROFILES:
        if profile["model_id"] == model_id:
            return profile
    raise KeyError(f"no profile with model id {model_id}")


def varying_flags(profile: dict[str, Any]) -> list[str]:
    """The per-profile flags, each rendered as one line on the launcher's continuation chain.

    kv-dtype belongs here rather than among the invariant flags because its measured effect is
    artifact-dependent: interleaved on the published cell, the same change is +13.8% decode and
    +9.5 acceptance points on the QUASAR lane and -0.1% / +0.9 on NVIDIA, with acceptance moving
    deterministically in both directions on other lanes' cells.
    """
    out: list[str] = []
    if profile["vision"]:
        out.append("--vision")
    if profile["spec"] != "none":
        out.append(f"--spec {profile['spec']}")
        out.append(f"--draft-tokens {profile['draft']}")
        if profile["lm_head"]:
            out.append("--proposal-head optimized")
    out.append(f"--kv-dtype {profile['kv_dtype']}")
    return out


def ordered_flags(profile: dict[str, Any]) -> list[tuple[str, str | None]]:
    """Every flag the launcher passes, in shipped order.

    The generator renders this verbatim and regeneration is checked for byte-identity, so the
    positions matter: the per-profile flags come first, then the bound ones.
    """
    out: list[tuple[str, str | None]] = [(token, None) for token in varying_flags(profile)]
    # --device-state-slots is VRAM-bound, so it stays a per-profile field rather than a shared
    # constant, but every profile ships 1. It is "extra checkpoint capacity beyond active lanes":
    # how many conversations can keep a cached state at once. Until 2026-09-19 the engine had no
    # eviction, so once these were exhausted prefix reuse stopped permanently until restart
    # (upstream issue #251, "no LRU eviction observed"; reproduced here with 1: reuse held for 3
    # conversations, then every later request re-prefilled from the root, silently). The port's
    # active-capture reclaim landed on 2026-09-19 and measured the cliff gone -- 12/12 conversations
    # reusing at 1, 2, 4 and 8 alike, while 8 costs ~1.3 GiB of runtime and 13.6% of decode on
    # QUASAR DFlash2. That reclaim was a change to the pre-b9114396 context cache, and upstream's
    # replacement does not carry it (see the module docstring), so what the value rests on now is the
    # quota it is paired with: measured 2026-10-06, the shipped acceptance shape (12 conversations x
    # ~20,000 tokens) reuses 99.8% x12 and interleaved conversations hold to 52 and fail at 56 -- the
    # host quota in state images, ~55 x 147 MiB. This port's workload is 8, so 1 stands with the
    # numbers beside it rather than as a carried-forward trade. A larger value buys retained-state
    # capacity for interleaved conversations, which is now measured at the shipped quota only.
    #
    # The ladder below was measured on the superseded slot model: it varied --host-state-slots, which
    # upstream b9114396 replaced with --host-context-mib (later renamed --host-cache-capacity). It is kept because the finding is about the
    # *shape* of the bound rather than its unit -- what has to be covered is the live shared prefixes
    # plus the live private continuations, and the private side is the pressure, because an agent
    # session forks on every tool call and each fork is a continuation that needs a slot. The
    # five-prompt resend test gives 3/5 hits at 59.1% at 8 with the private bound at 8 (five prefixes
    # plus five continuations against eight slots, so the last two prefixes are evicted), 5/5 at 98.5%
    # at 12, and 5/5 at 98.6% either way when the private bound drops to 2. Measured 2026-09-21 through
    # start_bounds.cmd; raising it cost nothing at startup (the same 2,740 MiB free and 10,996 MiB
    # reserved at 8, 12 and 16) because it only decided how much of the already-pinned 8 GiB host KV
    # may be used. The collapsed quota has not been re-laddered.
    #
    # Which states occupy the pool, from the request log at 8/8: private_owners_evicted 7,
    # shared_owners_evicted 0, peak host_state_slots 8. The shared prefixes are never evicted, they are
    # never retained -- the slot is gone before the capture can claim it -- and all the pressure is the
    # private side, where the engine now retains continuations and reclaims the oldest only under
    # pressure (upstream #251; that reclaim was part of the same superseded cache -- upstream's #366
    # announces the rewrite that replaced it and names #177/#179/#251 among the reports it answers,
    # asking reporters to re-test). That reclaim keeps the current request working, not every prefix, so the
    # pool has to be sized for the states the engine actually keeps rather than for the prefixes alone.
    # The same bounds gave 5/5 on 2026-09-17 (commit 93181817); #251 landed on 2026-09-19 and changed
    # how many states a conversation keeps, and nothing re-ran the claim.
    #
    # 16 is derived rather than chosen: the other two bounds admit at most 7 shared prefixes plus 8
    # private continuations, so 15 covers every configuration they permit and 16 is that plus one.
    # Measured on the agent shape -- one 16,154-token prefix, six forks, then the original prompt again
    # -- the prefix survives the fan-out at 8, 12 and 16 alike, and the forks are what is evicted, 4, 3
    # and 2 as the pool grows. That is the intended priority, and it is why the private bound is the
    # wrong knob to lower: an agent session forks on every tool call.
    #
    # What the pool costs, from our own startup lines: 1.46 GiB at 8 slots, 2.19 at 12 and 2.92 at 16
    # -- about 187 MiB per retained state, linear across the three points. An independent NVFP4 build
    # for the same Gated-DeltaNet architecture quotes roughly 75 MB per sequence for the recurrent
    # state alone, which is a different accounting and not a corroboration; do not cite it as one.
    #
    # Historically, `--context-cache-policy rolling` shipped enabled (now retired after upstream's context-cache rewrite): once the pools are full, publishing a conversation's
    # newest checkpoint means replacing a resident, and by default that needs two matching reuse domains
    # or explicit evidence -- which one append-only conversation never has, so its reusable frontier
    # pins (measured: 52,723 tokens, TTFT 2.6 s -> 15.1 s at 65k -> 117k context). `rolling` values a
    # capture against replacing any resident and lets the fold decide, so the frontier then tracks
    # conversation (104,283 of 117,180, TTFT 4.1 s). It was proposed upstream as opt-in for shared
    # multi-tenant servers, where it can evict a prefix another conversation still wants; this is a
    # local single-owner product, and two saturating conversations measured byte-identical to the
    # default policy, so there is no second tenant to protect here.
    #
    # --spec dflash2's draft is trained on the stock model, so it is tied to that distribution rather
    # than to the engine. Measured here with dflash2_real_test: acceptance is 21/21 on the QUASAR QAT
    # artifact and 20/31 on NVFP4-full, both non-stock weights, so quantisation-aware training and
    # requantisation keep the draft valid. A behaviour finetune does not: a third-party conversion
    # recipe reports 3-5% acceptance on one, decode falling from ~180 to ~70 tok/s, and recommends
    # --spec mtp there because the MTP head ships inside the finetune. The choice between the dflash2
    # and mtp lanes is therefore about what an artifact's weights are, not about which route is
    # faster.
    #
    # What is NOT settled, measured 2026-09-21 and left open deliberately rather than guessed:
    #
    # Prefix sharing here is conditional on the frontend declaring a stable prefix. Two conversations
    # carrying 12,000 byte-identical tokens -- once inside the user turn, once as a shared system
    # message -- both reported `root` and zero cached, so a common prefix nobody declared is never
    # shared. A radix tree shares it automatically, which makes automatic discovery the one advantage
    # of that design this engine lacks; how often a real workload carries such a prefix is unmeasured,
    # and that is what would size the decision.
    #
    # Answered 2026-09-22 from a live 51-request agent log: such a prefix is not rare, it is every
    # conversation switch. An agent carries its system prompt and twelve tool definitions identically
    # on every request, at a tool boundary the frontend does declare, and the log shows every cache
    # hit as `private endpoint`, none shared, with a conversation switch costing a 59.6 s cold
    # prefill at 171,953 tokens.
    # Recorded with the startup configuration it was measured under and every request's cache path.
    #
    # Resolved 2026-09-22: the boundary the frontend declares is not the boundary this protocol uses.
    # The OpenAI request path clears allow_engine_automatic_shared_prefixes -- the protocol defines
    # its own write policy -- so the frontend's three automatic shared opportunities are never
    # declared, and the serve layer's automatic target is the end of the last message, which is the
    # whole prompt. A request whose prompt differs before that point is skipped at the shortlist key
    # before a plan is asked; one whose prompt matches is offered the candidate and loses the
    # selection to private_response_replay. A declared boundary
    # (prompt_cache_breakpoint: {mode:"explicit"}) is published and served: two sessions sharing a
    # system message reused 301 of 344 tokens as `shared prefix`. That was measured 2026-09-22, on the
    # Jinja path: the native renderer landed 2026-09-23 and left MessagePartBoundary and
    # LeadingInstructionBoundary unset, which took the declared-boundary arm off /v1/chat/completions
    # for the interval 2026-09-23..2026-10-03. ADR-0012 recorded that as a design choice; it was a
    # divergence from the Jinja path, and both locations resolve again as of 2026-10-03. So a shared
    # owner is not "never
    # retained" -- shared_reuse_candidates counts the index entry reaching the plan -- and the
    # degradation below is real but not the cause. Three counters in RuntimeStats carry the decision:
    # shared_reuse_candidates, shared_reuse_declined, shared_reuse_key_mismatch.
    # docs/adr/0009-shared-prefix-served-where-declared.md records the attribution.
    #
    # Measured out along the way, each by rebuilding and re-running the same reproduction: the pools
    # (host KV 653 MiB of 8 GiB, 2 of 16 state slots, so neither is the constraint); the
    # materialization search budget, whose absolute grant ceiling of 250 ms raised to 5 s left
    # shared_stable_prefix at 0 and search_budget_exhaustions at 1, unchanged and reverted; the
    # shared retention weight, RetentionClass::SharedStable raised from 0 to 16, unchanged and
    # reverted; and crediting the engine's own structural boundary in the projection's credit test,
    # unchanged. All four were readings of the code and none survived the measurement.
    #
    # Whether recency beats the fold is unresolved. A diagnostic recency policy (oldest resident as the
    # victim, value gate bypassed) did change the eviction behaviour -- two shared owners evicted where
    # the fold evicts none -- while leaving the retained set identical, which contradicts the model of
    # what it does. The next attempt needs a per-entry use stamp and attribution of which entry was
    # evicted before it can conclude anything, so no conclusion is recorded here.
    out.extend([("--host", "127.0.0.1"),
                ("--port", str(profile["port"])),
                ("--model-id", profile["model_id"]),
                ("--max-context", str(profile["ctx"]))])
    out.extend(INVARIANT_FLAGS)
    return out


def launcher_args(profile: dict[str, Any], port: int | None = None,
                  model_id: str | None = None, max_context: int | None = None) -> list[str]:
    """The serve argument list for a profile, exactly as the launcher passes it.

    This is the interface the measurement harnesses should use. When they build their own
    argument list instead, their records stop describing what ships -- which happened: the
    cache bounds, the thinking budget and the model ids were all missing from the harness, so
    its numbers came from flags no launcher ships.

    Three overrides exist because a harness genuinely differs from a launcher:

    - ``port``: a harness must bind its own port, because the shipped one may already be
      serving. Every harness overrides it.
    - ``model_id``: the engine enforces the id on every request, so a harness needs one it
      controls. Every harness overrides it.
    - ``max_context``: the effort probe uses a small context. One caller.

    Anything else a harness needs -- a request log, a different thinking budget -- it appends,
    which is why this returns a plain list.
    """
    args: list[str] = []
    for flag, value in ordered_flags(profile):
        if flag == "--port" and port is not None:
            value = str(port)
        elif flag == "--model-id" and model_id is not None:
            value = model_id
        elif flag == "--max-context" and max_context is not None:
            value = str(max_context)
        if value == "%TEMPLATE%":
            value = template_path()
        if value is None and " " not in flag:
            args.append(flag)
        else:
            args.extend(flag.split())
            if value is not None:
                args.append(value)
    return args


def launcher_env(profile: dict[str, Any] | None = None) -> dict[str, str]:
    """The environment a profile's server must run under, exactly as the launcher sets it.

    The same argument as `launcher_args`: a harness that starts Serve has to start it the way the lane
    starts it, or its numbers describe a configuration nobody ships. A launcher renders these as `set`
    lines; a harness must pass them to `Popen`.

    This is where the lanes pin the CUDA wait schedule while the engine's own default stays upstream's
    (`NINFER_CUDA_SYNC`, see docs/cli.md). Measured 2026-09-25 with six interleaved Serve processes per
    condition: `spin` costs 0.18 to 0.31 of a core and buys no measurable latency -- TTFT 1.3 to 1.9 ms
    apart against 3.0 to 15.5 ms spreads, both idle and with half the machine's logical processors held
    busy by host work, which is the condition NVIDIA names under which a spin-wait should pay.
    The spread above is wider than the difference, which is why the default is left untouched.

    The profile may be None, for a harness that composes its own command line without a table profile.
    Today the environment is the same for every lane -- it is a property of the wait schedule on this
    port, not of one profile's flags -- so the parameter is the seam if that ever has to change.
    """
    return {"NINFER_CUDA_SYNC": "blocking"}


def launcher_environment(profile: dict[str, Any] | None = None) -> dict[str, str]:
    """`launcher_env` merged over this process's environment, ready for `Popen(env=...)`.

    A harness must call this rather than `launcher_env` directly: `Popen` replaces the environment
    wholesale, so passing only the lane's own variables would drop PATH and the rest.
    """
    return {**os.environ, **launcher_env(profile)}


def cli_args(profile: dict[str, Any]) -> list[str]:
    """The flag subset the offline CLI accepts, for test_prompt.bat and test_vision.bat.

    The CLI is a different interface from the server: it takes a prompt or messages file and
    rejects --host, --port, --model-id, --max-concurrency, the state slots, the host KV pool,
    the cache bounds and the timeouts. Generating the server's argument list into QUASAR_ARGS
    was wrong for exactly that reason, and running the helper is what showed it.

    The flags kept here are the ones both interfaces share, plus the proposal head, which the
    CLI does accept and the earlier hand-written value omitted.

    The template is written as a cmd variable rather than an absolute path, unlike every other
    consumer of `template_path()`. The difference is the consumer: this list is rendered into
    `launcher_env.bat`, a file that ships and is compared as text, so an absolute path would bake one
    machine's checkout into it and make the comparison fail on any other. The launchers resolve the
    same variable beside themselves, which is the shipped convention.
    """
    out: list[str] = []
    # The lane's template, resolved beside the launcher so the CLI harness renders with the same file
    # the launcher ships, wherever the archive was extracted or the repository lives.
    out.extend(["--chat-template", "%TEMPLATE%"])
    if profile["vision"]:
        out.append("--vision")
    if profile["spec"] != "none":
        out.extend(["--spec", profile["spec"], "--draft-tokens", str(profile["draft"])])
        if profile["lm_head"]:
            out.extend(["--proposal-head", "optimized"])
    out.extend(["--max-context", str(profile["ctx"])])
    # The bound flags come from INVARIANT_FLAGS rather than being restated here, which is the drift
    # class the profile consistency gate exists to catch. kv-dtype is per-profile and comes from
    # the row.
    for flag, value in INVARIANT_FLAGS:
        if flag in ("--context-capacity", "--memory-headroom", "--prefill-chunk") and value is not None:
            out.extend([flag, value])
    out.extend(["--kv-dtype", profile["kv_dtype"]])
    return out


def all_profiles() -> Iterable[dict[str, Any]]:
    return iter(PROFILES)
