# Serving performance

Published measurements for this Windows port use one NVIDIA GeForce RTX 5090 through NInfer's public HTTP serving route.

This port ships **eight** launcher profiles. Their measured figures, the exact argument set each one
starts, and the measurement rules behind the numbers are in
[`docs/performance/lanes.md`](performance/lanes.md), rendered from `tools/release/profiles.py`.

Read the [measurement and publication rules](performance/methodology.md) for workload definitions,
metric formulas, statistics, comparison requirements, and the standard result-page format.

## Upstream DGX Spark report

Upstream publishes DGX Spark measurements for Qwen3.8-Flash-Next (NVFP4 Main experts,
block-FP8 MTP experts, and a Q4 optimized draft head, single Spark and dual-Spark TP2) in
[Qwen3.8-Flash-Next serving performance](performance/qwen3.8-flash-next.md).
This Windows RTX 5090 port does not ship or measure DGX Spark or Qwen3.8-Flash-Next checkpoints;
Flash Next's current execution scope is documented [here](maintainer/qwen4_exp-model.md).

## What this port does not publish

Upstream publishes per-checkpoint result pages and model cards for the RTX 5090 artifacts it ships:
Inkling-2-Mini, Qwen3.6-27B, Qwen3.6-35B-A3B, and the Qwen3.8-27B `groupwise-int` and `nvfp4` images. This port
ships none of those checkpoints, measures none of them, and keeps no copy of their model cards (the
[Inkling-2-Mini page](performance/inkling2-mini.md) retains upstream's RTX 5090 record).
[Upstream's README](https://github.com/Neroued/ninfer#readme) is their authority.

GLM has no published performance page here. Current port capabilities are listed in the
[README](../README.md#capabilities-and-limits).

## Reading the results

| Question | Metric to use |
|---|---|
| How fast is prompt processing or an individual decode phase? | Prefill phase, Server TTFT, Decode phase |
| How long does the full fixed request set take? | Corpus makespan, Corpus decode, Requests/s |
| What aggregate decode rate is sustained at a full batch? | Steady decode |
| How much time does a decode execution take at a given batch? | Full-batch step |

These rates use different time boundaries. Current server TTFT follows the production first-token
boundary; older serial reports used a phase sum. Preserve each run's metric definition, as described
in the [methodology](performance/methodology.md#metrics-and-statistics). External streaming TTFT has
its [own benchmark contract](../tools/bench/ttft/README.md). Stochastic runs can generate different
token totals even with the same prompts and seeds. Output-limit and repetition samples remain
labeled in the measured corpus; throughput alone does not establish successful task completion. Each
model page records completion outcomes with its measurements.

## Related references

- [Serving benchmark runners](../tools/bench/README.md#serving-corpus-benchmark): usage and local report files.
- [Engine and Op benchmarks](../bench/README.md): their separate measurement scopes and commands.
- [Capability evaluation](../eval/README.md): evaluation workflow; published scores live in the
  [model cards](../model-cards/).
- [Perplexity](perplexity.md): offline causal-scoring measurement and comparison rules.
