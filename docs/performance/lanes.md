# 8-lane matrix: model, artifact, lane, and measured configuration

This document records the eight shipped launcher profiles: four model lines
(QUASAR QAT, NVIDIA ModelOpt, NVFP4-full/unsloth, Swift 1.5), each shipped as
a DFlash2 lane and an MTP lane, all at the native 262,144 context with Vision.
`tools/release/profiles.py` is the single authority for what ships — this
document explains the mapping and the measurement rationale behind it.

## The four model lines

| Model line | Artifact file | Source | Full-corpus PPL (fp8 KV, 2026-10-07) | Role |
|---|---|---|---|---|
| QUASAR QAT | `qwen3_8_27b_nvfp4qat.v3.ninfer` | QUASAR-QAT quantisation-aware training | **4.684860 — best** | Accuracy reference; recommended line |
| NVIDIA ModelOpt | `qwen3_8_27b_nvfp4nvidia.v3.ninfer` | NVIDIA ModelOpt, built by this port | 4.686759 | Within noise of QUASAR; 20% smaller than official stock |
| NVFP4-full | `qwen3_8_27b_nvfp4full.v3.ninfer` | unsloth requantisation, BF16 exceptions kept | 4.724219 | MTP lane image; BF16 exceptions worth +21.4 acceptance points |
| NVFP4-full no-ex | `qwen3_8_27b_nvfp4full_noex.v3.ninfer` | unsloth, nine BF16 exception parents re-encoded to NVFP4 | 4.727636 | DFlash2 lane image; exceptions re-encoded to fit 262k+Vision |
| Swift 1.5 | `qwen3_8_27b_nvfp4swift15.v3.ninfer` | UkisAI Swift 1.5 finetune, re-encoded by this port | 4.755739 | Both Swift lanes |

PPL is fixed-corpus causal perplexity (`ninfer-perplexity --corpus`, full
corpus, fp8 KV). Lower is better. The `nvfp4qat` line is documented as "the
recommended line" in `docs/perplexity-baseline.md`; `nvfp4nvidia` is within
measurement noise of it (4.686759 vs 4.687083). No artifact is best on every
domain — see the per-domain breakdown in `docs/perplexity-baseline.md`.

## The eight lanes

| Launcher | Model line | Lane | Artifact | Draft | KV dtype | Context | Decode tok/s | Draft acceptance |
|---|---|---|---|---|---|---|---|---|
| `start_quasar_v3_dflash2_vision.bat` | QUASAR QAT | DFlash2 | nvfp4qat | 7 | k8v4 | 262,144 | 371.0 | 59.9% |
| `start_quasar_v3_mtp4_vision.bat` | QUASAR QAT | MTP4 | nvfp4qat | 4 | fp8 | 262,144 | 224.3 | 56.1% |
| `start_ninfer_v3_dflash2_vision.bat` | NVFP4-full no-ex | DFlash2 | nvfp4full_noex | 9 | fp8 | 262,144 | 240.4 | 32.8% |
| `start_ninfer_v3_mtp4_vision.bat` | NVFP4-full | MTP4 | nvfp4full | 4 | fp8 | 262,144 | 181.7 | 55.2% |
| `start_swift_v3_dflash2_vision.bat` | Swift 1.5 | DFlash2 | nvfp4swift15 | 7 | fp8 | 262,144 | 336.1 | 63.5% |
| `start_swift_v3_mtp4_vision.bat` | Swift 1.5 | MTP4 | nvfp4swift15 | 5 | k8v4 | 262,144 | 214.0 | 60.7% |
| `start_nvidia_v3_dflash2_vision.bat` | NVIDIA ModelOpt | DFlash2 | nvfp4nvidia | 9 | fp8 | 262,144 | 344.9 | 53.5% |
| `start_nvidia_v3_mtp4_vision.bat` | NVIDIA ModelOpt | MTP4 | nvfp4nvidia | 4 | k8v4 | 262,144 | 168.8 | 57.1% |

Decode tok/s and acceptance are from `tools/release/profiles.py`, holding the `2026-11-26` 8-lane fold (`0c64f4419c33`) with the two QUASAR lanes re-fingerprinted and folded on `2026-11-27` from `tools/release/lane_figures.json` after rebuilding QUASAR with exact `grouped_mse` and standalone DFlash2 `context_key`/`context_value` NVFP4 parents (`quasar_dflash2` `371.0 tok/s / 59.9%`, `quasar_mtp4` `224.3 tok/s / 56.1%`; note `code` is an `N=1` seeded trajectory and greedy `T=0` real-text controls tied the pre-rebuild artifact within `0.06pp` on code and `-0.43pp` on Chinese). That module's docstring carries the protocol note and the run level. These
are the published figures, and `MEASURED_ENGINE` records the engine they came from, so
`check_lane_figures.py` fails if the table and the tree disagree on it.

**Measurement status (2026-11-27).** These figures describe the current engine (`0c64f4419c33`, running with `--memory-headroom 1536MiB` in `INVARIANT_FLAGS` to clear Windows WDDM Shared System Memory eviction across all eight lanes after post-startup speculative calibration, leaving `1.04-1.48 GiB` free VRAM and `295,432-403,701` KV tokens). The `2026-11-26` 8-lane fold's run level was `+5.1%` median against the previous table (range `-9.6%` to `+36.3%`, with `quasar_dflash2` recovering from `235.6` to `321.1` tok/s before the `2026-11-27` QUASAR rebuild raised it to `371.0` tok/s), and acceptance on `quasar_mtp4`, `ninfer_dflash2`, and `swift_mtp4` reflects fixing `parse_spec_jsonl` in `tools/release/v3_profile_matrix.py` to count only `event == "request_done"` and skip both the 16-token probe and warmup request (`skip=2`). Note that upstream's `--spec-length-policy` default (`adaptive`) was tested interleaved against `fixed` on `start_ninfer_v3_dflash2_vision.bat` (`code`, `seed=1234`, default sampling) and measured 31.98% vs 32.39% (-0.41pp), ruling it out as the cause of the -8.8pp acceptance shift from `3959d3d68b6e`. The earlier 2026-11-03 interleaved comparison notes remain in `tools/release/profiles.py`.

## Which artifact is "best"

**Accuracy:** QUASAR QAT (`nvfp4qat`) is the recommended line at 4.687083 PPL.
NVIDIA ModelOpt (`nvfp4nvidia`) is within noise at 4.686759. The difference
is not statistically meaningful on this corpus.

**Decode throughput:** Across the `2026-11-26` 8-lane fingerprint and the `2026-11-27` QUASAR QAT rebuild re-fingerprint (`0c64f4419c33`), QUASAR QAT DFlash2 leads the table at
371.0 tok/s on `code`, against NVIDIA ModelOpt DFlash2 at 344.9, Swift 1.5 DFlash2 at 336.1, and
NVFP4-full no-ex DFlash2 at 240.4 (under stochastic `temperature=1.0`, `seed=1234`). These are the table's own cells. This page publishes
decode and accuracy; it does not rank lanes on prefill, which is measured per
configuration and is not recorded per lane here.

**There is no single "best" artifact.** QUASAR QAT (`nvfp4qat`) is the accuracy reference (with NVIDIA ModelOpt within noise), while the fastest DFlash2 decode lane has alternated between NVFP4-full no-ex (365.3 tok/s on 2026-11-03), NVIDIA ModelOpt (358.7 tok/s on 2026-11-11; 344.0 tok/s on 2026-11-26), and Swift 1.5 (388.0 tok/s in the 2026-11-15 fingerprint). The choice depends on the workload: accuracy-sensitive workloads should use QUASAR or NVIDIA; throughput-sensitive workloads should pick whichever DFlash2 lane leads on their domain.

## KV dtype: fp8 vs k8v4, decided per lane

KV dtype is a **per-lane** field, not a global choice. A global k8v4 was
refused because the effect is artifact-dependent:

- **k8v4 wins on:** QUASAR DFlash2 (+13.8% decode, +9.5 acceptance), NVIDIA
  MTP (+6.5% decode), Swift MTP (+2.4% decode on the code cell)
- **fp8 wins on:** QUASAR MTP (+2.6% decode), Swift DFlash2 (+7.3% decode),
  ninfer DFlash2/MTP (+7.0% on MTP), nvidia DFlash2

Each lane's `kv_dtype` is recorded in `profiles.py` and rendered into its
launcher. Do not change one lane's KV dtype without re-measuring that lane on
the interleaved window — the effect is artifact-dependent and can reverse
between lanes.

## Draft numbers

Draft numbers were re-swept per lane on the interleaved window:
- QUASAR DFlash2: 7 → 9 → 7 (depth 9 won at fp8; the merged-engine re-derivation reversed it on the deciding cells)
- QUASAR MTP: 5 → 4 (depth 4 wins on maximin over served cells)
- ninfer DFlash2: 7 → 9 (depth 9 leads on all three served treatments)
- ninfer MTP: stays 4 (depth 5 loses long code by 26%)
- Swift DFlash2: stays 7 (maximin over served domains)
- Swift MTP: 4 → 5 (reverted at k8v4, then re-applied once maximin compared each option's worst deciding cell)
- NVIDIA DFlash2: 7 → 9 (depth 9 leads on served code)
- NVIDIA MTP: stays 4 (unchanged since the contaminated 2026-09-17 sweep; neither the 223.4/61.4% pair nor a later depth-5 arm reproduces, so the value is retained rather than re-decided)

MTP is hard-capped at 5 (`include/ninfer/types.h:66`, validated in `src/product/speculative_options.h:60`).

## Maintaining these figures

`lane_figures.json` records the engine sha256 and per-cell measurements. After
any engine rebuild, run `python tools/bench/lane_fingerprint.py` to detect
drift. A single fingerprint run is **not** comparable with the published table
— use `tools/release/v3_profile_matrix.py` (interleaved window) to produce
figures for `profiles.py`. The `check_lane_figures.py` gate verifies that
`lane_figures.json` matches the current engine and the published table; drift
on DFlash2 lanes after a rebuild is expected until re-measured with the
interleaved window.

## Related documents

- `tools/release/profiles.py` — the single source of truth for what ships
- `docs/perplexity-baseline.md` — accuracy protocol and full-corpus PPL figures
- `docs/performance/methodology.md` — measurement and publication rules
- `docs/maintainer/build-system.md` — CMake targets and build configuration
- `docs/upstream-reports/fork-divergence.md` — the port-delta ratchet and merge procedure
