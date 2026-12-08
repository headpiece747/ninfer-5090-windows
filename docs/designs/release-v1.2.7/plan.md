# v1.2.7 release plan

Status: packaged and locally verified; ready for branch cut
Owner: Tobias

## Why a release, not just commits

`v1.2.6`'s archive (`18ceab413` on `main`) carries engine `3959d3d68b6e`. `dev` now builds engine
`53773912b53b`, synchronizing upstream `Neroued/ninfer@dev` (`d9ad9dea4`..`dc60e8e94`) alongside
Windows WDDM headroom calibration, licensing completeness, and end-user packaging fixes:

- **Upstream Synchronization (`d9ad9dea4`..`dc60e8e94`) & Scope Governance**: Kept `src/models/`
  and `src/serve/` aligned with `upstream/dev` (`0` commits ahead on `upstream/dev`), documented
  port scope and upstream-alignment rules in `AGENTS.md` and
  `docs/upstream-reports/fork-divergence.md`, clarified OpenAI `thinking_budget` vs Anthropic
  `thinking.budget_tokens` handling (`Neroued/ninfer#455`) in `docs/serving.md`, and eliminated
  unused Windows-only diffs (`src/serve/operational_log.h`, `MillisecondTimerResolution`/`winmm`
  duplication, `frontend/prompt.h`, and `qwen3_5/config.*`).
- **WDDM Memory Headroom & Host Virtual Commit**: Updated launcher `--memory-headroom` to `1536MiB`
  (`295,432-406,590` KV tokens across all eight lanes, `986.7 MiB-1.33 GiB` free VRAM) and hardened
  harness startup against Windows virtual-commit / `cudaMallocHost` races alongside the `>=16 GiB`
  pagefile recommendation in `README.md`.
- **Licensing, Launcher Quoting & Converter Portability**: Added `tools/release/FFMPEG-GPL3-LICENSE.txt`
  (required beside LGPL v3 `FFMPEG-LICENSE.txt` per LGPL v3 §4(b)), completed third-party notices in
  `NOTICE` (XGrammar/dlpack/picojson, toml++, libjpeg-turbo 3.2.0, FFmpeg LGPL v3), quoted
  `"%TEMPLATE%"` across generated `.bat` launchers and `launcher_env.bat`, added `--device {cuda,cpu}`
  and dependency preflight checks to `build_model.py`, added a staged `chat_templates/` fallback in
  `tools/convert/qwen4.py`, and documented JIT prerequisites in `docs/weight-conversion.md`.
- **Gate & CI Fixes**: Fixed timeout detection in `check_test_baseline.py`, status and multi-turn
  cache checks in `soak.py`, `check_cache_capacity.py`, `probe_reasoning_effort.py`,
  `v3_profile_matrix.py`, `test_v3_compute_sanitizer.cmd`, and `.github/workflows/gpu.yml`.

## Version

**v1.2.7**, a patch release under `RELEASE_NOTES.md`'s versioning policy (no new artifact line or
container change since `v1.2.6`).

## What ships

- `ninfer-serve.exe`, `ninfer.exe`, `ninfer-perplexity.exe` built from `HEAD`, with `ninfer_ops.dll`,
  `ninfer_moe_cpu.dll`, the five FFmpeg DLLs, and `jpeg62.dll`.
- Root files: `README.md`, `RELEASE_NOTES.md`, `LICENSE`, `NOTICE`, `FFMPEG-LICENSE.txt`,
  `FFMPEG-GPL3-LICENSE.txt`.
- The eight generated launchers plus `launcher_env.bat`, `download_model.bat`, `download_model.py`,
  `build_model.py`.
- `upgrade_ninfer_v2_to_v3.py`, `chat_templates/`, `tools/convert`, `tools/artifact`, and the proposal
  ranking data.

## Certified Engine Identity

The archive built from this tree carries `ninfer-serve.exe` at
`53773912b53b32695e773a43c875a7f88448023846ac6c0d20929d56544350f6`, identical to `MEASURED_ENGINE` in
`tools/release/profiles.py`, so the published figures and the shipped binary match.

## Release target and branch

- Releases are published on **`origin`** (`headpiece747/ninfer-5090-windows`), where `v1.2.6` and its
  predecessors live. Because `upstream` (`Neroued/ninfer`) exists as a remote, release commands must
  pass `-R headpiece747/ninfer-5090-windows` explicitly.
- Work lands on `dev`. Consistent with `v1.2.4` through `v1.2.6`, `main` fast-forwards to `dev`
  (`git merge --ff-only dev`), is tagged `v1.2.7`, and publishes the archive and `SHA256SUMS` to `origin`.

## Gates before publishing

1. Fast & CI gates: `.githooks/pre-commit` (links, citations, encoding, profile consistency, port delta,
   converter/release pytest suite, `ruff`, `mypy`, `check_lane_figures.py`) and
   `tools/scripts/verify_as_ci.cmd`.
2. C++/CUDA suite & sanitizers: `tools/scripts/test_v3.cmd`,
   `tools/release/check_test_baseline.py --no-cache`, `tools/release/check_test_mutation.py`,
   `tools/scripts/test_v3_asan.cmd`, and `tools/scripts/test_v3_compute_sanitizer.cmd`.
3. Packaging & acceptance: `tools/release/package_release.py` (refuses Debug CRT, runs `pe_audit` and
   `check_archive_contents.py`) followed by `tools/release/check_release_archive.py`.

## Packaging and Acceptance Verification

- **Archive**: `ninfer-windows-v1.2.7-rtx5090.zip` (`573,661,693` bytes / `547.1 MB`, `98` entries;
  `SHA256SUMS` covers `97` files, all hashes verified by `check_archive_contents.py`).
- **Archive SHA-256**: `4e02342694984f55f26e7b207ba178554e854fb5e1586b926705c5d591a0bfb8`
- **Shipped Engine SHA-256 (`./ninfer-serve.exe` inside zip)**:
  `53773912b53b32695e773a43c875a7f88448023846ac6c0d20929d56544350f6`
- **Live Archive Acceptance (`tools/release/check_release_archive.py`)**:
  - Extracted to isolated temp path containing a space (`release check`) and launched
    `start_quasar_v3_dflash2_vision.bat`
  - `engine beside the launcher: True`
  - `build_model --list : PASS`, `tools.convert --help : PASS`
  - `serves from the extracted copy : True  ['qwen3.8-27b-quasar-v3-dflash2-vision']`
  - `chat : HTTP 200, 14 tokens`
  - `vision : HTTP 200, 16 tokens` (`exit 0`)
- **Runtime & Gate Summary on `53773912b53b`**:
  - `tools/bench/lane_fingerprint.py`: re-measured all `8` lanes (`median +0.7%`, range `-20.9%`
    to `+12.6%`), folded via `fold_lane_figures.py --apply` + `fold_doc_figures.py --apply` +
    `make_launchers_v3.py`.
  - `tools/release/verify_launchers_v3.py` (measured on `61f1cbb20f1e`): `8/8` launchers verified live (`295,432-406,590` KV tokens,
    `986.7 MiB-1.33 GiB` startup free VRAM, text & image HTTP `200`).
  - `tools/release/check_cache_capacity.py` (measured on `61f1cbb20f1e`): `host-cache-capacity=8192MiB`, `5/5` hits, token-level
    `98.5%` (`PASS`).
  - `tools/release/soak.py` (`qwen3.8-27b-quasar-v3-mtp4-vision`, `3.0 min`, measured on
    `68ccd9201a13`): `309` requests (`102.8 req/min`), p50 `0.48s`, p95 `1.48s`, max `1.95s`,
    `17,114` completion tokens, `0` failed requests, and `99.6%` multi-turn checkpoint prefix reuse
    (`6,698/6,724` on `req#309`).
  - `tools/scripts/verify_merge.cmd` (`NINFER_TEST_ARTIFACT` = shipped `qwen3_8_27b_nvfp4qat.v3.ninfer`):
    - `test_v3.cmd` + `check_test_baseline.py`: `227` executed & passed, `10` optional skips,
      `3` expected baselined failures (`237/240` non-failing reported by gate; `17` `required_tests`).
    - `check_test_mutation.py`: `MUTATION_EXIT=0` (`topk_logprobs` control + 2 mutations).
    - `test_v3_asan.cmd`: `8` host ASan tests passed (`FAILED=0`).
    - `test_v3_compute_sanitizer.cmd`: `5`-test `compute-sanitizer --tool memcheck --error-exitcode 1`
      subset clean (`68`, `85`, `366`, `35`, `247` cases; all `5` logs `0 errors`).
    - `check_lane_figures.py --serve build\apps\ninfer-serve.exe`: `PASS` (`8` lanes match engine
      `53773912b53b`).
