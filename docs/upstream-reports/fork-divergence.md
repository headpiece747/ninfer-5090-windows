# Fork divergence from upstream

What this tree changes relative to `Neroued/ninfer`, and how upstream merges are triaged and
verified without multi-commit follow-up churn.

## Position

`dev` tracks `upstream/dev` as a superset:

```powershell
git merge-base --is-ancestor upstream/dev dev
python tools\release\check_port_delta.py
```

**Last integrated upstream commit:** `22c225b60` (`2026-12-02`, 56 commits from `40dec5ff3` into the
port). Do not hand-maintain file-count tables here;
`tools/release/port_delta_baseline.json` and `check_port_delta.py` are the live record of
upstream-owned divergence (`--schema-only` validates its structure in CI and pre-commit).
The governing scope policy is defined in [AGENTS.md](../../AGENTS.md#port-scope): keep upstream's
model architectures and server aligned with `upstream/dev` aside from native Windows/MSVC/WDDM
portability and recorded `product` entries, while shipping and measuring only this port's curated
Qwen3.8-27B surface (`tools/release/profiles.py`).

**Documentation language.** Upstream keeps several maintainer and support docs in Chinese. This port
keeps its English `docs/maintainer/build-system.md` and support READMEs (`bench/`, `tests/`,
`tools/`, `eval/`) carrying Windows recipes, while `docs/maintainer/op-development.md` tracks
upstream's Chinese text with the port's §6.4 appended so cross-doc heading links stay intact.
`docs/maintainer/README.md` indexes the upstream Chinese documents.

## Reconciliation categories

Only upstream-owned files can conflict or silently revert. Port-added files do not exist upstream.
`tools/release/port_delta_baseline.json` classifies every upstream-owned divergent file under
`review`:

* **`windows`** — MSVC, Win32, Winsock, or WDDM portability (examples: Win32 `CreateFileW` in
  `src/core/io/file.cpp`, Winsock ordering and `SO_EXCLUSIVEADDRUSE` in
  `src/serve/http_transport.cpp`, `gmtime_s` under `_WIN32`, `ninfer::Uint128` replacing GCC/Clang
  `__int128`, `WIN32_LEAN_AND_MEAN`, and FFmpeg/libcurl CMake decoupling). Keep both Windows
  protections and upstream's new logic on contact.
* **`deleted`** — Intentionally removed upstream-owned files (for example Linux-only Codex hooks)
  where `git merge` silently resolves modify/delete as deleted by us.
* **`product`** — Shared mathematics, bindings, KV layout, sampling, or scheduling patches carried by
  this port. **Inspect our diff on any upstream contact.** High-risk areas in the live tree include:
  - `include/ninfer/types.h` (Windows `<array>` include compatibility and shared ABI types; `checkpoint_interval` defaults to `8192` and `prefill_chunk` to `0`)
  - `src/models/common/dflash/weights.cpp` and `src/models/qwen3_5/execution/{draft.cpp,parameters.cpp,parameters.h}` (format-agnostic `Weight` codebook binding and draft geometry)
  - `src/ops/sampling/candidate_path/{entry.cpp,execute.cpp,launch.cu,launch.h,plan.h}` (NVFP4 codebook `Weight` support and mixed-format guard)
  - `src/ops/kv_cache/context_materialize/*` (NVFP4 route, inverse-divisor view fields, format dispatch)
  - `src/ops/softmax_attention/dense/causal_cache/{fp8/plan.cpp,k8v4/launch.cu,k8v4/plan.cpp}` (wave-balance occupancy guard and DFlash2 query tiles 9..10)
  - `src/models/qwen3_5/session/{pause.cpp,request.cpp,scoring.cpp}` (Replay/Prefill lifecycle and cursor separation)
  - `src/models/common/qwen/frontend/*` (prompt preparation, frontier ledger, tool-call parser recovery)
  - `third_party/llama-jinja/jinja/runtime.cpp` (reference-based `get_builtins()` and `uint64_t` range arithmetic)
* **`refactor`** — Structural realignment that must still be checked for dropped behavior on contact.

## Four-stage merge workflow

Run stages in order so C++/CUDA changes stabilize before binary verification and baseline/document
folding run **once** at the end of the wave:

### Stage 1 — Preflight and anchor

1. Ensure the working tree is clean and no `ninfer*` server holds binaries.
2. Fetch and verify ancestry (`exit 0` means nothing new to merge):
   ```powershell
   git fetch upstream
   git merge-base --is-ancestor upstream/dev dev
   ```
3. Run upstream contact and hazard triage before merging:
   ```powershell
   python tools\release\check_upstream_merge.py
   ```
   Review every `product`/`windows`/`deleted` contact, Windows/MSVC/subprocess hazard, CTest
   registration diff, and structural trigger (`CMakeLists.txt`, `types.h`, `sources.cmake`).
4. Tag the exact pre-merge state so silent drops remain auditable even after merge conflicts settle:
   ```powershell
   git tag pre-merge-<short-sha> HEAD
   ```

### Stage 2 — Merge, resolve, and silent-drop audit

1. Start the merge without auto-committing so gates inspect the unified diff first:
   ```powershell
   git merge --no-commit --no-ff upstream/dev
   ```
2. Resolve conflicts. When upstream modifies CMake test targets (`add_test` / `ninfer_add_*`), sync
   `tools/release/test_baseline.json` and check whether `tools/scripts/test_v3_asan.cmd` or
   `tools/scripts/test_v3_compute_sanitizer.cmd` need matching host/device test filter updates.
3. While `MERGE_HEAD` is open, run both audits before committing:
   ```powershell
   python tools\release\check_upstream_merge.py --strict
   python tools\release\check_port_delta.py --check --lost-since pre-merge-<short-sha>
   ```
   When `MERGE_HEAD` is open, `check_upstream_merge.py --strict` checks **unresolved working-tree
   hazards** (against `HEAD`) plus `DROPPED` baseline entries rather than failing on already-fixed
   incoming `MERGE_HEAD` lines. `check_port_delta.py` classifies zero-delta upstream paths as
   `CONVERGED` (upstream landed the fix identically) or `DROPPED` (merge overwrote our delta with
   upstream's tree). Restore every unintended `DROPPED` patch.
4. Because `.githooks/pre-commit` enforces `check_port_delta.py --check` on every commit, record
   any new upstream-owned divergence or verified `CONVERGED` cleanup in Stage 2 (and after any
   intermediate fix commit that touches an upstream-owned file):
   ```powershell
   python tools\release\check_port_delta.py --write-baseline --lost-since pre-merge-<short-sha>
   ```
   Fill empty `review` (strictly `{windows, product, refactor, deleted}`) and `reason` fields in
   `tools/release/port_delta_baseline.json`. `write_baseline()` refuses dropped `windows`/`product`
   paths unless explicitly confirmed with `--accept-drop <path>` or `--accept-all-drops`.
5. Note: `.githooks/pre-commit` checks tracked source-provenance consistency via
   `check_lane_figures.py --source-only`; binary-digest freshness (`lane_fingerprint.py`) is deferred
   until Stage 4 so intermediate merge/fix commits do not stamp stale hashes.

### Stage 3 — Unified runtime and consistency verification

Once C++/CUDA merges and fixes stabilize, run the full local merge gate once (requires
`NINFER_TEST_ARTIFACT` set to an explicit `.ninfer` path and any running `ninfer-serve.exe`
stopped):

```cmd
tools\scripts\verify_merge.cmd
```

This configures/builds `build/` (`ninfer-serve.exe`), runs `tools\scripts\test_v3.cmd` once (saving
its log so `check_test_baseline.py --from-log` checks the entire baseline suite without running CTest twice),
runs the host ASan subset (`tools\scripts\test_v3_asan.cmd`) and device compute-sanitizer subset
(`tools\scripts\test_v3_compute_sanitizer.cmd`), and runs `check_lane_figures.py --serve
build\apps\ninfer-serve.exe` (failing on exit code >= 2, and printing Stage 4 `[NEXT]` steps if
exit code 1 shows `ninfer-serve.exe`'s hash changed).

### Stage 4 — End-of-wave fingerprint, docs fold, and baseline update

After the last C++/CUDA or profile edit of the merge wave (never mid-wave):

1. Fingerprint the built server and fold derived lane/doc tables and launchers once:
   ```powershell
   python tools\bench\lane_fingerprint.py
   python tools\release\fold_lane_figures.py --apply
   python tools\release\fold_doc_figures.py --apply
   python tools\release\make_launchers_v3.py
   python tools\release\check_lane_figures.py --serve build\apps\ninfer-serve.exe
   python tools\release\check_profile_consistency.py
   python tools\release\project_map.py   # whenever .codegraph/codegraph.db changes
   ```
2. If Stage 4 or late fixes touched any upstream-owned path, refresh the baseline while keeping
   `pre-merge-<short-sha>` active until this step finishes:
   ```powershell
   python tools\release\check_port_delta.py --write-baseline --lost-since pre-merge-<short-sha>
   ```
3. Run `tools\scripts\verify_as_ci.cmd`, delete `pre-merge-<short-sha>`, and commit on `dev`.

## Common Windows merge traps

* **`__int128` / `unsigned __int128`**: MSVC x64 rejects both; replace with `ninfer::Uint128` (`src/core/uint128.h`).
* **POSIX time / socket / stdio calls**: `gmtime_r` -> `gmtime_s`, `SO_REUSEADDR` -> `_WIN32` `SO_EXCLUSIVEADDRUSE`, `<winsock2.h>` before `<windows.h>`.
* **Python subprocess encoding**: Any new `subprocess.run(..., text=True)` or `Popen` in `tools/` or `tests/` must specify `encoding="utf-8"` (`check_subprocess_encoding.py`).
* **File locks during builds**: Stop any running `ninfer*` server before building (`LNK1104`).
* **Merge-state integrity**: Never run `git stash` while `MERGE_HEAD` is open (it drops merge state and hides silent-revert context).
