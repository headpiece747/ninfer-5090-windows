# AGENTS.md

Windows port of [Neroued/ninfer](https://github.com/Neroued/ninfer).

- Python: `C:\vllm-env\Scripts\python.exe`
- Build: `cmake --build <build-dir> -j` (MSVC 14.51, CUDA 13.3; stop `ninfer*.exe` first)
- Gates: `.githooks/pre-commit`, `tools/scripts/verify_merge.cmd` (`NINFER_TEST_ARTIFACT` set)
- Profiles: `tools/release/profiles.py` (8 Qwen3.8-27B lanes; explicit artifact paths only)
- Commits: Conventional Commits (`type(scope): summary`, lowercase)
