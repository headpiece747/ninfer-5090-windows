# Context

Domain vocabulary (numbers live in `tools/release/profiles.py`):
- **QUASAR** (`qwen3_8_27b_nvfp4qat.v3.ninfer`): local QAT image; **NVFP4-full** (`qwen3_8_27b_nvfp4full.v3.ninfer`): fuller unsloth requantisation.
- **profile**: shippable `(artifact, spec route, vision, ceiling)` row in `tools/release/profiles.py`.
- **spec route**: `MTP` vs `DFlash2`.
- **prefix cache**: bounded by `--host-cache-capacity <size>MiB`.
- **coding priority**: coding scenarios (`code`, `long-code`, `ninfer_code`) decide profile choices; non-code domains are still measured and disclosed.
