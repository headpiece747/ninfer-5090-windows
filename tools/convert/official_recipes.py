"""Official representation recipes built from the same public conversion functions."""

from __future__ import annotations

import json
from pathlib import Path

from .methods import (
    AuxiliaryValue,
    cast_direct,
    fp8_row_maxabs,
    fp8_block_maxabs,
    grouped_mse,
    import_encoded,
    stored_scale_mse,
)
from .proposal import add_proposal
from .quantization.nvfp4 import nvfp4_maxabs
from .recipe import AuxiliaryReference
from .sources.fp8_block import fp8_block_source
from .sources.modelopt_nvfp4 import ModelOptNvfp4
from .sources.safetensors import tensor_source

Q4 = "q4_g64_fp16"
Q5 = "q5_g64_fp16"
Q6 = "q6_g64_fp16"
Q8 = "q8_g32_fp16"
FP8 = "fp8_e4m3fn_row_bf16"


def _assign(recipe, name, format, *, source=None):
    method = grouped_mse if format in (Q4, Q5, Q6, Q8) else cast_direct
    recipe.assign(name, format=format, method=method, source=source)


def _optional(model, recipe):
    for name, parameter in model.parameters.items():
        if not parameter.projection:
            continue
        if name.startswith("vision/"):
            if name == "vision/patch_embedding":
                format = Q6
            elif name.startswith("vision/merger/"):
                format = Q8
            elif name.endswith(
                ("/attention/query", "/attention/key", "/attention/value", "/mlp/fc1")
            ):
                format = Q4
            else:
                format = Q5
            _assign(recipe, name, format)
        elif name.startswith(("mtp/", "dflash/", "dflash2/")):
            if name.endswith(
                (
                    "/moe/router",
                    "/moe/shared_score",
                    "/attention_conv/kernel_projection",
                    "/mlp_conv/kernel_projection",
                    "/candidate_selector/hidden_projection",
                )
            ):
                continue
            _assign(recipe, name, Q8)
    for backend in ("dflash", "dflash2"):
        if backend not in model.components:
            continue
        layers = model.components[backend]["config"]["num_hidden_layers"]
        for layer in range(layers):
            prefix = f"{backend}/layers/{layer}/attention/"
            for role in ("key", "value"):
                recipe.share(prefix + "context_" + role, prefix + role)


def _dense_groupwise(model, recipe, vocabulary):
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    _assign(recipe, "text/token_embedding", vocabulary)
    _assign(recipe, "text/output_head", vocabulary)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.separate(name)
            continue
        if name.endswith(
            (
                "/attention/query",
                "/attention/key",
                "/gdn/query",
                "/gdn/key",
                "/mlp/gate",
                "/mlp/up",
            )
        ):
            format = Q4
        else:
            format = Q5
        _assign(recipe, name, format)


def qwen3_6_27b(model, recipe, sources):
    _dense_groupwise(model, recipe, Q6)


def qwen3_8_27b(model, recipe, sources):
    _dense_groupwise(model, recipe, Q8)


def qwen3_6_35b_a3b(model, recipe, sources):
    if "num_experts" not in model.config:
        raise ValueError("this official recipe requires Qwen3.5 MoE mathematics")
    _optional(model, recipe)
    _assign(recipe, "text/token_embedding", Q8)
    _assign(recipe, "text/output_head", Q6)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith(
            (
                "/gdn/a_projection",
                "/gdn/b_projection",
                "/moe/router",
                "/moe/shared_score",
            )
        ):
            continue
        if "/moe/experts/" in name:
            layer = int(name.split("/")[2])
            format = (
                (Q6 if layer in (34, 38, 39) else Q5) if name.endswith("/down") else Q4
            )
        else:
            format = Q8
        _assign(recipe, name, format)


def qwen3_6_27b_nvfp4(model, recipe, sources):
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    quantized = sources["quantized"]
    _assign(recipe, "text/token_embedding", Q8)
    _assign(recipe, "text/output_head", Q8)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        layer = int(name.split("/")[2])
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.separate(name)
            continue
        direct = (
            ("/attention/" in name and not name.endswith("/output") and layer < 24)
            or (name.endswith("/attention/output") and layer in (3, 7))
            or (name.endswith("/gdn/output") and layer == 4)
        )
        if direct:
            continue
        recipe.assign(
            name,
            format="nvfp4",
            method=import_encoded,
            source=model.source(name, quantized, "nvfp4"),
            activation_policy="AllowA4",
        )


def qwen3_8_27b_nvfp4(model, recipe, sources):
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    quantized = sources["quantized"]
    recipe.assign("text/token_embedding", format=FP8, method=fp8_row_maxabs)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/") or name == "text/token_embedding":
            continue
        source = model.source(name, quantized)
        if not parameter.projection or name.endswith(
            ("/gdn/a_projection", "/gdn/b_projection")
        ):
            recipe.assign(name, source=source)
            continue
        layer = int(name.split("/")[2]) if name.startswith("text/layers/") else -1
        format = "nvfp4" if "/mlp/" in name and layer < 56 else FP8
        recipe.assign(
            name,
            format=format,
            method=import_encoded,
            source=model.source(name, quantized, format),
            activation_policy="AllowA4" if format == "nvfp4" else "AllowA8",
        )


def _nvfp4_draft(recipe, model, sources):
    """Encode this port's DFlash2 draft projections as NVFP4 instead of upstream's Q8.

    Measured on this port's own bench, interleaved against the fetched QUASAR artifact in one window:
    Q8 accepts 54.8% and NVFP4 58.0%, while the fetched artifact accepts 45.7% -- its table's 62.5%
    was recorded on 2026-09-17 and does not reproduce today on that same file. The skip list is
    upstream's, which measured better than encoding those sites too (42.2% when the convolution kernel
    projections were included). No activation divisor is needed: these sites use A16Only, so no A4
    activation divisor is required.

    Intentionally limited to ``dflash2`` (C++ ``ops::linear_pair`` for ``dflash`` v1 does not
    support NVFP4) and intentionally unshares ``context_key``/``context_value`` from ``qkv``: in
    the DFlash2 checkpoint, ``max(|q|, |k|, |v|) / |v_proj|`` is 2.00x--2.60x across all 5 layers
    (1.95x for ``k_proj`` on layer 4). Sharing one NVFP4 global scale compresses ``context_value``
    and ``context_key`` dynamic range; letting ``recipe.assign`` pop ``_optional``'s alias gives
    each ``[1024, 5120]`` context tensor its own ``weight_scale_2`` (+28.13 MiB, 0 KV capacity cost;
    balanced 3-way ablation on QUASAR recovered ``long-code`` 27.23% -> 33.33% and greedy real-text
    36.75% -> 38.04%), while keeping ``(query, key, value)`` fused in ``[6144, 5120]`` as C++
    ``linear_split`` requires. The text stack is untouched.
    """
    skip = (
        "/moe/router",
        "/moe/shared_score",
        "/attention_conv/kernel_projection",
        "/mlp_conv/kernel_projection",
        "/candidate_selector/hidden_projection",
    )
    if "dflash2" not in model.components:
        return
    for name, parameter in model.parameters.items():
        if not parameter.projection or not name.startswith("dflash2/"):
            continue
        if name.endswith(skip):
            continue
        recipe.assign(
            name,
            format="nvfp4",
            method=nvfp4_maxabs,
            source=model.source(name, sources["dflash2"]),
            activation_policy="A16Only",
        )


def qwen3_8_27b_nvfp4_qat(model, recipe, sources):
    """QAT-sourced text: nothing is re-encoded, because the source quantized every linear.

    QUASAR's export carries 496 fused NVFP4 sites covering every text linear, and it quantizes
    `gdn/a_projection` and `gdn/b_projection` too, where the other two sources leave them BF16. Those
    two are BF16 from the base checkpoint regardless: they are (96, 5120) and
    `block_scale_k16_m128x4_v1` requires N divisible by 128, so the layout cannot hold them at all --
    which is also why the shipped `nvfp4qat` lists attention, GDN qkv/z/output and MLP but not a or b.
    Measured against the built model, every other text projection resolves to a real NVFP4 site, and
    the only one that does not is `text/output_head`, which this source's quantizer ignores; that head
    and the embedding are Q8. The embedding has no inputs, so it is not a projection and never enters
    the loop below. `gdn/convolution`, `a_log`, `dt_bias` and every norm stay BF16.
    """
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    _nvfp4_draft(recipe, model, sources)
    base = sources["base"]
    bf16 = sources["bf16"]
    _assign(recipe, "text/token_embedding", Q8)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/") or not parameter.projection:
            continue
        if name == "text/output_head":
            _assign(recipe, name, Q8)
            continue
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.assign(name, source=model.source(name, bf16))
            continue
        recipe.assign(
            name,
            format="nvfp4",
            method=import_encoded,
            source=model.source(name, base, "nvfp4"),
            activation_policy="AllowA4",
        )
    add_proposal(recipe, source=model.source("text/output_head", base))


# The Swift checkpoint's attention and GDN projections are ModelOpt FP8, and importing them is what
# leaves 9 GiB of 8-bit weights in the artifact. They are re-encoded to NVFP4 from the finetune's own
# BF16 source instead -- the choice NVFP4-full made for its source's 233 FP8 matrices. See
# docs/maintainer/artifact-conventions.md, section 1.
_ATTENTION_MODULES = {
    "query": "self_attn.q_proj", "gate": "self_attn.q_proj", "key": "self_attn.k_proj",
    "value": "self_attn.v_proj", "output": "self_attn.o_proj",
}
_GDN_MODULES = {
    "query": "linear_attn.in_proj_qkv", "key": "linear_attn.in_proj_qkv",
    "value": "linear_attn.in_proj_qkv", "z": "linear_attn.in_proj_z",
    "output": "linear_attn.out_proj",
}
# Parameter role -> module path in a ModelOpt checkpoint, for the sites a recipe re-encodes. The fused
# parents share one activation, so `attention/{query,gate}` and the three GDN input projections each map
# to a single module and take one divisor between them.
_SITE_MODULES = {
    ("attention", "query"): "self_attn.q_proj",
    ("attention", "gate"): "self_attn.q_proj",
    ("attention", "key"): "self_attn.k_proj",
    ("attention", "value"): "self_attn.v_proj",
    ("attention", "output"): "self_attn.o_proj",
    ("gdn", "query"): "linear_attn.in_proj_qkv",
    ("gdn", "key"): "linear_attn.in_proj_qkv",
    ("gdn", "value"): "linear_attn.in_proj_qkv",
    ("gdn", "z"): "linear_attn.in_proj_z",
    ("gdn", "output"): "linear_attn.out_proj",
}


def _activation_divisor(store, prefix: str, module: str) -> float:
    """The NVFP4 activation divisor, recovered from a checkpoint's own multiplier.

    ModelOpt records the multiplier differently by site format, and the difference is a factor of six:
    a site it already stores as NVFP4 records `input_scale = amax / (6 * 448)`, so the divisor is
    `1 / input_scale`; an FP8 site records `amax / 448`, so it is `6 / input_scale`. Which one applies
    is a property of the *source* site, so it is probed rather than assumed -- applying the FP8 form to
    NVFP4 sites scales the divisor six times too large and clips the A4 activations.
    """
    name = f"{prefix}{module}.input_scale"
    if not store.has(name):
        raise ValueError(f"{name}: no activation scale to derive the divisor from")
    scale = float(store.read_flat(name).reshape(1))
    already_nvfp4 = store.has(f"{prefix}{module}.weight_scale_2")
    return (1.0 if already_nvfp4 else 6.0) / scale


def qwen3_8_27b_nvfp4_swift(model, recipe, sources):
    """Swift re-encoded to match the shipped artifacts: no FP8 code word reaches the artifact.

    Attention and GDN are encoded to NVFP4 from the finetune's BF16 source, and both W8 endpoints
    are Q8 from that source, which is what the two shipped artifacts bind. The MLP stays imported
    from ModelOpt's NVFP4 codes, which is lossless. Its draft stays Q8: the NVFP4 rule the other three
    lines use was tried here and *lost* 3.2 acceptance points on the DFlash2 lane (57.7% against 60.9%),
    which is the rule's point -- a draft encoding is measured per target, and this target's hidden states
    are not the stock ones. Device weights therefore sit inside the envelope that reaches the full
    native context.
    """
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    base = sources["base"]
    bf16 = sources["swift_bf16"]
    prefix = "model.language_model." if "text_config" in base.config else "model."
    # Both published artifacts bind q8_g32_fp16 to both W8 endpoints, and the base source owns them;
    # taking them from the BF16 source also avoids re-encoding the head from its NVFP4 codes.
    _assign(recipe, "text/token_embedding", Q8,
            source=model.source("text/token_embedding", bf16))
    for name, parameter in model.parameters.items():
        if not name.startswith("text/") or not parameter.projection:
            continue
        if name == "text/token_embedding" or name.endswith(
            ("/gdn/a_projection", "/gdn/b_projection")
        ):
            continue
        if name == "text/output_head":
            _assign(recipe, name, Q8, source=model.source(name, bf16))
            continue
        if "/mlp/" in name:
            recipe.assign(
                name,
                format="nvfp4",
                method=import_encoded,
                source=model.source(name, base, "nvfp4"),
                activation_policy="AllowA4",
            )
            continue
        role = name.rsplit("/", 1)[1]
        modules = _ATTENTION_MODULES if "/attention/" in name else _GDN_MODULES
        module = modules.get(role)
        if module is None:
            raise ValueError(f"{name}: no NVFP4 site is registered for this projection")
        divisor = _activation_divisor(base, f"{prefix}layers.{name.split('/')[2]}.", module)
        recipe.assign(
            name,
            format="nvfp4",
            method=nvfp4_maxabs,
            source=model.source(name, bf16),
            activation_policy="AllowA4",
        )
        for input_name in parameter.inputs:
            recipe.use(
                name, input_name, auxiliaries={"activation_input_divisor": divisor}
            )
    add_proposal(recipe, source=model.source("text/output_head", bf16))


# nvfp4full keeps these nine parents BF16 rather than encoding them, and the same pattern *lost* on
# Swift's ModelOpt source (docs/maintainer/artifact-conventions.md, section 1). Measured on this source
# it wins: with them encoded, line A scores 4.85576/4.99604 against nvfp4full's 4.82452/4.98768, and
# hashing every binding against that artifact shows the whole difference sits on these 27 projections.
# Which is the rule's point -- a pattern is measured per checkpoint, not transplanted.
_BF16_EXCEPTION_ATTENTION_LAYERS = (3, 7, 11, 15, 19, 23)
_BF16_EXCEPTION_ATTENTION_OUTPUT_LAYERS = (3, 7)
_BF16_EXCEPTION_GDN_OUTPUT_LAYERS = (4,)


def _is_bf16_exception(layer: int, block: str, role: str) -> bool:
    if block == "attention":
        if role in ("query", "gate", "key", "value"):
            return layer in _BF16_EXCEPTION_ATTENTION_LAYERS
        if role == "output":
            return layer in _BF16_EXCEPTION_ATTENTION_OUTPUT_LAYERS
    elif block == "gdn" and role == "output":
        return layer in _BF16_EXCEPTION_GDN_OUTPUT_LAYERS
    return False


# Artifact site name for each re-encoded parameter role, matching the naming the fork's calibration
# recorded, so this port's divisors are comparable with the published profile's site by site.
_CALIBRATION_SITES = {
    "attention": {
        "query": "attention/input_projection", "gate": "attention/input_projection",
        "key": "attention/input_projection", "value": "attention/input_projection",
        "output": "attention/output_projection",
    },
    "gdn": {
        "query": "gdn/input_projection", "key": "gdn/input_projection",
        "value": "gdn/input_projection", "z": "gdn/input_projection",
        "output": "gdn/output_projection",
    },
    "mlp": {
        "gate": "mlp/gate_up_projection", "up": "mlp/gate_up_projection",
        "down": "mlp/down_projection",
    },
}
_CALIBRATION_PATH = Path(__file__).with_name("qwen3_8_27b_nvfp4_calibration.json")


def load_calibration(path=None) -> dict:
    """Measured activation divisors, keyed by site name.

    Regenerate with `python3 -m tools.convert.calibration --model <BF16 checkpoint> --out <path>`; the
    method and corpus are the fork's, and the module's docstring records what validates them.
    """
    payload = json.loads(Path(_CALIBRATION_PATH if path is None else path).read_text(encoding="utf-8"))
    return {name: site["input_scale_divisor"] for name, site in payload["sites"].items()}


def _calibrated_divisor(calibration: dict, name: str) -> float:
    """The measured divisor for a logical parameter, from its artifact site name."""
    parts = name.split("/")
    if len(parts) < 4:
        raise ValueError(f"{name}: not a layer parameter")
    block, role = parts[3], parts[-1]
    sites = _CALIBRATION_SITES.get(block)
    if sites is None or role not in sites:
        raise ValueError(f"{name}: no calibration site is registered for this projection")
    site = f"text/layers/{parts[2]}/{sites[role]}"
    try:
        return float(calibration[site])
    except KeyError as error:
        raise ValueError(f"{site}: the calibration carries no divisor for this site") from error


def qwen3_8_27b_nvfp4_unsloth(model, recipe, sources):
    """The unsloth-sourced line: its NVFP4 MLP codes imported, everything FP8 re-encoded.

    Measured from the checkpoint: unsloth quantizes the MLP of layers 0-55 as NVFP4 (168 matrices)
    and leaves attention, linear-attention including `in_proj_a`/`in_proj_b` and MLP 56-63 as
    row-scaled FP8 (233 matrices, with no activation scale to derive a divisor from).

    The fork's own profile for this source quantized the FP8 side to NVFP4 and kept nine BF16
    exception parents from the Qwen3.6-27B pattern. That pattern is carried here and measured on
    these weights: dropping it is worth +11.6 acceptance points to the DFlash2 route and costs the
    MTP head 21.4 (d7/d5), which is why the line ships
    as two images and `qwen3_8_27b_nvfp4_unsloth_noex` is the DFlash2 one. On Swift the same pattern
    measured *worse* than encoding everything -- 4.7701/4.93254 against 4.68429/4.92432 -- which is
    why the Swift recipes do not use it.
    `gdn/a_projection` and `gdn/b_projection` stay BF16: at (96, 5120) the NVFP4 layout cannot hold
    them, which is why the shipped profiles leave them direct.

    Divisors come from `tools/convert/qwen3_8_27b_nvfp4_calibration.json` -- measured on this exact
    BF16 checkpoint with the fork's method and corpus by `tools.convert.calibration`. A divisor is
    `2688 / max|activation|`, and a maximum does not transfer between weight realizations: borrowing
    another quantization's stored scales measured 2.2% / 0.45% worse on the fixed corpus, and the
    sites whose input is a derived intermediate (MLP down) are the ones that move most.
    """
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    _nvfp4_draft(recipe, model, sources)
    quantized = sources["quantized"]
    calibration = load_calibration()
    _assign(recipe, "text/token_embedding", Q8)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/") or not parameter.projection:
            continue
        if name == "text/token_embedding":
            continue
        if name == "text/output_head":
            _assign(recipe, name, Q8)
            continue
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.assign(name, source=model.source(name, quantized))
            continue
        layer = int(name.split("/")[2]) if name.startswith("text/layers/") else -1
        if _is_bf16_exception(layer, name.split("/")[3], name.rsplit("/", 1)[1]):
            # BF16 from the base checkpoint: this source keeps these FP8, so the direct values come
            # from `--model`, and the site takes no activation divisor because it runs at A16.
            _assign(recipe, name, "bf16")
            continue
        if "/mlp/" in name and layer < 56:
            recipe.assign(
                name,
                format="nvfp4",
                method=import_encoded,
                source=model.source(name, quantized, "nvfp4"),
                activation_policy="AllowA4",
            )
            continue
        divisor = _calibrated_divisor(calibration, name)
        recipe.assign(
            name,
            format="nvfp4",
            method=nvfp4_maxabs,
            activation_policy="AllowA4",
        )
        for input_name in parameter.inputs:
            recipe.use(name, input_name, auxiliaries={"activation_input_divisor": divisor})
    # The proposal indexes the head's rows, so it must be derived from the same head the artifact
    # binds -- which is the default source, `--model`, not the quantized one.
    add_proposal(recipe, source=model.source("text/output_head", sources["base"]))


def qwen3_8_27b_nvfp4_unsloth_noex(model, recipe, sources):
    """NVFP4-full variant: all text projections encoded to NVFP4, no BF16 exceptions.

    Identical to qwen3_8_27b_nvfp4_unsloth except the 27 BF16 exception projections are
    encoded to NVFP4 instead. This measures whether the transplanted Qwen3.6-27B exception
    pattern is optimal for this checkpoint, or whether full NVFP4 (as the NVIDIA artifact
    uses) is better. The NVIDIA artifact achieves 61.5% acceptance against nvfp4full's
    53.8% on DFlash2; this experiment isolates whether the BF16 exceptions are the cause.
    """
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    _nvfp4_draft(recipe, model, sources)
    quantized = sources["quantized"]
    calibration = load_calibration()
    _assign(recipe, "text/token_embedding", Q8)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/") or not parameter.projection:
            continue
        if name == "text/token_embedding":
            continue
        if name == "text/output_head":
            _assign(recipe, name, Q8)
            continue
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.assign(name, source=model.source(name, quantized))
            continue
        layer = int(name.split("/")[2]) if name.startswith("text/layers/") else -1
        if "/mlp/" in name and layer < 56:
            recipe.assign(
                name,
                format="nvfp4",
                method=import_encoded,
                source=model.source(name, quantized, "nvfp4"),
                activation_policy="AllowA4",
            )
            continue
        divisor = _calibrated_divisor(calibration, name)
        recipe.assign(
            name,
            format="nvfp4",
            method=nvfp4_maxabs,
            activation_policy="AllowA4",
        )
        for input_name in parameter.inputs:
            recipe.use(name, input_name, auxiliaries={"activation_input_divisor": divisor})
    add_proposal(recipe, source=model.source("text/output_head", sources["base"]))


def qwen3_8_27b_nvfp4_unsloth_nvdiv(model, recipe, sources):
    """NVFP4-full variant: unsloth MLP with NVIDIA's Local-Hessian divisors.

    Identical to qwen3_8_27b_nvfp4_unsloth except the activation divisors come from
    NVIDIA's ModelOpt checkpoint instead of the fork's calibration corpus. This
    isolates the divisor source as the variable: the NVIDIA artifact achieves 61.5%
    acceptance against nvfp4full's 53.8% on DFlash2, and the BF16 exceptions
    experiment showed the exceptions are not the cause. The remaining gap is either
    the divisor source or the MLP provenance; this recipe tests the former.

    The NVIDIA divisors are derived from that checkpoint's own per-site input_scale,
    which records amax / (6 * 448) for NVFP4 sites and amax / 448 for FP8 sites. The
    sites re-encoded here are the ones whose input is the hidden state, which is the
    class that transferred exactly when checked against the published profile's
    divisors (53.4925 at layer 0's GDN input, identical in three artifacts).
    """
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    _nvfp4_draft(recipe, model, sources)
    quantized = sources["quantized"]
    nvidia = sources["nvidia"]
    calibration = load_calibration()
    prefix = "model.language_model." if "text_config" in nvidia.config else "model."
    _assign(recipe, "text/token_embedding", Q8)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/") or not parameter.projection:
            continue
        if name == "text/token_embedding":
            continue
        if name == "text/output_head":
            _assign(recipe, name, Q8)
            continue
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.assign(name, source=model.source(name, quantized))
            continue
        layer = int(name.split("/")[2]) if name.startswith("text/layers/") else -1
        if "/mlp/" in name and layer < 56:
            recipe.assign(
                name,
                format="nvfp4",
                method=import_encoded,
                source=model.source(name, quantized, "nvfp4"),
                activation_policy="AllowA4",
            )
            continue
        if "/mlp/" in name:
            # Layers 56-63: re-encode from BF16. NVIDIA's checkpoint stores no input_scale
            # for its NVFP4 MLP sites, so fall back to the fork's calibration divisor.
            if name.endswith(("/mlp/gate", "/mlp/up")):
                module = "mlp.gate_up_projection"
            elif name.endswith("/mlp/down"):
                module = "mlp.down_projection"
            else:
                raise ValueError(f"{name}: no NVFP4 site is registered for this projection")
            try:
                divisor = _activation_divisor(nvidia, f"{prefix}layers.{name.split('/')[2]}.", module)
            except ValueError:
                divisor = _calibrated_divisor(calibration, name)
            recipe.assign(
                name,
                format="nvfp4",
                method=nvfp4_maxabs,
                activation_policy="AllowA4",
            )
            for input_name in parameter.inputs:
                recipe.use(name, input_name, auxiliaries={"activation_input_divisor": divisor})
            continue
        block, role = name.split("/")[3], name.rsplit("/", 1)[1]
        module = _SITE_MODULES.get((block, role))
        if module is None:
            raise ValueError(f"{name}: no NVFP4 site is registered for this projection")
        divisor = _activation_divisor(nvidia, f"{prefix}layers.{name.split('/')[2]}.", module)
        recipe.assign(
            name,
            format="nvfp4",
            method=nvfp4_maxabs,
            activation_policy="AllowA4",
        )
        for input_name in parameter.inputs:
            recipe.use(name, input_name, auxiliaries={"activation_input_divisor": divisor})
    add_proposal(recipe, source=model.source("text/output_head", sources["base"]))


def qwen3_8_27b_nvfp4_swift15_exc(model, recipe, sources):
    """Swift 1.5 with nvfp4full's 27 BF16 exception projections kept unencoded.

    Identical to `qwen3_8_27b_nvfp4_swift` except the attention and GDN projections those three
    layer sets name stay BF16, so the artifact is the base recipe plus exactly that difference and
    nothing else. The pattern is transplanted deliberately as a *hypothesis*, not as a rule: on
    Swift 1.0 the same 27 projections measured 4.932534 against the base recipe's 4.936397 on the
    full corpus, 0.078 % better, while the same pattern is what the unsloth source's own recipe
    encodes rather than preserves. Which is the rule this file already states -- a pattern is
    measured per checkpoint, not carried -- so it is measured here again on the new finetune
    before it can be adopted.
    """
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    base = sources["base"]
    bf16 = sources["swift_bf16"]
    prefix = "model.language_model." if "text_config" in base.config else "model."
    _assign(recipe, "text/token_embedding", Q8,
            source=model.source("text/token_embedding", bf16))
    for name, parameter in model.parameters.items():
        if not name.startswith("text/") or not parameter.projection:
            continue
        if name == "text/token_embedding" or name.endswith(
            ("/gdn/a_projection", "/gdn/b_projection")
        ):
            continue
        if name == "text/output_head":
            _assign(recipe, name, Q8, source=model.source(name, bf16))
            continue
        parts = name.split("/")
        if len(parts) >= 4 and _is_bf16_exception(int(parts[2]), parts[3], parts[-1]):
            recipe.assign(name, format="bf16", method=cast_direct,
                          source=model.source(name, bf16))
            continue
        if "/mlp/" in name:
            recipe.assign(
                name,
                format="nvfp4",
                method=import_encoded,
                source=model.source(name, base, "nvfp4"),
                activation_policy="AllowA4",
            )
            continue
        role = name.rsplit("/", 1)[1]
        modules = _ATTENTION_MODULES if "/attention/" in name else _GDN_MODULES
        module = modules.get(role)
        if module is None:
            raise ValueError(f"{name}: no NVFP4 site is registered for this projection")
        divisor = _activation_divisor(base, f"{prefix}layers.{parts[2]}.", module)
        recipe.assign(
            name,
            format="nvfp4",
            method=nvfp4_maxabs,
            source=model.source(name, bf16),
            activation_policy="AllowA4",
        )
        for input_name in parameter.inputs:
            recipe.use(
                name, input_name, auxiliaries={"activation_input_divisor": divisor}
            )
    add_proposal(recipe, source=model.source("text/output_head", bf16))


def qwen3_8_27b_nvfp4_swift15_nvdraft(model, recipe, sources):
    """Swift 1.5 with the DFlash2 draft encoded to NVFP4 instead of left at Q8.

    Identical to `qwen3_8_27b_nvfp4_swift` except the draft projections take the NVFP4 encoding the
    other three lines use, which is the only lever that moves device weight on this artifact. This
    docstring used to justify that by capacity alone: it claimed the DFlash2 + Vision lane no longer
    serves the native 262,144 on this tree, and that with the draft at Q8 the lane was refused at
    262,144 with 1.18 GiB free at 240,000. That was true when written; the tiled saturation guard
    moved the runtime picture and the claim was not re-measured until 2026-10-04, when it was
    falsified -- the Q8-draft build SERVES at 262,144 with Vision, on 2.05 GiB free. The encoding is
    therefore justified on measured quality rather than on a capacity wall: on the default `code`
    domain, with both arms measured minutes apart, NVFP4 gives 348.3 tok/s and 63.0 % acceptance
    against Q8's 290.3 tok/s and 49.3 %, and leaves 2.83 GiB free against Q8's 2.05 GiB. It wins
    throughput, acceptance and memory together there. That result is domain-scoped and does not
    generalise: on `chinese` the ordering reverses and Q8 is 11.7 % faster with 4.6 points better
    acceptance, which is why the recipe ships the NVFP4 draft as the stronger arm on the documented
    default domain rather than as a universal win.

    It is measured here rather than assumed because on Swift 1.0 the same change LOST 3.2 acceptance
    points on the DFlash2 lane (57.7 % against 60.9 %) -- the draft was trained on the stock model's
    hidden states, and this target's are not the stock ones. So this recipe buys context reach with
    acceptance, and which side wins is a measurement rather than a preference.
    """
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    _nvfp4_draft(recipe, model, sources)
    base = sources["base"]
    bf16 = sources["swift_bf16"]
    prefix = "model.language_model." if "text_config" in base.config else "model."
    _assign(recipe, "text/token_embedding", Q8,
            source=model.source("text/token_embedding", bf16))
    for name, parameter in model.parameters.items():
        if not name.startswith("text/") or not parameter.projection:
            continue
        if name == "text/token_embedding" or name.endswith(
            ("/gdn/a_projection", "/gdn/b_projection")
        ):
            continue
        if name == "text/output_head":
            _assign(recipe, name, Q8, source=model.source(name, bf16))
            continue
        if "/mlp/" in name:
            recipe.assign(
                name,
                format="nvfp4",
                method=import_encoded,
                source=model.source(name, base, "nvfp4"),
                activation_policy="AllowA4",
            )
            continue
        role = name.rsplit("/", 1)[1]
        modules = _ATTENTION_MODULES if "/attention/" in name else _GDN_MODULES
        module = modules.get(role)
        if module is None:
            raise ValueError(f"{name}: no NVFP4 site is registered for this projection")
        divisor = _activation_divisor(base, f"{prefix}layers.{name.split('/')[2]}.", module)
        recipe.assign(
            name,
            format="nvfp4",
            method=nvfp4_maxabs,
            source=model.source(name, bf16),
            activation_policy="AllowA4",
        )
        for input_name in parameter.inputs:
            recipe.use(
                name, input_name, auxiliaries={"activation_input_divisor": divisor}
            )
    add_proposal(recipe, source=model.source("text/output_head", bf16))


def qwen3_8_27b_nvfp4_nvidia(model, recipe, sources):
    """The ModelOpt-sourced line: its NVFP4 MLP imported, its FP8 attention re-encoded.

    Measured from the checkpoint: MLP on all 64 layers and `lm_head` are NVFP4 (193 sites with a
    `weight_scale_2`), while attention and linear-attention are FP8 (208 sites), each carrying an
    `input_scale` from NVIDIA's own Local-Hessian calibration over 2048 samples.

    That calibration is reusable here without a corpus because the divisor probes which form applies:
    an already-NVFP4 site records `amax / (6 * 448)` (`1 / input_scale`), and an FP8 site records
    `amax / 448` (`6 / input_scale`). Re-encoded attention and linear-attention sites bind `0.5 *` of that
    derived divisor (doubling activation headroom against `__NV_SATFINITE` clipping in `nvfp4.cuh`).
    The sites re-encoded here are the ones whose input is the hidden state, which is the class that
    transferred exactly when checked against the published profile's divisors (53.4925 at layer 0's GDN
    input before the `0.5 *` scaling, identical across three source checkpoints).

    `lm_head` is NVFP4 in the source but is re-encoded to Q8 from the BF16 base, as the shipped
    artifacts bind. `gdn/a_projection` and `gdn/b_projection` are BF16: at (96, 5120) the NVFP4 layout
    cannot hold them.
    """
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    _nvfp4_draft(recipe, model, sources)
    base = sources["base"]
    quantized = sources["quantized"]
    prefix = "model.language_model." if "text_config" in quantized.config else "model."
    _assign(recipe, "text/token_embedding", Q8)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/") or not parameter.projection:
            continue
        if name == "text/token_embedding":
            continue
        if name == "text/output_head":
            _assign(recipe, name, Q8)
            continue
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.assign(name, source=model.source(name, base))
            continue
        if "/mlp/" in name:
            recipe.assign(
                name,
                format="nvfp4",
                method=import_encoded,
                source=model.source(name, quantized, "nvfp4"),
                activation_policy="AllowA4",
            )
            continue
        block, role = name.split("/")[3], name.rsplit("/", 1)[1]
        module = _SITE_MODULES.get((block, role))
        if module is None:
            raise ValueError(f"{name}: no NVFP4 site is registered for this projection")
        # Measured 6-point activation-divisor U-curve [0.25..1.25] (2026-12-02, fp8 KV): 0.5x doubles
        # activation headroom against __NV_SATFINITE clipping in nvfp4.cuh and minimizes both quick PPL
        # (-0.273%) and full 1M PPL (4.685545 vs 4.690683 at 1.0x), while improving 20-prompt
        # DOCUMENTED_SAMPLING acceptance/decode on DFlash2 (+0.81pp / +1.5%) and MTP4 (+2.58pp / +4.0%).
        divisor = 0.5 * _activation_divisor(quantized, f"{prefix}layers.{name.split('/')[2]}.", module)
        recipe.assign(
            name,
            format="nvfp4",
            method=nvfp4_maxabs,
            activation_policy="AllowA4",
        )
        for input_name in parameter.inputs:
            recipe.use(name, input_name, auxiliaries={"activation_input_divisor": divisor})
    add_proposal(recipe, source=model.source("text/output_head", base))


def qwen3_8_27b_nvfp4_nvidia_a8policy(model, recipe, sources):
    """The `nvidia` line with its activation permission moved from A4 to A8, weights untouched.

    Every weight is encoded exactly as `qwen3_8_27b_nvfp4_nvidia` encodes it -- the artifact differs by
    1,536 bytes, which is metadata -- so this isolates the *activation* axis from the weight axis that
    `qwen3_8_27b_nvfp4_nvidia_attn8` also moves. Measured 2026-10-08, same protocol as the rest:

    * perplexity 4.661317 against 4.686759 (-0.543%), all four domains better;
    * prefill 6,576 against 12,541 tok/s -- **-47.6%**, which is the largest single cost measured here;
    * size unchanged, and so is the format mix.

    **The acceptance and decode figures this recipe once carried came from `ninfer_bench`, are not
    evidence, and the real-text measurement contradicts them.** The bench cannot answer the question
    from either end of its range: `ninfer_bench -n` generates after a one-token seed, so speculation
    has no context to be predictable from, and the 0.1436 against 0.1106 (+29.9%) this line used to
    quote sits where that instrument's own note says it cannot resolve the question. Measured on real
    text at this lane's own flags, greedy, two rounds and three prompts per arm, each arm's id read
    from `/v1/models` (`tools/bench/realtext_acceptance.py`, 2026-10-09): shipped 1,170/2,526 = 46.3%
    and 270.7 tok/s on both rounds; this recipe 1,082/3,128 = 34.6% and 183.9/184.6 tok/s --
    **-25.3% acceptance and -32% decode**, deeper than the attn8 recipe's -22.9%/-21% on the same
    instrument, which was refused for it. The activation axis alone reproduces the whole refusal, and
    the FP8 weight axis was worth about +1.1 points of absolute acceptance against it.

    Read together with the attn8 recipes this splits their result: the activation permission carries
    67% of the perplexity gain, costs the largest single prefill penalty, and on the axis that decides
    a shipping lane it loses more than it wins. It also
    explains a third-party number in the opposite direction. A Windows 4090 port publishes an int8-prefill
    artifact whose weights are byte-identical to the official one and which doubles its prefill
    (2,762 -> 5,830 tok/s at pp2048) by declaring an int8 activation route; its baseline is the official
    artifact, which runs A16 on the sites this port has no divisor for. A4 is faster than A8 by about the
    same factor, in the same direction, for the same reason -- the activation format selects the tensor
    core route -- which is why this port's shipped line is already at the fast end and none of the
    quality levers here is free.

    The A4 route is what makes the shipped line's prefill what it is; a lane that trades prefill for
    quality at constant size can take this recipe, and the attn8 ones are better trades where bytes are
    available. Neither is shippable on the acceptance axis, and an A8 kernel would not change that: it
    would make the prefill cheaper while the acceptance and decode penalty, which comes from the
    activation precision reaching the logits the drafter proposes from, stayed where it is.
    """
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    _nvfp4_draft(recipe, model, sources)
    base = sources["base"]
    quantized = sources["quantized"]
    prefix = "model.language_model." if "text_config" in quantized.config else "model."
    _assign(recipe, "text/token_embedding", Q8)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/") or not parameter.projection:
            continue
        if name == "text/token_embedding":
            continue
        if name == "text/output_head":
            _assign(recipe, name, Q8)
            continue
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.assign(name, source=model.source(name, base))
            continue
        if "/mlp/" in name:
            recipe.assign(
                name,
                format="nvfp4",
                method=import_encoded,
                source=model.source(name, quantized, "nvfp4"),
                activation_policy="AllowA4",
            )
            continue
        block, role = name.split("/")[3], name.rsplit("/", 1)[1]
        module = _SITE_MODULES.get((block, role))
        if module is None:
            raise ValueError(f"{name}: no NVFP4 site is registered for this projection")
        # Uses the unscaled 1.0x divisor from the 2026-10-08 experiment so only permission changes vs that baseline.
        divisor = _activation_divisor(quantized, f"{prefix}layers.{name.split('/')[2]}.", module)
        recipe.assign(
            name,
            format="nvfp4",
            method=nvfp4_maxabs,
            activation_policy="AllowA8",
        )
        for input_name in parameter.inputs:
            recipe.use(name, input_name, auxiliaries={"activation_input_divisor": divisor})
    add_proposal(recipe, source=model.source("text/output_head", base))


def qwen3_8_27b_nvfp4_unsloth_attn8(model, recipe, sources):
    """The `unsloth` line with the producer's own FP8 attention kept instead of re-encoded.

    Identical to `qwen3_8_27b_nvfp4_unsloth` except one branch: attention, linear-attention and MLP 56-63
    import the checkpoint's FP8 words instead of being re-encoded to NVFP4. The measured BF16 exception
    pattern is kept, so this changes one thing rather than two.

    Unlike the nvidia case this is not restoring a producer choice the port overrode by accident -- the
    fork's profile deliberately quantized that side -- so it tests the topology rather than the
    provenance. Both come out the same way, which is what makes the mechanism the topology.

    Measured 2026-10-08 against the two shipped images of this source:

    * perplexity 4.613442 against `full`'s 4.724219 (-2.35%) and `full_noex`'s 4.727636 (-2.42%), all four
      domains better (-0.024 code to -0.229 English reference), and the lowest this port has recorded;
    * against the nvidia variant, a different checkpoint and finetune, -0.16%;
    * DFlash2 acceptance 0.2083 against `full`'s 0.1524 (+36.7% relative) and decode +1.8%, with the
      baseline's own spread at 0.4% -- from `ninfer_bench`'s fixture corpus, which the domain matrix
      restated at +15-16% while the real-text instrument reverses entirely;
    * prefill 10,064 against 11,617 tok/s (-13.4%, and it reproduces the nvidia pair's -14.2%);
    * 23.58 GB against 19.72 (+3.86), and 28.5% of the implied KV context -- 410,012 to 293,102 tokens at
      33,024 bytes per KV token, which is arithmetic on a text-only lane rather than a served capacity.

    The context cost is why this is not the default choice despite winning on quality: it still covers the
    model's 262,144 ceiling, but with little room.
    """
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    _nvfp4_draft(recipe, model, sources)
    quantized = sources["quantized"]
    _assign(recipe, "text/token_embedding", Q8)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/") or not parameter.projection:
            continue
        if name == "text/token_embedding":
            continue
        if name == "text/output_head":
            _assign(recipe, name, Q8)
            continue
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.assign(name, source=model.source(name, quantized))
            continue
        layer = int(name.split("/")[2]) if name.startswith("text/layers/") else -1
        if _is_bf16_exception(layer, name.split("/")[3], name.rsplit("/", 1)[1]):
            _assign(recipe, name, "bf16")
            continue
        if "/mlp/" in name and layer < 56:
            recipe.assign(
                name,
                format="nvfp4",
                method=import_encoded,
                source=model.source(name, quantized, "nvfp4"),
                activation_policy="AllowA4",
            )
            continue
        recipe.assign(
            name,
            format=FP8,
            method=import_encoded,
            source=model.source(name, quantized, FP8),
            activation_policy="AllowA8",
        )
    add_proposal(recipe, source=model.source("text/output_head", sources["base"]))


def qwen3_8_27b_nvfp4_nvidia_attn8(model, recipe, sources):
    """The `nvidia` line with the producer's own FP8 attention kept instead of re-encoded.

    Identical to `qwen3_8_27b_nvfp4_nvidia` except one branch: the attention projections import the
    checkpoint's FP8 words instead of being re-encoded to NVFP4, so the GDN re-encode and every other
    site are unchanged. This is the topology NVIDIA's own AutoQuantize assignment for this model uses,
    and the one `d0xin`'s published artifact ships; the port's stock recipe already implements the same
    predicate (`"/mlp/" in name and layer < 56`).

    Measured 2026-10-08 against the pre-0.5x `qwen3_8_27b_nvfp4nvidia` baseline, same source, one difference:

    * perplexity 4.648907 against 4.686759 (-0.81%), all 16 streams and all four domains better;
    * DFlash2 acceptance 0.1957 against 0.1106 (+77% relative) and decode +24.4%, from a flat round cost --
      both from `ninfer_bench`'s fixture corpus, which the domain matrix restated at +15-16% and the
      real-text instrument reverses entirely;
    * prefill -1.18%, inside the baseline's own 3.9% spread, so no cost is demonstrated;
    * 19.68 GB against 18.95 (+0.73), and 5.14% of the implied KV context;
    * the task-adjacent endpoint over 60 AIME questions -4.11% answer NLL (bootstrap 95% CI excluding
      zero, Wilcoxon p~0.066).

    The two halves are nearly additive -- GDN alone carries 52% of the full split's perplexity gain and
    attention alone 57% -- but attention buys its share for a third of the size, and adding GDN's FP8
    *lowers* acceptance relative to this build, which is why this variant exists rather than the full
    split.
    """
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    _nvfp4_draft(recipe, model, sources)
    base = sources["base"]
    quantized = sources["quantized"]
    prefix = "model.language_model." if "text_config" in quantized.config else "model."
    _assign(recipe, "text/token_embedding", Q8)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/") or not parameter.projection:
            continue
        if name == "text/token_embedding":
            continue
        if name == "text/output_head":
            _assign(recipe, name, Q8)
            continue
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.assign(name, source=model.source(name, base))
            continue
        if "/mlp/" in name:
            recipe.assign(
                name,
                format="nvfp4",
                method=import_encoded,
                source=model.source(name, quantized, "nvfp4"),
                activation_policy="AllowA4",
            )
            continue
        block, role = name.split("/")[3], name.rsplit("/", 1)[1]
        if block == "attention":
            recipe.assign(
                name,
                format=FP8,
                method=import_encoded,
                source=model.source(name, quantized, FP8),
                activation_policy="AllowA8",
            )
            continue
        module = _SITE_MODULES.get((block, role))
        if module is None:
            raise ValueError(f"{name}: no NVFP4 site is registered for this projection")
        divisor = _activation_divisor(quantized, f"{prefix}layers.{name.split('/')[2]}.", module)
        recipe.assign(
            name,
            format="nvfp4",
            method=nvfp4_maxabs,
            activation_policy="AllowA4",
        )
        for input_name in parameter.inputs:
            recipe.use(name, input_name, auxiliaries={"activation_input_divisor": divisor})
    add_proposal(recipe, source=model.source("text/output_head", base))


def qwen3_8_flash_next(model, recipe, sources):
    """Qwen4Exp: NVIDIA NVFP4/FP8 expert banks, Q8 projections and paged NF4 PLE."""
    recipe.provenance.update(
        mapping="qwen4_exp_v1",
        nvidia_nvfp4="preserve_codes_scales; RN_FP32(1/multiplier) divisors",
        nvidia_mtp="preserve_e4m3fn_codes_bf16_block128x128_scales",
        stored_scale_mse="g16_fp64_exhaustive_e4m3fn_v1",
        q_gate_order="all_query_heads_then_all_gate_heads",
        convolution_order="tap_channel",
    )
    cfg = model.config
    expected = {
        "architectures": ["Qwen4ExpForCausalLM"],
        "hidden_size": 2560,
        "vocab_size": 248320,
        "num_hidden_layers": 48,
        "num_experts": 512,
        "moe_intermediate_size": 640,
        "shared_expert_intermediate_size": 640,
        "hc_count": 4,
        "hc_lowrank": 320,
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "ple_layer_ids": [1],
        "split_ngram_parts": 128,
        "ple_shard_shape": [2500012, 160],
        "ple_embed_dim": 2560,
        "layer_types": [
            "indexed_attention" if l % 4 == 3 else "linear_attention" for l in range(48)
        ],
    }
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"qwen3_8_flash_next requires {key}={value!r}")
    recipe.place("text/*", (0,))
    for component in ("vision", "mtp"):
        if component in model.components:
            recipe.place(component + "/*", (1 if component == "vision" else 2, 0))
    for name in model.parameters:
        if name.startswith("text/layers/") and name.endswith(
            (
                "/gdn/query",
                "/gdn/key",
                "/gdn/value",
                "/gdn/z",
                "/gdn/output",
                "/attention/query",
                "/attention/output_gate",
                "/attention/output",
            )
        ):
            _assign(recipe, name, Q8)

    h, intermediate, experts = 2560, 640, 512
    width = h * intermediate
    nvidia = ModelOptNvfp4(sources["nvidia"])
    controls = []
    covered = set()
    for layer in range(48):
        p = f"text/layers/{layer}/moe/experts/"
        layer_inputs = None
        gate_up_parts = []
        down_parts = []
        for expert in range(experts):
            prefix = f"model.language_model.layers.{layer}.mlp.experts.{expert}."
            refs = {}
            scalars = {}
            for role in ("gate", "up", "down"):
                source = prefix + role + "_proj"
                refs[role] = nvidia.matrix(
                    source, (h, intermediate) if role == "down" else (intermediate, h)
                )
                scalars[role] = nvidia.scales(source)
                covered.update(
                    source + "." + field
                    for field in (
                        "weight",
                        "weight_scale",
                        "weight_scale_2",
                        "input_scale",
                    )
                )
            if scalars["gate"] != scalars["up"]:
                raise ValueError(f"{prefix}: gate/up multiplier words differ")
            input_words = (scalars["gate"][2], scalars["down"][2])
            if layer_inputs is None:
                layer_inputs = input_words
                controls.extend((scalars["gate"][3], scalars["down"][3]))
            elif layer_inputs != input_words:
                raise ValueError(
                    f"{prefix}: activation multipliers differ within the layer"
                )
            first, last = expert * width, (expert + 1) * width
            gate_up_parts.extend(
                (p + role, first, last, refs[role]) for role in ("gate", "up")
            )
            down_parts.append((p + "down", first, last, refs["down"]))
        for part, shape, order in (
            (gate_up_parts, (experts, 2 * intermediate, h), 0),
            (down_parts, (experts, h, intermediate), 1),
        ):
            recipe.parent(
                part,
                shape=shape,
                format="nvfp4",
                method=import_encoded,
                layout="batched_block_scale_k16_m128x4_v1",
                order=(3, layer, order),
            )
    expected_experts = {
        key
        for key in nvidia.store.weight_map
        if key.startswith("model.language_model.layers.") and ".mlp.experts." in key
    }
    if covered != expected_experts:
        raise ValueError("NVIDIA source must contain the complete main expert tensors")
    recipe.auxiliary_tensor(
        "expert_activation_divisors",
        AuxiliaryValue("fp32", (48, 2), b"".join(controls)),
    )
    for layer in range(48):
        for role in ("gate", "up", "down"):
            name = f"text/layers/{layer}/moe/experts/{role}"
            recipe.use(
                name,
                model.parameters[name].inputs[0],
                activation_policy="AllowA4",
                auxiliaries={
                    "activation_input_divisor": AuxiliaryReference(
                        "expert_activation_divisors",
                        2 * layer + int(role == "down"),
                        2 * layer + int(role == "down") + 1,
                    )
                },
            )

    if "mtp" in model.components:
        for role in ("token_embedding", "output_head"):
            recipe.share("mtp/" + role, "text/" + role)
        for name, parameter in model.parameters.items():
            if name.startswith("mtp/") and parameter.source_factory is not None:
                recipe.assign(name, source=model.source(name, nvidia.store))
        p = "mtp/layers/0/moe/experts/"
        gate_up_parts = []
        down_parts = []
        for expert in range(experts):
            refs = {}
            for role in ("gate", "up", "down"):
                refs[role] = fp8_block_source(
                    nvidia.store,
                    f"mtp.layers.0.mlp.experts.{expert}.{role}_proj",
                    (h, intermediate) if role == "down" else (intermediate, h),
                )
            first, last = expert * width, (expert + 1) * width
            gate_up_parts.extend(
                (p + role, first, last, refs[role]) for role in ("gate", "up")
            )
            down_parts.append((p + "down", first, last, refs["down"]))
        for part, shape, order in (
            (gate_up_parts, (experts, 2 * intermediate, h), 0),
            (down_parts, (experts, h, intermediate), 1),
        ):
            recipe.parent(
                part,
                shape=shape,
                format="fp8_e4m3fn_block128x128_bf16",
                method=import_encoded,
                order=(2, 1, order),
            )
        for role in ("gate", "up", "down"):
            name = p + role
            recipe.use(
                name,
                model.parameters[name].inputs[0],
                activation_policy="AllowA8",
            )

    rows, k = cfg["ple_shard_shape"]
    for shard in range(cfg["split_ngram_parts"]):
        name = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard}.weight"
        source = tensor_source(sources["base"], name, (rows, k))
        recipe.parent(
            [
                (
                    "text/layers/1/ple/table",
                    shard * rows * k,
                    (shard + 1) * rows * k,
                    source,
                )
            ],
            shape=(rows, k),
            format="nf4_g16_e4m3fn",
            method=stored_scale_mse,
            order=(4, shard),
        )


def _glm_dflash2(model, recipe):
    if "dflash2" not in model.components:
        return
    for role in ("token_embedding", "output_head"):
        recipe.share("dflash2/" + role, "text/" + role)
    recipe.place("dflash2/*", (2, 2))
    config = model.components["dflash2"]["config"]
    for layer in range(config["num_hidden_layers"]):
        prefix = f"dflash2/layers/{layer}/attention/"
        recipe.group(tuple(prefix + role for role in ("key", "value", "query")))
        for role in ("key", "value"):
            recipe.share(prefix + "context_" + role, prefix + role)


def glm5next(model, recipe, sources):
    """NVIDIA Main NVFP4, Q8 projections/shared FFN and block-FP8 MTP experts."""
    if model.config["architectures"] != ["Glm5NextForCausalLM"]:
        raise ValueError("glm5next requires GLM5Next mathematics")
    cfg = model.config
    h, intermediate, experts = (
        cfg[key] for key in ("hidden_size", "moe_intermediate_size", "n_routed_experts")
    )
    recipe.provenance.update(
        mapping="glm5next",
        nvidia_nvfp4="preserve_codes_scales; RN_FP32(1/multiplier) divisors",
        convolution_order="tap_then_qkv_channels",
        mla_prepare_order="latent_index_key_pool_gate_query_a_index_weight",
        mla_factor_order="head_channel_latent",
    )
    for name, parameter in model.parameters.items():
        if name.startswith("text/") and "/mlp/" in name and parameter.projection:
            recipe.assign(
                name, format="nvfp4", method=import_encoded, activation_policy="AllowA4"
            )
        elif name.startswith(("text/", "mtp/")) and (
            name.endswith(
                (
                    "/kda/query",
                    "/kda/key",
                    "/kda/value",
                    "/kda/output",
                    "/attention/output",
                )
            )
            or "/moe/shared/" in name
        ):
            _assign(recipe, name, Q8)
    recipe.place("text/*", (0,))
    _glm_dflash2(model, recipe)
    for component in ("vision", "mtp"):
        if component in model.components:
            recipe.place(component + "/*", (1 if component == "vision" else 2, 0))
    nvidia = ModelOptNvfp4(sources["base"])
    for layer, kind in enumerate(cfg["mlp_layer_types"]):
        if kind != "dense":
            continue
        prefix = f"model.language_model.layers.{layer}.mlp."
        if nvidia.scales(prefix + "gate_proj") != nvidia.scales(prefix + "up_proj"):
            raise ValueError(f"layer {layer}: dense gate/up multipliers differ")
    controls = []
    layers = [
        layer for layer, kind in enumerate(cfg["mlp_layer_types"]) if kind == "sparse"
    ]
    width = h * intermediate
    for ordinal, layer in enumerate(layers):
        p = f"text/layers/{layer}/moe/experts/"
        gate_up_parts, down_parts = [], []
        layer_inputs = None
        for expert in range(experts):
            refs, scalars = {}, {}
            for role in ("gate", "up", "down"):
                prefix = f"model.language_model.layers.{layer}.mlp.experts.{expert}.{role}_proj"
                refs[role] = nvidia.matrix(
                    prefix, (h, intermediate) if role == "down" else (intermediate, h)
                )
                scalars[role] = nvidia.scales(prefix)
            if scalars["gate"] != scalars["up"]:
                raise ValueError(
                    f"layer {layer} expert {expert}: gate/up multipliers differ"
                )
            input_words = (scalars["gate"][2], scalars["down"][2])
            if layer_inputs is None:
                layer_inputs = input_words
                controls.extend((scalars["gate"][3], scalars["down"][3]))
            elif layer_inputs != input_words:
                raise ValueError(f"layer {layer}: expert activation multipliers differ")
            first, last = expert * width, (expert + 1) * width
            gate_up_parts.extend(
                (p + role, first, last, refs[role]) for role in ("gate", "up")
            )
            down_parts.append((p + "down", first, last, refs["down"]))
        for parts, shape, order in (
            (gate_up_parts, (experts, 2 * intermediate, h), 0),
            (down_parts, (experts, h, intermediate), 1),
        ):
            recipe.parent(
                parts,
                shape=shape,
                format="nvfp4",
                method=import_encoded,
                layout="batched_block_scale_k16_m128x4_v1",
                order=(3, layer, order),
            )
    if layers:
        recipe.auxiliary_tensor(
            "expert_activation_divisors",
            AuxiliaryValue("fp32", (len(layers), 2), b"".join(controls)),
        )
        for ordinal, layer in enumerate(layers):
            for role in ("gate", "up", "down"):
                name = f"text/layers/{layer}/moe/experts/{role}"
                recipe.use(
                    name,
                    model.parameters[name].inputs[0],
                    activation_policy="AllowA4",
                    auxiliaries={
                        "activation_input_divisor": AuxiliaryReference(
                            "expert_activation_divisors",
                            2 * ordinal + int(role == "down"),
                            2 * ordinal + int(role == "down") + 1,
                        )
                    },
                )
    if "mtp" in model.components:
        for role in ("token_embedding", "output_head"):
            recipe.share("mtp/" + role, "text/" + role)
        p = "mtp/layers/0/moe/experts/"
        gate_up_parts, down_parts = [], []
        for expert in range(experts):
            refs = {}
            for role in ("gate", "up", "down"):
                refs[role] = tensor_source(
                    sources["base"],
                    f"model.language_model.layers.{cfg['num_hidden_layers']}.mlp.experts.{expert}.{role}_proj.weight",
                    (h, intermediate) if role == "down" else (intermediate, h),
                )
            first, last = expert * width, (expert + 1) * width
            gate_up_parts.extend(
                (p + role, first, last, refs[role]) for role in ("gate", "up")
            )
            down_parts.append((p + "down", first, last, refs["down"]))
        for parts, shape, order in (
            (gate_up_parts, (experts, 2 * intermediate, h), 0),
            (down_parts, (experts, h, intermediate), 1),
        ):
            recipe.parent(
                parts,
                shape=shape,
                format="fp8_e4m3fn_block128x128_bf16",
                method=fp8_block_maxabs,
                order=(2, 1, order),
            )
        for role in ("gate", "up", "down"):
            name = p + role
            recipe.use(
                name, model.parameters[name].inputs[0], activation_policy="AllowA8"
            )


def glm5next_fp4_local(model, recipe, sources):
    """Preserve native FP4-Local encodings and their calibrated activation contracts."""
    if model.config["architectures"] != ["Glm5NextForCausalLM"]:
        raise ValueError("glm5next_fp4_local requires GLM5Next mathematics")
    cfg = model.config
    recipe.provenance.update(
        mapping="glm5next",
        source_representation="modelopt_native",
        convolution_order="tap_then_qkv_channels",
    )
    for name, parameter in model.parameters.items():
        format = parameter.source.encoding()
        if format is None:
            continue
        if format not in ("nvfp4_mul", "mxfp8", "fp8_e4m3fn_block128x128_fp32"):
            raise ValueError(f"{name}: expected a native FP4-Local source")
        policy = "AllowA8" if format == "mxfp8" else "A16Only"
        if format == "nvfp4_mul" and name.startswith("text/"):
            policy = "AllowA4"
        recipe.assign(
            name, format=format, method=import_encoded, activation_policy=policy
        )
    recipe.place("text/*", (0,))
    _glm_dflash2(model, recipe)
    for component, order in (("vision", 1), ("mtp", 2)):
        if component in model.components:
            recipe.place(component + "/*", (order, 0))

    for layer, kind in enumerate(cfg["layer_types"]):
        if kind != "deepseek_sparse_attention":
            continue
        p = f"text/layers/{layer}/attention/"
        recipe.group(tuple(p + role for role in ("latent", "query_a")))
        recipe.group(
            tuple(p + role for role in ("index_key", "pool_gate", "index_weight"))
        )
        recipe.separate((p + "query_b", p + "index_query"))
    if "mtp" in model.components:
        p = "mtp/layers/0/attention/"
        recipe.group(
            tuple(
                p + role for role in ("latent", "index_key", "query_a", "index_weight")
            )
        )
        recipe.separate(p + "pool_gate")
        for role in ("token_embedding", "output_head"):
            recipe.share("mtp/" + role, "text/" + role)

    h, intermediate, experts = (
        cfg[key] for key in ("hidden_size", "moe_intermediate_size", "n_routed_experts")
    )
    main_layers = [
        layer for layer, kind in enumerate(cfg["mlp_layer_types"]) if kind == "sparse"
    ]
    layers = [
        (f"text/layers/{layer}/moe/experts/", (3, layer), True) for layer in main_layers
    ]
    if "mtp" in model.components:
        layers.append(("mtp/layers/0/moe/experts/", (2, 1), False))
    controls = []
    for p, placement, calibrated in layers:
        matrices = {
            role: model.parameters[p + role].source.matrix_sources
            for role in ("gate", "up", "down")
        }
        if any(len(values) != experts for values in matrices.values()):
            raise ValueError(
                f"{p}: native expert bank must retain individual matrix sources"
            )
        gu, down, inputs = [], [], [[], []]
        for expert in range(experts):
            first, last = expert * intermediate * h, (expert + 1) * intermediate * h
            gate, up = matrices["gate"][expert], matrices["up"][expert]
            if gate.weight_scale() != up.weight_scale():
                raise ValueError(f"{p}{expert}: gate/up weight multipliers differ")
            for role in ("gate", "up"):
                gu.append((p + role, first, last, matrices[role][expert]))
            down.append((p + "down", first, last, matrices["down"][expert]))
            if calibrated:
                value = matrices["down"][expert]
                if any(source.activation_scale is None for source in (gate, up, value)):
                    raise ValueError(
                        f"{p}{expert}: missing native activation multiplier"
                    )
                if gate.activation_scale() != up.activation_scale():
                    raise ValueError(
                        f"{p}{expert}: gate/up activation multipliers differ"
                    )
                inputs[0].append(gate.activation_scale())
                inputs[1].append(value.activation_scale())
        if calibrated:
            controls.extend(inputs[0] + inputs[1])
        for parts, shape, order in (
            (gu, (experts, 2 * intermediate, h), 0),
            (down, (experts, h, intermediate), 1),
        ):
            native = parts[0][3].native_planes
            layout = (
                native.layout
                if native is not None
                else "batched_block_scale_k16_m128x4_v1"
            )
            recipe.parent(
                parts,
                shape=shape,
                format="nvfp4_mul",
                method=import_encoded,
                layout=layout,
                order=(*placement, order),
            )
    if main_layers:
        recipe.auxiliary_tensor(
            "expert_activation_multipliers",
            AuxiliaryValue("fp32", (len(main_layers), 2, experts), b"".join(controls)),
        )
        for ordinal, layer in enumerate(main_layers):
            for role in ("gate", "up", "down"):
                name = f"text/layers/{layer}/moe/experts/{role}"
                begin = (2 * ordinal + int(role == "down")) * experts
                recipe.use(
                    name,
                    model.parameters[name].inputs[0],
                    activation_policy="AllowA4",
                    auxiliaries={
                        "activation_input_multiplier": AuxiliaryReference(
                            "expert_activation_multipliers", begin, begin + experts
                        )
                    },
                )


def inkling2(model, recipe, sources):
    """Preserve native Inkling-2 BF16/NVFP4_MUL/MXFP8 representations and layouts."""
    if model.config["architectures"] != ["Inkling2ForCausalLM"]:
        raise ValueError("inkling2 requires Inkling2 mathematics")
    cfg = model.config
    recipe.provenance.update(
        mapping="inkling2_v1",
        moe_w13_order="deinterleaved_gate_then_up",
        vocab_padding="truncated_64_aligned_zero_padded",
        dspark_fold="offline_fp64_unembed_hidden_out",
    )
    recipe.place("text/*", (0,))
    if "vision" in model.components:
        recipe.place("vision/*", (1, 0))
    if "dspark" in model.components:
        for role in ("token_embedding", "embed_norm", "output_head"):
            recipe.share("dspark/" + role, "text/" + role)
        recipe.place("dspark/*", (2, 0))

    h = cfg["hidden_size"]
    intermediate = cfg["intermediate_size"]
    experts = cfg["n_routed_experts"]
    width = h * intermediate
    for layer in range(cfg["num_hidden_layers"]):
        p = f"text/layers/{layer}/moe/experts/"
        gate_param = model.parameters[p + "gate"]
        fmt = gate_param.direct_format
        matrices = {
            role: model.parameters[p + role].source.matrix_sources
            for role in ("gate", "up", "down")
        }
        if any(len(values) != experts for values in matrices.values()):
            raise ValueError(f"{p}: expert bank must retain individual matrix sources")
        gu_parts, down_parts = [], []
        for expert in range(experts):
            first, last = expert * width, (expert + 1) * width
            for role in ("gate", "up"):
                gu_parts.append((p + role, first, last, matrices[role][expert]))
            down_parts.append((p + "down", first, last, matrices["down"][expert]))
        if fmt == "nvfp4_mul":
            method, layout, policy = (
                import_encoded,
                "batched_block_scale_k16_m128x4_v1",
                "A16Only",
            )
        elif fmt == "mxfp8":
            method, layout, policy = import_encoded, "row_group_scale_v1", "AllowA8"
        elif fmt == "bf16":
            method, layout, policy = cast_direct, "contiguous_le_v1", "A16Only"
        else:
            raise ValueError(f"{p}: unsupported expert format {fmt!r}")
        for parts, shape, order in (
            (gu_parts, (experts, 2 * intermediate, h), 0),
            (down_parts, (experts, h, intermediate), 1),
        ):
            recipe.parent(
                parts,
                shape=shape,
                format=fmt,
                method=method,
                layout=layout,
                order=(3, layer, order),
            )
        for role in ("gate", "up", "down"):
            name = p + role
            for input_name in model.parameters[name].inputs:
                recipe.use(name, input_name, activation_policy=policy)


RECIPES = {
    "glm5next": glm5next,
    "glm5next_fp4_local": glm5next_fp4_local,
    "inkling2": inkling2,
    "qwen3_6_27b": qwen3_6_27b,
    "qwen3_6_27b_nvfp4": qwen3_6_27b_nvfp4,
    "qwen3_8_27b": qwen3_8_27b,
    "qwen3_8_27b_nvfp4": qwen3_8_27b_nvfp4,
    "qwen3_8_27b_nvfp4_qat": qwen3_8_27b_nvfp4_qat,
    "qwen3_8_27b_nvfp4_swift": qwen3_8_27b_nvfp4_swift,
    "qwen3_8_27b_nvfp4_nvidia": qwen3_8_27b_nvfp4_nvidia,
    "qwen3_8_27b_nvfp4_nvidia_a8policy": qwen3_8_27b_nvfp4_nvidia_a8policy,
    "qwen3_8_27b_nvfp4_nvidia_attn8": qwen3_8_27b_nvfp4_nvidia_attn8,
    "qwen3_8_27b_nvfp4_unsloth_attn8": qwen3_8_27b_nvfp4_unsloth_attn8,
    "qwen3_8_27b_nvfp4_unsloth": qwen3_8_27b_nvfp4_unsloth,
    "qwen3_8_27b_nvfp4_unsloth_noex": qwen3_8_27b_nvfp4_unsloth_noex,
    "qwen3_8_27b_nvfp4_unsloth_nvdiv": qwen3_8_27b_nvfp4_unsloth_nvdiv,
    "qwen3_8_27b_nvfp4_swift15_exc": qwen3_8_27b_nvfp4_swift15_exc,
    "qwen3_8_27b_nvfp4_swift15_nvdraft": qwen3_8_27b_nvfp4_swift15_nvdraft,
    "qwen3_6_35b_a3b": qwen3_6_35b_a3b,
    "qwen3_8_flash_next": qwen3_8_flash_next,
}
