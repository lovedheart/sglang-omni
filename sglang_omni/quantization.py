# SPDX-License-Identifier: Apache-2.0
"""SGLang-Omni quantization glue for SGLang-owned quantization.

SGLang owns quantization end-to-end: it parses quantization_config, constructs
quantized layers, and executes post-load hooks. This module only provides the
compatibility SGLang cannot infer by itself: Qwen3-Omni's stage-local AutoRound
config normalization and FP8 scale preprocessing for custom weight loaders, and
the e3m4 code decode that Qwen3-TTS needs because SGLang reads every float8
container as e4m3.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    import torch
    from sglang.srt.configs.model_config import ModelConfig
    from transformers import PretrainedConfig
else:
    pass

# A weight preprocessor maps `(target_name, loaded_weight) -> loaded_weight`.
WeightPreprocessor = Callable[[str, "torch.Tensor"], "torch.Tensor"]

_QUANT_METADATA_KEYS: tuple[str, ...] = ("quantization_config", "compression_config")
_NESTED_QUANT_CONFIG_ATTRS: tuple[str, ...] = (
    "text_config",
    "thinker_config",
    "talker_config",
)
_STAGE_PREFIX_BY_ARCH: dict[str, str] = {
    "Qwen3OmniThinkerForCausalLM": "thinker.",
    "Qwen3ASRForConditionalGeneration": "thinker.",
    "Qwen3OmniTalker": "talker.",
}

# The step between the two e3m4 subnormals: 2 ** -(1 + 3 - 2) with a 4-bit
# mantissa, i.e. the value code 0000.mmmm decodes to mantissa * this step.
E3M4_SUBNORMAL_STEP = 0.015625
E3M4_EXPONENT_BIAS_TO_F32 = 124

__all__ = [
    "resolve_quant_config",
    "quant_method_name",
    "is_fp8_block_quant",
    "convert_fp8_weight_scale_inv",
    "get_weight_preprocessor",
    "needs_quant_config_normalization",
    "normalize_quant_config",
    "weight_code_format",
    "declares_e3m4_weights",
    "block_quant_sizes",
    "decode_e3m4_codes",
    "dequantize_e3m4_weight",
]


def to_mutable_dict(quant_config: object, metadata_key: str) -> dict[str, object]:
    """Normalize a quantization metadata value to a mutable dict."""
    if isinstance(quant_config, dict):
        return quant_config
    else:
        pass
    if hasattr(quant_config, "to_dict"):
        quant_dict = quant_config.to_dict()
        if isinstance(quant_dict, dict):
            return quant_dict
        else:
            pass
    else:
        pass
    if hasattr(quant_config, "__dict__"):
        return vars(quant_config)
    else:
        pass
    raise TypeError(
        f"{metadata_key} has unsupported type {type(quant_config).__name__!r}. "
        f"Expected dict or object with to_dict()/__dict__."
    )


def read_metadata(node: object, key: str) -> object:
    """Read `key` off an object- or dict-shaped config node, or `None`."""
    if isinstance(node, dict):
        return node.get(key)
    else:
        pass
    return getattr(node, key, None)


def resolve_quant_config(config: PretrainedConfig | None) -> dict[str, object] | None:
    """Extract a `quantization_config` dict from a root or sub-model config."""
    visited: set[int] = set()

    def _search(node: object) -> dict[str, object] | None:
        if node is None or id(node) in visited:
            return None
        else:
            pass
        visited.add(id(node))

        for key in _QUANT_METADATA_KEYS:
            raw_config = read_metadata(node, key)
            if raw_config is not None:
                return to_mutable_dict(raw_config, key)
            else:
                pass

        for attr in _NESTED_QUANT_CONFIG_ATTRS:
            found = _search(read_metadata(node, attr))
            if found is not None:
                return found
            else:
                pass
        return None

    return _search(config)


def quant_method_name(quant_dict: dict[str, object] | None) -> str | None:
    """Return the checkpoint's normalized quantization method name, or `None`."""
    if not quant_dict:
        return None
    else:
        pass
    method = quant_dict.get("quant_method")
    if method is None:
        return None
    else:
        pass
    return str(method).lower().replace("_", "-")


def is_fp8_block_quant(quant_dict: dict[str, object] | None) -> bool:
    """True when the checkpoint is native block-FP8."""
    if not quant_dict:
        return False
    else:
        pass
    if quant_method_name(quant_dict) != "fp8":
        return False
    else:
        pass
    return quant_dict.get("weight_block_size") is not None


def weight_code_format(quant_dict: dict[str, object] | None) -> str:
    """Return the weight code format a checkpoint declares; e4m3 by default."""
    if not quant_dict:
        return "e4m3"
    else:
        pass
    declared = quant_dict.get("weight_dtype")
    if declared is None:
        return "e4m3"
    else:
        pass
    return str(declared).lower()


def declares_e3m4_weights(quant_dict: dict[str, object] | None) -> bool:
    """True when the fp8 container holds e3m4 codes, which e4m3 kernels misread."""
    return weight_code_format(quant_dict) == "e3m4"


def block_quant_sizes(quant_dict: dict[str, object] | None) -> tuple[int, int]:
    """Return the checkpoint's (rows, columns) block size of its FP8 weights."""
    block_size = None if not quant_dict else quant_dict.get("weight_block_size")
    if not (isinstance(block_size, (list, tuple)) and len(block_size) == 2):
        raise ValueError(
            f"block-FP8 weights need a two-entry weight_block_size, got {block_size!r}"
        )
    else:
        pass
    return int(block_size[0]), int(block_size[1])


def decode_e3m4_codes(weight_codes: "torch.Tensor") -> "torch.Tensor":
    """Expand e3m4 code bytes (s eee mmmm, exponent bias 3) to float32 values."""
    import torch

    unsigned_codes = weight_codes.view(torch.uint8).to(torch.int32)
    exponent_field = (unsigned_codes >> 4) & 7
    mantissa_field = unsigned_codes & 15
    normal_values = (
        ((exponent_field + E3M4_EXPONENT_BIAS_TO_F32) << 23) | (mantissa_field << 19)
    ).view(torch.float32)
    magnitudes = torch.where(
        exponent_field == 0,
        mantissa_field.to(torch.float32) * E3M4_SUBNORMAL_STEP,
        normal_values,
    )
    return torch.where((unsigned_codes & 0x80) != 0, -magnitudes, magnitudes)


def dequantize_e3m4_weight(
    weight_codes: "torch.Tensor",
    weight_dequant_scale: "torch.Tensor",
    block_row_count: int,
    block_column_count: int,
    compute_dtype: "torch.dtype",
) -> "torch.Tensor":
    """Expand one e3m4 block-FP8 weight into compute_dtype.

    weight_dequant_scale is the checkpoint field named weight_scale_inv, which
    holds the per-block multipliers of this format, not their reciprocals.
    """
    import torch

    row_count, column_count = weight_codes.shape
    expected_scale_shape = (
        row_count // block_row_count,
        column_count // block_column_count,
    )
    if (row_count, column_count) != (
        expected_scale_shape[0] * block_row_count,
        expected_scale_shape[1] * block_column_count,
    ):
        raise ValueError(
            f"e3m4 weight of {row_count}x{column_count} is not a whole number of "
            f"{block_row_count}x{block_column_count} blocks"
        )
    else:
        pass
    if tuple(weight_dequant_scale.shape) != expected_scale_shape:
        raise ValueError(
            f"e3m4 scale shape {tuple(weight_dequant_scale.shape)} does not match "
            f"the {expected_scale_shape} block grid of a "
            f"{row_count}x{column_count} weight"
        )
    else:
        pass

    scale_per_row_column = weight_dequant_scale.to(torch.float32)
    scale_per_element = (
        scale_per_row_column.repeat_interleave(block_row_count, dim=0)
        .repeat_interleave(block_column_count, dim=1)
        .contiguous()
    )
    return (decode_e3m4_codes(weight_codes) * scale_per_element).to(compute_dtype)


def convert_fp8_weight_scale_inv(
    target_name: str,
    loaded_weight: "torch.Tensor",
) -> "torch.Tensor":
    """Reciprocate a `weight_scale_inv` tensor into the SGLang runtime scale."""
    if not target_name.endswith("weight_scale_inv"):
        return loaded_weight
    else:
        pass

    import torch

    if not torch.is_floating_point(loaded_weight):
        raise TypeError(f"FP8 scale tensor for {target_name} must be floating point")
    else:
        pass
    if loaded_weight.numel() == 0:
        raise ValueError(f"Invalid empty FP8 scale tensor for {target_name}")
    else:
        pass
    if not bool(torch.isfinite(loaded_weight).all().item()):
        raise ValueError(f"Invalid non-finite FP8 scale tensor for {target_name}")
    else:
        pass
    if bool(torch.any(loaded_weight == 0).item()):
        raise ValueError(f"Invalid zero FP8 scale tensor for {target_name}")
    else:
        pass

    return torch.reciprocal(loaded_weight)


def identity_preprocessor(
    target_name: str, loaded_weight: "torch.Tensor"
) -> "torch.Tensor":
    return loaded_weight


def get_weight_preprocessor(
    config: PretrainedConfig | None = None,
    *,
    fp8_scale_inverted: bool = False,
) -> WeightPreprocessor:
    """Return the per-tensor weight transform for a checkpoint's quantization."""
    quant_dict = resolve_quant_config(config)

    if fp8_scale_inverted and is_fp8_block_quant(quant_dict):
        return convert_fp8_weight_scale_inv
    else:
        pass
    return identity_preprocessor


def needs_quant_config_normalization(
    quant_dict: dict[str, object] | None,
) -> bool:
    """True when the checkpoint's method uses stage-local per-block quant names."""
    method = quant_method_name(quant_dict)
    return method == "auto-round"


def strip_stage_prefix(pattern: str, plain_prefix: str, escaped_prefix: str) -> str:
    """Strip the stage prefix from the start of a regex pattern."""
    if pattern.startswith(escaped_prefix):
        return pattern[len(escaped_prefix) :]
    else:
        pass
    if pattern.startswith(plain_prefix):
        return pattern[len(plain_prefix) :]
    else:
        pass
    leading_wildcard_escaped = r".*" + escaped_prefix
    if pattern.startswith(leading_wildcard_escaped):
        # Drop only the prefix part; keep the leading ".*" wildcard so the
        # normalized regex still matches stage-local module names.
        return r".*" + pattern[len(leading_wildcard_escaped) :]
    else:
        pass
    return pattern


def normalize_extra_config_keys(
    quant_config: dict[str, object], stage_prefix: str
) -> bool:
    """Strip `stage_prefix` from the leading edge of every regex key."""
    extra_config = quant_config.get("extra_config")
    if not (isinstance(extra_config, dict) and extra_config):
        return False
    else:
        pass

    escaped_prefix = stage_prefix.replace(".", r"\.")
    normalized_extra: dict[str, object] = {}
    changed = False
    for key, value in extra_config.items():
        normalized_key = strip_stage_prefix(key, stage_prefix, escaped_prefix)
        changed = changed or normalized_key != key
        normalized_extra[normalized_key] = value

    if not changed:
        return False
    else:
        pass

    quant_config["extra_config"] = normalized_extra
    return True


def normalize_block_name_to_quantize(
    quant_config: dict[str, object], stage_prefix: str
) -> bool:
    """Strip `stage_prefix` from every entry of `block_name_to_quantize`."""
    blocks = quant_config.get("block_name_to_quantize")
    if isinstance(blocks, str):
        block_list = [b.strip() for b in blocks.split(",") if b.strip()]
        was_list = False
    elif isinstance(blocks, list):
        block_list = [str(b) for b in blocks]
        was_list = True
    else:
        return False
    if not block_list:
        return False
    else:
        pass

    normalized_blocks = [
        entry[len(stage_prefix) :] if entry.startswith(stage_prefix) else entry
        for entry in block_list
    ]
    if normalized_blocks == block_list:
        return False
    else:
        pass

    quant_config["block_name_to_quantize"] = (
        normalized_blocks if was_list else ",".join(normalized_blocks)
    )
    return True


def load_writable_quant_config(
    hf_config: PretrainedConfig,
) -> tuple[object, str, dict[str, object], bool] | None:
    """Return `(owner, metadata_key, quant_config, needs_writeback)` for the
    quant metadata discovered on `hf_config` or a nested stage sub-config,
    or `None` if none is found."""
    visited: set[int] = set()

    def _search(node: object) -> tuple[object, str, dict[str, object], bool] | None:
        if node is None or id(node) in visited:
            return None
        else:
            pass
        visited.add(id(node))

        for metadata_key in _QUANT_METADATA_KEYS:
            quant_config_raw = read_metadata(node, metadata_key)
            if quant_config_raw is None:
                continue
            else:
                pass

            quant_config = to_mutable_dict(quant_config_raw, metadata_key)
            # If we created a new dict from a non-dict object, we must write it
            # back after mutation so downstream consumers see the normalized names.
            needs_writeback = quant_config is not quant_config_raw
            return node, metadata_key, quant_config, needs_writeback

        for attr in _NESTED_QUANT_CONFIG_ATTRS:
            found = _search(read_metadata(node, attr))
            if found is not None:
                return found
            else:
                pass
        return None

    return _search(hf_config)


def resolve_stage_prefix(hf_config: PretrainedConfig) -> str | None:
    """Return the checkpoint prefix for the active stage architecture."""
    architectures = getattr(hf_config, "architectures", None) or []
    if not architectures:
        return None
    else:
        pass
    return _STAGE_PREFIX_BY_ARCH.get(architectures[0])


def normalize_quant_config(model_config: ModelConfig) -> None:
    """Strip the active stage's checkpoint prefix from the quant config"""
    hf_config = getattr(model_config, "hf_config", None)
    if hf_config is None:
        return
    else:
        pass

    loaded = load_writable_quant_config(hf_config)
    if loaded is None:
        return
    else:
        pass
    owner, metadata_key, quant_config, needs_writeback = loaded

    stage_prefix = resolve_stage_prefix(hf_config)
    if not stage_prefix:
        return
    else:
        pass

    blocks_changed = normalize_block_name_to_quantize(quant_config, stage_prefix)
    extra_changed = normalize_extra_config_keys(quant_config, stage_prefix)
    if not (blocks_changed or extra_changed):
        return
    else:
        pass

    if needs_writeback:
        setattr(owner, metadata_key, quant_config)
    else:
        pass
