# SPDX-License-Identifier: Apache-2.0
"""Weight-only (W8A16) serving of an e3m4 block-FP8 Qwen3-TTS talker.

:func:`sglang_omni.models.qwen3_tts.sglang_model.Qwen3TTSTalker.e3m4_dequantized_weights`
expands e3m4 codes into compute-dtype weights while loading, which is accurate
but keeps two bytes per weight resident. This module keeps the one-byte codes
plus their block scales resident instead: it decides which of the talker's
parameters may hold codes and swaps their ``quant_method`` for the shared
:class:`sglang_omni.e3m4_linear.E3M4W8A16LinearMethod`, which is what decodes
them in the forward.

Set ``SGLANG_OMNI_TTS_E3M4_W8A16=1`` to opt in; the expansion path stays the
default. The sglang ``ServerArgs`` the stage engine is built from is a pinned
dataclass that rejects unknown keys, so the switch lives in the environment.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from sglang_omni.e3m4_linear import (
    E3M4_SCALE_ATTR,
    E3M4W8A16LinearMethod,
    assert_scales_written,
    planned_scratch,
    resident_mib,
    rows_in_blocks,
)
from sglang_omni.kernels.e3m4_w8a16 import block_gemm_probe, gemv_probe
from sglang_omni.quantization import (
    block_quant_sizes,
    declares_e3m4_weights,
    dequantize_e3m4_weight,
    resolve_quant_config,
)

if TYPE_CHECKING:
    from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker
else:
    pass

logger = logging.getLogger(__name__)

# Only the talker transformer body is converted. The code predictor keeps the
# load-time expansion, which is what its fused decode reads the weight as.
CONVERTED_PREFIX = "model.layers."
STACKED_PARAMS: tuple[tuple[str, str, str | int], ...] = (
    (".qkv_proj", ".q_proj", "q"),
    (".qkv_proj", ".k_proj", "k"),
    (".qkv_proj", ".v_proj", "v"),
    ("gate_up_proj", "gate_proj", 0),
    ("gate_up_proj", "up_proj", 1),
)


@dataclass
class E3M4WeightStream:
    """One pass over the checkpoint stream, split into codes, scales and the rest.

    Unquantized tensors are yielded as they arrive, so an embedding is never
    held twice. Codes and scales are buffered because a weight's scale may
    arrive before or after its codes.
    """

    talker: "Qwen3TTSTalker"
    weights: Iterable[tuple[str, torch.Tensor]]
    block_row_count: int = 128
    block_column_count: int = 128
    compute_dtype: torch.dtype = torch.bfloat16
    codes: dict[str, torch.Tensor] = field(default_factory=dict)
    scales: dict[str, torch.Tensor] = field(default_factory=dict)

    def unquantized(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Yield the tensors this path copies verbatim, buffering the e3m4 ones."""
        for name, loaded_weight in self.weights:
            if loaded_weight.dtype == torch.float8_e4m3fn:
                self.codes[name] = loaded_weight
            elif name.endswith("_scale_inv"):
                self.scales[name] = loaded_weight
            else:
                yield name, loaded_weight

    def scale_for(self, name: str) -> torch.Tensor:
        """The block multipliers of one code tensor, or a hard failure."""
        scale_name = name.removesuffix(".weight") + ".weight_scale_inv"
        weight_scale = self.scales.pop(scale_name, None)
        if weight_scale is None:
            raise RuntimeError(f"{name} holds e3m4 codes but {scale_name} is absent")
        else:
            pass
        return weight_scale

    def expand(self, name: str) -> tuple[str, torch.Tensor]:
        """Expand one code tensor into a compute-dtype weight."""
        weight_codes = self.codes.pop(name)
        return (
            name,
            dequantize_e3m4_weight(
                weight_codes,
                self.scale_for(name),
                self.block_row_count,
                self.block_column_count,
                self.compute_dtype,
            ),
        )


def source_order(name: str) -> int:
    """Where a checkpoint tensor sits inside the parameter it is merged into."""
    for order, (_param_name, weight_name, _shard_id) in enumerate(STACKED_PARAMS):
        if weight_name in name:
            return order
        else:
            pass
    return len(STACKED_PARAMS)


def target_of(
    talker: "Qwen3TTSTalker",
    name: str,
) -> tuple[str, str | int] | None:
    """The talker parameter a checkpoint tensor fills, or None where the
    weight-only path must leave that weight to the load-time expansion."""
    if not name.startswith("talker."):
        return None
    else:
        pass
    target = name[len("talker.") :]
    if not target.startswith(CONVERTED_PREFIX):
        return None
    else:
        pass
    if talker.codec_table_params_mapping.get(target) is not None:
        return None
    else:
        pass
    for param_name, weight_name, shard_id in STACKED_PARAMS:
        if weight_name in target:
            return target.replace(weight_name, param_name), shard_id
        else:
            pass
    return target, None


def conversion_targets(
    talker: "Qwen3TTSTalker",
    stream: E3M4WeightStream,
    tp_size: int,
) -> dict[str, list[tuple[str, str | int]]]:
    """Group the code tensors that may stay resident as codes, by parameter."""
    from sglang.srt.layers.linear import LinearBase
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    if tp_size != 1:
        logger.warning(
            "e3m4 weight-only serving needs tensor parallelism 1 because the "
            "block scales are not sharded across ranks; expanding every weight "
            "at load instead"
        )
        return {}
    else:
        pass
    targets: dict[str, list[tuple[str, str | int]]] = {}
    for name in sorted(stream.codes):
        resolved = target_of(talker, name)
        if resolved is None:
            continue
        else:
            pass
        param_name, shard_id = resolved
        param = talker.cached_params_dict.get(param_name)
        if param is None:
            continue
        else:
            pass
        module = talker.get_submodule(param_name.rsplit(".", 1)[0])
        # note (e3m4): a converted module keeps its code parameter through a
        # reload, so its dtype no longer reads as compute dtype; the installed
        # method is what marks a module as one that hosts codes.
        hosts_codes = isinstance(module.quant_method, E3M4W8A16LinearMethod)
        unquantized_and_plain = (
            isinstance(module, LinearBase)
            and isinstance(module.quant_method, UnquantizedLinearMethod)
            and param.dtype == stream.compute_dtype
        )
        module_hosts_codes = (unquantized_and_plain or hosts_codes) and (
            getattr(module, "weight", None) is param
            and param.ndim == 2
            and param.shape[0] % stream.block_row_count == 0
            and param.shape[1] % stream.block_column_count == 0
        )
        if module_hosts_codes:
            targets.setdefault(param_name, []).append((name, shard_id))
        else:
            pass
    return targets


def convert_module(
    talker: "Qwen3TTSTalker",
    stream: E3M4WeightStream,
    param_name: str,
    sources: list[tuple[str, str | int]],
) -> list[str]:
    """Repoint one module onto resident codes; return the names it now owns."""
    param = talker.cached_params_dict[param_name]
    module = talker.get_submodule(param_name.rsplit(".", 1)[0])
    rows, columns = param.shape
    block_rows = rows // stream.block_row_count
    block_columns = columns // stream.block_column_count
    if isinstance(module.quant_method, E3M4W8A16LinearMethod):
        # A reload of the same checkpoint: the parameter already holds codes and
        # the scale buffer exists, so only the scale values need refilling.
        weight_scale = getattr(module, E3M4_SCALE_ATTR)
        weight_scale.fill_(float("nan"))
    else:
        weight_scale = torch.full(
            (block_rows, block_columns),
            float("nan"),
            dtype=torch.float32,
            device=param.device,
        )
    row_cursor = 0
    for name, _shard_id in sorted(sources, key=lambda item: source_order(item[0])):
        scale = stream.scale_for(name)
        expected = (
            rows_in_blocks(stream.codes[name].shape[0], stream.block_row_count),
            block_columns,
        )
        if tuple(scale.shape) != expected:
            raise RuntimeError(
                f"{name} pairs with a {tuple(scale.shape)} scale, which does not "
                f"tile {rows}x{columns} into blocks of "
                f"({stream.block_row_count}, {stream.block_column_count})"
            )
        else:
            pass
        if row_cursor + scale.shape[0] > block_rows:
            raise RuntimeError(
                f"{param_name} is {rows} rows but its e3m4 scales describe more"
            )
        else:
            pass
        weight_scale[row_cursor : row_cursor + scale.shape[0]] = scale
        row_cursor += scale.shape[0]
    if row_cursor != block_rows:
        raise RuntimeError(
            f"{param_name} is {rows} rows but its e3m4 scales cover only "
            f"{row_cursor * stream.block_row_count} of them"
        )
    else:
        pass
    if not isinstance(module.quant_method, E3M4W8A16LinearMethod):
        module.register_buffer(E3M4_SCALE_ATTR, weight_scale, persistent=False)
        param.data = torch.empty(
            (rows, columns), dtype=torch.float8_e4m3fn, device=param.device
        )
        module.quant_method = E3M4W8A16LinearMethod(stream.compute_dtype)
    else:
        pass
    return [name for name, _shard_id in sources]


def collect_e3m4_stream(
    talker: "Qwen3TTSTalker",
    weights: Iterable[tuple[str, torch.Tensor]],
) -> E3M4WeightStream | None:
    """The buffered e3m4 view of a checkpoint, or None where it is not e3m4."""
    quant_dict = resolve_quant_config(talker.root_config)
    if not declares_e3m4_weights(quant_dict):
        return None
    else:
        pass
    block_row_count, block_column_count = block_quant_sizes(quant_dict)
    return E3M4WeightStream(
        talker=talker,
        weights=weights,
        block_row_count=block_row_count,
        block_column_count=block_column_count,
        compute_dtype=next(talker.parameters()).dtype,
    )


def e3m4_weight_only_weights(
    talker: "Qwen3TTSTalker",
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield the checkpoint weights, keeping the convertible ones as code bytes.

    A weight whose module cannot host resident codes -- the code predictor, a
    shape the blocks do not divide, tensor parallelism above one -- is expanded
    here, which is what the default path does for every weight.
    """
    stream = collect_e3m4_stream(talker, weights)
    if stream is None:
        yield from weights
        return
    else:
        pass
    yield from stream.unquantized()
    if not stream.codes:
        raise RuntimeError(
            "the checkpoint declares e3m4 weight codes but the weight stream "
            "carries no float8 tensors, so the codes were cast before they "
            "reached the model"
        )
    else:
        pass
    code_count = len(stream.codes)
    from sglang.srt.runtime_context import get_parallel

    converted = {
        name
        for param_name, sources in conversion_targets(
            talker, stream, get_parallel().tp_size
        ).items()
        for name in convert_module(talker, stream, param_name, sources)
    }
    for name in sorted(converted):
        yield name, stream.codes.pop(name)
    expanded = sorted(stream.codes)
    for name in expanded:
        yield stream.expand(name)
    if stream.scales:
        raise RuntimeError(f"no e3m4 codes match the scales {sorted(stream.scales)}")
    else:
        pass
    assert_scales_written(talker)
    logger.info(
        "e3m4 weight-only serving on %s: %s of %s block-FP8 weights resident as "
        "codes (%s MiB plus scales), %s expanded at load, dequant scratch %s "
        "elements, fused GEMV %s, block GEMM %s",
        talker.__class__.__name__,
        len(converted),
        code_count,
        resident_mib(talker),
        len(expanded),
        planned_scratch(talker),
        gemv_probe(),
        block_gemm_probe(),
    )
