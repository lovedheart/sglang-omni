# SPDX-License-Identifier: Apache-2.0
"""Serving a block-FP8 e3m4 Qwen3-ASR decoder by decoding the stored codes.

sglang parses the checkpoint's ``quantization_config`` (``quant_method: fp8``,
``weight_block_size: [128, 128]``) and builds the decoder linears from it, so
the code bytes and the per-block scales land in the parameters exactly as the
checkpoint holds them. What sglang cannot do is *read* them: it decodes every
``float8`` container as e4m3, and a 4-bit-mantissa e3m4 code reinterpreted as
e4m3 is wrong by up to an order of magnitude, which turns the transcription
into the gibberish an e3m4 ASR checkpoint produces out of the box. torch has no
e3m4 dtype, so no server flag can fix the reading; the decode has to happen
where the weight is consumed.

:func:`install_e3m4_linears` therefore replaces each decoder linear's
``quant_method`` with the shared
:class:`sglang_omni.e3m4_linear.E3M4W8A16LinearMethod`, which reads the resident
codes through the e3m4 GEMV, the 128x128 block GEMM, or the scratch expansion.
The codes stay one byte per weight, so unlike a load-time expansion this path
costs no extra resident memory, and it is more accurate than requantizing the
decoded weights to e4m3: the checkpoint's own block scales are applied
unmodified.

Only the decoder linears named in :data:`DECODER_LINEAR_NAMES` are converted.
The audio tower is built unquantized, and ``embed_tokens``/``lm_head`` are in
the checkpoint's ``modules_to_not_convert``, so both keep their bf16 weights.
"""

from __future__ import annotations

import logging

import torch

from sglang_omni.e3m4_linear import (
    E3M4_SCALE_ATTR,
    E3M4W8A16LinearMethod,
    assert_scales_written,
    compute_dtype_of,
    planned_scratch,
    resident_mib,
)
from sglang_omni.kernels.e3m4_w8a16 import (
    ACTIVATION_GROUP,
    GEMV_K_MULTIPLE,
    block_gemm_probe,
    gemv_probe,
)
from sglang_omni.quantization import (
    block_quant_sizes,
    declares_e3m4_weights,
    resolve_quant_config,
)

logger = logging.getLogger(__name__)

# The linears the quantizer converted; anything else the decoder holds stays as
# it was built, because there is then no code tensor to decode.
DECODER_LINEAR_NAMES: tuple[str, ...] = (
    "qkv_proj",
    "o_proj",
    "gate_up_proj",
    "down_proj",
)
# sglang registers the per-block multipliers of a block-FP8 checkpoint under
# this name, in the checkpoint's [rows / block, columns / block] layout.
ASR_SCALE_ATTR = "weight_scale_inv"


def e3m4_asr_requested(config: object) -> bool:
    """Whether this ASR checkpoint holds e3m4 codes that need decoding.

    Unlike the talker's weight-only path there is nothing to opt into: the
    codes are resident either way, and leaving them to sglang's e4m3 reading
    produces an unusable transcription.
    """
    return declares_e3m4_weights(resolve_quant_config(config))


def scale_source(
    module: torch.nn.Module,
    rows: int,
    columns: int,
    block_row_count: int,
    block_column_count: int,
) -> tuple[torch.Tensor, bool] | None:
    """The module's block scales, and whether they are already in place.

    Returns None where the module carries no scale tensor describing this
    weight, which leaves it to whatever method built it rather than guessing at
    a layout. ``in_place`` tells the caller it can point the method straight at
    the loader's own tensor instead of paying for a copy.
    """
    scale = getattr(module, ASR_SCALE_ATTR, None)
    if scale is None or scale.ndim != 2:
        return None
    else:
        pass
    expected = (rows // block_row_count, columns // block_column_count)
    transposed = tuple(scale.shape) == expected[::-1] and expected[0] != expected[1]
    if not transposed and tuple(scale.shape) != expected:
        logger.warning(
            "%s holds %s block scales for a %sx%s weight, so its codes stay "
            "undecoded",
            tuple(scale.shape),
            ASR_SCALE_ATTR,
            rows,
            columns,
        )
        return None
    else:
        pass
    # A loader that transposed them (a GEMM wanting K-major scales) or stored
    # them narrower than fp32 still describes the same blocks; restore the
    # layout and width the decoders index.
    normalized = scale.detach()
    if transposed:
        normalized = normalized.t().contiguous()
        in_place = False
    elif normalized.dtype != torch.float32:
        normalized = normalized.float().contiguous()
        in_place = False
    else:
        normalized = normalized.contiguous()
        in_place = normalized.data_ptr() == scale.data_ptr()
    return normalized, in_place


def install_e3m4_linears(
    language_model: torch.nn.Module,
    config: object,
) -> int:
    """Point the decoder linears at the e3m4 decoders; return how many moved.

    A linear whose weight is not fp8 code (an unquantized checkpoint) or whose
    shape the block scales do not tile is left alone, so this is safe to call
    whenever a checkpoint declares e3m4.
    """
    block_row_count, block_column_count = block_quant_sizes(
        resolve_quant_config(config)
    )
    compute_dtype = compute_dtype_of(language_model)
    converted = 0
    skipped: list[str] = []
    for name, module in language_model.model.named_modules():
        if name.split(".")[-1] not in DECODER_LINEAR_NAMES:
            continue
        elif isinstance(getattr(module, "quant_method", None), E3M4W8A16LinearMethod):
            continue
        elif getattr(module, "weight", None) is None:
            continue
        else:
            pass
        weight = module.weight
        if weight.dtype != torch.float8_e4m3fn:
            skipped.append(f"{name} ({weight.dtype})")
            continue
        else:
            pass
        rows, columns = weight.shape
        if rows % block_row_count or columns % block_column_count:
            skipped.append(f"{name} ({rows}x{columns})")
            continue
        else:
            pass
        scaled = scale_source(
            module, rows, columns, block_row_count, block_column_count
        )
        if scaled is None:
            skipped.append(f"{name} (no {ASR_SCALE_ATTR})")
            continue
        else:
            pass
        weight_scale, in_place = scaled
        if in_place:
            scale_attr = ASR_SCALE_ATTR
        else:
            # The loader's tensor was transposed or narrower: publish the
            # restored one, because the method reads scales off the module.
            module.register_buffer(E3M4_SCALE_ATTR, weight_scale, persistent=False)
            scale_attr = E3M4_SCALE_ATTR
        module.quant_method = E3M4W8A16LinearMethod(compute_dtype, scale_attr)
        module.quant_method.process_weights_after_loading(module)
        converted += 1
    if converted:
        assert_scales_written(language_model)
    else:
        pass
    if skipped:
        logger.warning(
            "e3m4 ASR decode left %s decoder linears untouched, first few: %s",
            len(skipped),
            ", ".join(skipped[:4]),
        )
    else:
        pass
    logger.info(
        "e3m4 ASR weight-only serving on %s decoder linears: %s MiB of codes "
        "plus scales, dequant scratch %s elements, kernel shapes K%%%s and K%%%s, "
        "fused GEMV %s, block GEMM %s",
        converted,
        resident_mib(language_model),
        planned_scratch(language_model),
        GEMV_K_MULTIPLE,
        ACTIVATION_GROUP,
        gemv_probe(),
        block_gemm_probe(),
    )
    return converted
