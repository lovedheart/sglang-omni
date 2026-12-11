# SPDX-License-Identifier: Apache-2.0
"""The shared ``quant_method`` for serving a module whose weight is e3m4 codes.

sglang reads every ``float8`` container as e4m3, so a checkpoint whose
``quantization_config`` says ``weight_dtype: e3m4`` lands code bytes that no
stock kernel can decode: :mod:`sglang_omni.quantization` proves the gap, and
:mod:`sglang_omni.kernels.e3m4_w8a16` holds the decoders. This module is the
one place that routes a forward through them, so any stage that keeps e3m4
codes resident -- the Qwen3-TTS talker today, the Qwen3-ASR decoder -- installs
the same :class:`E3M4W8A16LinearMethod` instead of duplicating the dispatch:

* one activation row (M=1, the single-stream decode band) goes to
  :func:`sglang_omni.kernels.e3m4_w8a16.fused_gemv`, which decodes in registers
  and keeps bf16 activations;
* two to 64 rows (the batched decode bands) go to
  :func:`sglang_omni.kernels.e3m4_w8a16.block_gemm`, which reads the codes on
  tensor cores and therefore quantizes the *activations* to e4m3 per
  (row, 128-column) group;
* every other shape expands the weight into the shared scratch and runs the
  ordinary bf16 GEMM, so the arithmetic is identical to a load-time expansion
  and only the resident footprint differs.

Both kernel switches live in the environment (``SGLANG_OMNI_TTS_E3M4_GEMV``,
``SGLANG_OMNI_TTS_E3M4_BLOCK_GEMM``) because the sglang ``ServerArgs`` the stage
engines are built from are pinned dataclasses that reject unknown keys.
"""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F

from sglang_omni.kernels.e3m4_w8a16 import (
    block_gemm,
    dequantize_e3m4_codes_inplace,
    ensure_dequant_scratch,
    fused_gemv,
    use_block_gemm,
    use_fused_gemv,
)

logger = logging.getLogger(__name__)

# Buffer holding one fp32 multiplier per weight block, registered on each
# converted module rather than under the checkpoint's own parameter name.
# A stage whose loader already keeps the block scales in a parameter (the ASR
# gets ``weight_scale_inv`` from sglang) points the method at it instead.
E3M4_SCALE_ATTR = "e3m4_weight_scale"


class E3M4W8A16LinearMethod:
    """The ``QuantMethod`` surface of a module whose weight is e3m4 codes.

    Installed on a module whose weight is already code bytes (a converted
    compute-dtype parameter, or an fp8 parameter sglang built from a block-FP8
    checkpoint). Only ``quant_method`` changes, so a ``weight_loader`` closure
    bound to the parameter and the entries of a cached parameter dict stay
    valid.
    """

    def __init__(
        self,
        compute_dtype: torch.dtype,
        scale_attr: str = E3M4_SCALE_ATTR,
    ) -> None:
        self.compute_dtype = compute_dtype
        self.scale_attr = scale_attr

    def create_weights(self, *args: object, **kwargs: object) -> None:
        """Unsupported: this path converts parameters that already exist."""
        raise RuntimeError(
            "e3m4 weight-only serving converts parameters after the module was "
            "built; it does not create weights"
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Size the shared scratch so no CUDA graph capture can force it to grow."""
        rows, columns = layer.weight.shape
        ensure_dequant_scratch((rows, columns), self.compute_dtype, layer.weight.device)

    def apply(
        self,
        layer: torch.nn.Module,
        activations: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``activations @ dequantized(weight).T + bias``."""
        weight_codes = layer.weight
        weight_scale = getattr(layer, self.scale_attr)
        rows, columns = weight_codes.shape
        output_shape = [*activations.shape[:-1], rows]
        activations_2d = activations.reshape(-1, columns)
        # note (e3m4): the fused GEMV reads one bf16 activation row and wants
        # 16-byte aligned operands; everything else expands into the scratch.
        if bias is None and use_fused_gemv(activations_2d.shape[0], rows, columns):
            aligned = (
                activations_2d.dtype == self.compute_dtype
                and activations_2d.data_ptr() % 16 == 0
                and weight_codes.data_ptr() % 16 == 0
            )
            if aligned:
                expanded = fused_gemv(
                    activations_2d[0], weight_codes, weight_scale
                ).view(output_shape)
                return expanded
            else:
                pass
        else:
            pass
        # note (e3m4): the batched decode band goes to the block-FP8 GEMM, which
        # reads the codes directly at the cost of e4m3 activations; only the
        # shapes it cannot take pay the scratch expansion below.
        if (
            bias is None
            and activations_2d.dtype == self.compute_dtype
            and use_block_gemm(activations_2d.shape[0], rows, columns)
        ):
            try:
                return block_gemm(activations_2d, weight_codes, weight_scale).view(
                    output_shape
                )
            except Exception:  # noqa: BLE001
                # The kernel layer already logged and latched the failure, so
                # this is the one clean fallback rather than a second warning.
                pass
        else:
            pass
        expanded = ensure_dequant_scratch(
            (rows, columns), self.compute_dtype, weight_codes.device
        )
        dequantize_e3m4_codes_inplace(weight_codes, weight_scale, expanded)
        return F.linear(activations_2d, expanded, bias).view(output_shape)


def rows_in_blocks(rows: int, block_row_count: int) -> int:
    if rows % block_row_count:
        raise RuntimeError(
            f"a {rows}-row shard does not divide into blocks of {block_row_count}"
        )
    else:
        pass
    return rows // block_row_count


def hosts_e3m4_codes(module: object) -> bool:
    """Whether a module's weight is e3m4 codes decoded by this method."""
    return isinstance(getattr(module, "quant_method", None), E3M4W8A16LinearMethod)


def compute_dtype_of(root: torch.nn.Module) -> torch.dtype:
    """The dtype this model's activations and unquantized weights use.

    ``next(root.parameters())`` is not a safe source: in a quantized model the
    first parameter can be a code tensor, and a norm can be fp32 while the
    activations are bf16. The embedding is what the first forward actually
    reads, so its width is the compute width; failing that, take the first
    parameter that is neither a code container nor an index.
    """
    embedding = getattr(getattr(root, "model", None), "embed_tokens", None)
    weight = getattr(embedding, "weight", None)
    if weight is not None:
        return weight.dtype
    else:
        pass
    for parameter in root.parameters():
        if parameter.dtype in (torch.float8_e4m3fn, torch.float8_e5m2, torch.uint8):
            continue
        elif parameter.is_floating_point():
            return parameter.dtype
        else:
            pass
    return torch.bfloat16


def scale_attribute(module: torch.nn.Module) -> str:
    """The name under which this module keeps its block scales."""
    return getattr(module.quant_method, "scale_attr", E3M4_SCALE_ATTR)


def assert_scales_written(root: torch.nn.Module) -> None:
    """Fail where a converted module never received one of its block scales."""
    missing = [
        name
        for name, module in root.named_modules()
        if hosts_e3m4_codes(module)
        and bool(torch.isnan(getattr(module, scale_attribute(module))).any())
    ]
    if missing:
        raise RuntimeError(
            f"no e3m4 scales landed in {missing}, so those parameters hold only "
            "part of their weights"
        )
    else:
        pass


def resident_code_bytes(root: torch.nn.Module) -> int:
    """Bytes held by the resident e3m4 codes and their scales."""
    total = 0
    for _name, module in root.named_modules():
        if not hosts_e3m4_codes(module):
            continue
        else:
            pass
        total += module.weight.numel()
        total += getattr(module, scale_attribute(module)).numel() * 4
    return total


def resident_mib(root: torch.nn.Module) -> int:
    return resident_code_bytes(root) // 2**20


def planned_scratch(root: torch.nn.Module) -> int:
    """Elements the shared scratch must hold: the widest converted weight."""
    return max(
        (
            module.weight.numel()
            for _name, module in root.named_modules()
            if hosts_e3m4_codes(module)
        ),
        default=0,
    )
