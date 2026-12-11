# SPDX-License-Identifier: Apache-2.0
"""Qwen3-ASR decodes the e3m4 block-FP8 codes sglang stores for its decoder."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from sglang_omni.e3m4_linear import E3M4W8A16LinearMethod
from sglang_omni.models.qwen3_asr.e3m4_w8a16 import (
    ASR_SCALE_ATTR,
    e3m4_asr_requested,
    install_e3m4_linears,
)
from sglang_omni.quantization import dequantize_e3m4_weight

E3M4_QUANT_CONFIG = {
    "quant_method": "fp8",
    "activation_scheme": "dynamic",
    "weight_dtype": "e3m4",
    "weight_block_size": [128, 128],
}
E4M3_QUANT_CONFIG = {
    "quant_method": "fp8",
    "activation_scheme": "dynamic",
    "weight_block_size": [128, 128],
}
# Both kernels need K to divide into 128 column groups and a 512-wide GEMV
# pass, so the fixtures use the smallest shape the decoder linears can have.
ROWS, COLUMNS, BLOCK = 256, 512, 128
DECODER_LINEARS = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")


def make_codes(seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return codes, block scales, and the exact weights those codes encode."""
    generator = torch.Generator().manual_seed(seed)
    # 0x7f and 0xff are the e3m4 NaN patterns, whose decoders disagree, so draw
    # the magnitude below them and the sign separately.
    magnitude = torch.randint(
        0, 0x7F, (ROWS, COLUMNS), generator=generator, dtype=torch.int32
    )
    sign = torch.randint(0, 2, (ROWS, COLUMNS), generator=generator, dtype=torch.int32)
    codes = (magnitude | (sign << 7)).to(torch.uint8).view(torch.float8_e4m3fn)
    scales = torch.arange(
        1,
        (ROWS // BLOCK) * (COLUMNS // BLOCK) + 1,
        dtype=torch.float32,
    ).reshape(ROWS // BLOCK, COLUMNS // BLOCK)
    expected = dequantize_e3m4_weight(codes, scales, BLOCK, BLOCK, torch.bfloat16)
    return codes, scales, expected


class FakeLinear(nn.Module):
    """A decoder linear as sglang builds it from a block-FP8 checkpoint."""

    def __init__(self, weight: torch.Tensor, scale: torch.Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.register_buffer(ASR_SCALE_ATTR, scale, persistent=False)
        self.quant_method = object()


def make_decoder(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[nn.Module, dict[str, nn.Module]]:
    """A language model whose decoder holds the four quantized linear kinds."""
    layers = nn.ModuleList()
    linears: dict[str, nn.Module] = {}
    for _layer in range(2):
        layer = nn.Module()
        layer.self_attn = nn.Module()
        layer.mlp = nn.Module()
        for name in DECODER_LINEARS:
            owner = (
                layer.self_attn if name.endswith(("qkv_proj", "o_proj")) else layer.mlp
            )
            setattr(owner, name, FakeLinear(weight, scale))
            linears[name] = getattr(owner, name)
        layers.append(layer)
    model = nn.Module()
    model.layers = layers
    # The embedding is what the installer reads for the compute dtype, exactly
    # as it does on the real model, where it is unquantized.
    model.embed_tokens = nn.Module()
    model.embed_tokens.weight = nn.Parameter(
        torch.zeros(4, COLUMNS, dtype=torch.bfloat16), requires_grad=False
    )
    decoder = nn.Module()
    decoder.model = model
    return decoder, linears


def test_the_gate_reads_the_weight_dtype_and_not_the_device():
    assert e3m4_asr_requested(SimpleNamespace(quantization_config=E3M4_QUANT_CONFIG))
    assert not e3m4_asr_requested(
        SimpleNamespace(quantization_config=E4M3_QUANT_CONFIG)
    )
    assert not e3m4_asr_requested(SimpleNamespace())


def test_an_ordinary_weighted_decoder_is_left_alone():
    codes, scales, _expected = make_codes(seed=11)
    decoder, linears = make_decoder(codes.to(torch.bfloat16), scales)

    assert (
        install_e3m4_linears(
            decoder, SimpleNamespace(quantization_config=E3M4_QUANT_CONFIG)
        )
        == 0
    )
    assert all(linear.quant_method is not None for linear in linears.values())
    assert not any(
        isinstance(l.quant_method, E3M4W8A16LinearMethod) for l in linears.values()
    )


def test_a_scale_layout_that_does_not_match_the_weight_is_refused(caplog):
    codes, _scales, _expected = make_codes(seed=13)
    decoder, _linears = make_decoder(codes, torch.ones(3, 3))

    with caplog.at_level("WARNING"):
        assert (
            install_e3m4_linears(
                decoder, SimpleNamespace(quantization_config=E3M4_QUANT_CONFIG)
            )
            == 0
        )
    assert "so its codes stay undecoded" in caplog.text


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("token_count", [1, 3])
def test_the_installed_method_decodes_like_the_expanded_weight(token_count):
    import torch.nn.functional as F

    from sglang_omni.kernels.e3m4_w8a16 import use_block_gemm, use_fused_gemv

    codes, scales, expected = make_codes(seed=17)
    decoder, linears = make_decoder(codes.cuda(), scales.cuda())
    config = SimpleNamespace(quantization_config=E3M4_QUANT_CONFIG)

    assert install_e3m4_linears(decoder, config) == len(DECODER_LINEARS) * len(
        decoder.model.layers
    )
    assert isinstance(linears["qkv_proj"].quant_method, E3M4W8A16LinearMethod)

    activations = torch.randn(token_count, COLUMNS, dtype=torch.bfloat16, device="cuda")
    expected_output = F.linear(activations, expected.cuda())
    covered = use_fused_gemv(token_count, ROWS, COLUMNS) or use_block_gemm(
        token_count, ROWS, COLUMNS
    )
    for name, linear in linears.items():
        actual = linear.quant_method.apply(linear, activations)
        assert actual.shape == expected_output.shape, name
        if not covered:
            # Without a kernel for this device the shared scratch expansion is
            # bit exact; with one, the fused kernels round once more.
            assert torch.equal(actual, expected_output), name
        else:
            pass
        error = ((actual - expected_output).norm() / expected_output.norm()).item()
        limit = 5e-3 if token_count == 1 else 5e-2
        assert error < limit, f"{name}: {error}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_transposed_scales_are_put_back_into_the_block_layout():
    import torch.nn.functional as F

    codes, scales, expected = make_codes(seed=19)
    transposed = scales.t().contiguous()
    decoder, linears = make_decoder(codes.cuda(), transposed.cuda())

    count = install_e3m4_linears(
        decoder, SimpleNamespace(quantization_config=E3M4_QUANT_CONFIG)
    )

    assert count == len(DECODER_LINEARS) * len(decoder.model.layers)
    activations = torch.randn(2, COLUMNS, dtype=torch.bfloat16, device="cuda")
    actual = linears["o_proj"].quant_method.apply(linears["o_proj"], activations)
    expected_output = F.linear(activations, expected.cuda())
    error = ((actual - expected_output).norm() / expected_output.norm()).item()
    assert error < 5e-2
