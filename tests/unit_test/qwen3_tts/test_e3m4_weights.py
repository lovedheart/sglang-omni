# SPDX-License-Identifier: Apache-2.0
"""Qwen3-TTS expands the e3m4 block-FP8 codes that its checkpoints store."""

from __future__ import annotations

import pytest
import torch

from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker
from sglang_omni.quantization import (
    block_quant_sizes,
    declares_e3m4_weights,
    decode_e3m4_codes,
    dequantize_e3m4_weight,
    weight_code_format,
)

E3M4_QUANT_CONFIG = {
    "quant_method": "fp8",
    "activation_scheme": "dynamic",
    "weight_dtype": "e3m4",
    "weight_block_size": [2, 2],
}


def make_code_table() -> torch.Tensor:
    """Return the e3m4 value of every stored byte, indexed by that byte."""
    code_bytes = torch.arange(256, dtype=torch.int32).to(torch.uint8)
    return decode_e3m4_codes(code_bytes.view(torch.float8_e4m3fn))


def make_quantized_weight(
    row_count: int,
    column_count: int,
    block_size: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return codes, block scales, and the exact weights those codes encode."""
    generator = torch.Generator().manual_seed(seed)
    code_bytes = torch.randint(
        0,
        256,
        (row_count, column_count),
        generator=generator,
        dtype=torch.int32,
    ).to(torch.uint8)
    codes = code_bytes.view(torch.float8_e4m3fn)
    block_row_count = (row_count + block_size - 1) // block_size
    block_column_count = (column_count + block_size - 1) // block_size
    scales = torch.arange(
        1,
        block_row_count * block_column_count + 1,
        dtype=torch.float32,
    ).reshape(block_row_count, block_column_count)
    scale_per_element = scales.repeat_interleave(block_size, dim=0).repeat_interleave(
        block_size, dim=1
    )
    expected = (decode_e3m4_codes(codes) * scale_per_element).to(torch.bfloat16)
    return codes, scales, expected


def make_talker(quant_config: dict) -> Qwen3TTSTalker:
    talker = object.__new__(Qwen3TTSTalker)
    torch.nn.Module.__init__(talker)
    talker.root_config = {"quantization_config": quant_config}
    talker.register_parameter(
        "anchor",
        torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.bfloat16)),
    )
    return talker


def test_decode_matches_the_e3m4_encoding():
    table = make_code_table()

    assert table[0].item() == 0.0
    assert table[1].item() == pytest.approx(1.0 / 64.0)
    assert table[16].item() == pytest.approx(0.25)
    assert table[0x7F].item() == pytest.approx(31.0)
    assert table[0x81].item() == pytest.approx(-1.0 / 64.0)
    assert table[0xFF].item() == pytest.approx(-31.0)
    assert bool(torch.isfinite(table).all())


def test_weight_code_format_defaults_to_e4m3():
    assert weight_code_format({}) == "e4m3"
    assert weight_code_format(E3M4_QUANT_CONFIG) == "e3m4"
    assert declares_e3m4_weights(E3M4_QUANT_CONFIG) is True
    assert block_quant_sizes(E3M4_QUANT_CONFIG) == (2, 2)


def test_dequantize_expands_each_block_scale():
    codes, scales, expected = make_quantized_weight(
        row_count=4, column_count=6, block_size=2, seed=7
    )

    actual = dequantize_e3m4_weight(codes, scales, 2, 2, torch.bfloat16)

    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected)


def test_dequantize_rejects_a_misaligned_shard():
    codes, scales, _ = make_quantized_weight(
        row_count=4, column_count=4, block_size=2, seed=11
    )

    with pytest.raises(ValueError, match="whole number"):
        dequantize_e3m4_weight(codes[:3], scales, 2, 2, torch.bfloat16)
    with pytest.raises(ValueError, match="block grid"):
        dequantize_e3m4_weight(codes, scales[:1], 2, 2, torch.bfloat16)


def test_dequantize_a_quantized_gaussian_stays_near_the_original():
    block_size = 128
    generator = torch.Generator().manual_seed(21)
    original = (
        torch.randn(2 * block_size, 2 * block_size, generator=generator) * 0.02
    ).float()
    blocks = original.reshape(2, block_size, 2, block_size)
    scales = (blocks.abs().amax(dim=(1, 3)) / 30.0).contiguous()
    scaled = (blocks / scales[:, None, :, None]).clamp(-30.0, 30.0)
    positive_table = make_code_table()[:128]
    magnitude_bytes = (scaled.abs().unsqueeze(-1) - positive_table).abs().argmin(-1)
    code_bytes = magnitude_bytes | torch.where(scaled < 0, 128, 0).to(torch.int64)
    # [block_row, row, block_column, column] is already row-major in the weight.
    codes = (
        code_bytes.reshape(2 * block_size, 2 * block_size)
        .to(torch.int32)
        .to(torch.uint8)
        .view(torch.float8_e4m3fn)
    )

    restored = dequantize_e3m4_weight(
        codes,
        scales,
        block_size,
        block_size,
        torch.float32,
    )

    # e3m4 keeps 4 significand bits, so its relative step is 1.6% to 3.1%.
    relative_error = ((restored - original).norm() / original.norm()).item()
    assert relative_error < 0.04


def test_codes_and_scales_become_one_weight_per_layer():
    codes, scales, expected = make_quantized_weight(
        row_count=4, column_count=6, block_size=2, seed=3
    )
    talker = make_talker(E3M4_QUANT_CONFIG)
    stream = [
        ("talker.model.layers.0.mlp.gate_proj.weight", codes),
        ("talker.model.layers.0.mlp.gate_proj.weight_scale_inv", scales),
        ("talker.speaker_encoder.weight", torch.ones(2, 2, dtype=torch.bfloat16)),
    ]

    loaded = dict(talker.e3m4_dequantized_weights(iter(stream)))

    assert set(loaded) == {
        "talker.model.layers.0.mlp.gate_proj.weight",
        "talker.speaker_encoder.weight",
    }
    weight = loaded["talker.model.layers.0.mlp.gate_proj.weight"]
    assert weight.dtype == torch.bfloat16
    assert torch.equal(weight, expected)
    assert torch.equal(loaded["talker.speaker_encoder.weight"], torch.ones(2, 2))


def test_plain_checkpoint_streams_untouched():
    codes, _scales, _expected = make_quantized_weight(
        row_count=2, column_count=2, block_size=2, seed=5
    )
    talker = make_talker({"quant_method": "fp8"})
    stream = [("talker.model.layers.0.mlp.gate_proj.weight", codes)]

    loaded = list(talker.e3m4_dequantized_weights(iter(stream)))

    assert loaded == stream


def test_codes_without_their_scales_are_refused():
    codes, _scales, _expected = make_quantized_weight(
        row_count=2, column_count=2, block_size=2, seed=5
    )
    talker = make_talker(E3M4_QUANT_CONFIG)
    stream = [("talker.model.layers.0.mlp.gate_proj.weight", codes)]

    with pytest.raises(RuntimeError, match="is absent"):
        list(talker.e3m4_dequantized_weights(iter(stream)))


def test_scales_without_their_codes_are_refused():
    _codes, scales, _expected = make_quantized_weight(
        row_count=2, column_count=2, block_size=2, seed=5
    )
    talker = make_talker(E3M4_QUANT_CONFIG)
    stream = [("talker.model.layers.0.mlp.gate_proj.weight_scale_inv", scales)]

    with pytest.raises(RuntimeError, match="carries no float8"):
        list(talker.e3m4_dequantized_weights(iter(stream)))
