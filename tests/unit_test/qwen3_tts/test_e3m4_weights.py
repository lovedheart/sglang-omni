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
    # 0x7f and 0xff are the e3m4 NaN patterns: the tensor-core decoder yields
    # NaN for them while the software decoder yields a large finite value, so a
    # fixture drawing all 256 bytes disagrees by construction, not by error.
    # Draw the sign separately so every code stays finite.
    magnitude = torch.randint(
        0, 0x7F, (row_count, column_count), generator=generator, dtype=torch.int32
    )
    sign = torch.randint(
        0, 2, (row_count, column_count), generator=generator, dtype=torch.int32
    )
    code_bytes = (magnitude | (sign << 7)).to(torch.uint8)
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


# --- weight-only (W8A16) serving: the code bytes stay resident --------------


class StandInUnquantizedMethod:
    """Stands in for sglang's ``UnquantizedLinearMethod``.

    A real sglang linear cannot be built until a parallel context is published,
    which needs a scheduler process. The conversion selects on a module owning a
    compute-dtype parameter whose method is the unquantized one, so these tests
    patch that class identity and still exercise the selection, the merge order
    and the refusal paths.
    """


class FakeParallel:
    """The part of sglang's parallel namespace that the conversion reads."""

    def __init__(self, tp_size: int) -> None:
        self.tp_size = tp_size


def patch_selection_surfaces(monkeypatch, tp_size: int = 1) -> None:
    monkeypatch.setattr("sglang.srt.layers.linear.LinearBase", torch.nn.Module)
    monkeypatch.setattr(
        "sglang.srt.layers.quantization.unquant.UnquantizedLinearMethod",
        StandInUnquantizedMethod,
    )
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_parallel", lambda: FakeParallel(tp_size)
    )


def make_fake_linear(row_count: int, column_count: int) -> torch.nn.Module:
    linear = torch.nn.Module()
    linear.register_parameter(
        "weight",
        torch.nn.Parameter(
            torch.zeros(row_count, column_count, dtype=torch.bfloat16),
            requires_grad=False,
        ),
    )
    linear.quant_method = StandInUnquantizedMethod()
    linear.bias = None
    return linear


def make_weight_only_talker() -> Qwen3TTSTalker:
    """A talker-shaped fake: one transformer layer, plus the code predictor."""
    talker = make_talker(E3M4_QUANT_CONFIG)
    talker.codec_table_params_mapping = {}
    talker.model = torch.nn.Module()
    talker.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    layer = talker.model.layers[0]
    layer.self_attn = torch.nn.Module()
    layer.self_attn.qkv_proj = make_fake_linear(6, 4)
    layer.mlp = torch.nn.Module()
    layer.mlp.gate_up_proj = make_fake_linear(4, 4)
    talker.code_predictor = torch.nn.Module()
    talker.code_predictor.model = torch.nn.Module()
    talker.code_predictor.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    talker.code_predictor.model.layers[0].mlp = torch.nn.Module()
    talker.code_predictor.model.layers[0].mlp.gate_proj = make_fake_linear(2, 2)
    talker.cached_params_dict = {
        "model.layers.0.self_attn.qkv_proj.weight": layer.self_attn.qkv_proj.weight,
        "model.layers.0.mlp.gate_up_proj.weight": layer.mlp.gate_up_proj.weight,
        "code_predictor.model.layers.0.mlp.gate_proj.weight": (
            talker.code_predictor.model.layers[0].mlp.gate_proj.weight
        ),
    }
    return talker


def make_talker_weight_stream() -> list[tuple[str, torch.Tensor]]:
    """One layer's qkv, mlp and predictor weights as codes plus block scales."""
    stream: list[tuple[str, torch.Tensor]] = []
    for name, rows in (
        ("self_attn.q_proj", 2),
        ("self_attn.k_proj", 2),
        ("self_attn.v_proj", 2),
        ("mlp.gate_proj", 2),
        ("mlp.up_proj", 2),
    ):
        codes, scales, _expected = make_quantized_weight(rows, 4, 2, seed=len(name))
        stream.append((f"talker.model.layers.0.{name}.weight", codes))
        stream.append((f"talker.model.layers.0.{name}.weight_scale_inv", scales))
    codes, scales, _expected = make_quantized_weight(2, 2, 2, seed=13)
    stream.append(("talker.code_predictor.model.layers.0.mlp.gate_proj.weight", codes))
    stream.append(
        ("talker.code_predictor.model.layers.0.mlp.gate_proj.weight_scale_inv", scales)
    )
    return stream


def test_weight_only_stream_keeps_the_codes_and_orders_their_scales(monkeypatch):
    from sglang_omni.models.qwen3_tts.e3m4_w8a16 import (
        E3M4_SCALE_ATTR,
        e3m4_weight_only_weights,
    )

    patch_selection_surfaces(monkeypatch)
    talker = make_weight_only_talker()
    stream = make_talker_weight_stream()
    by_name = dict(stream)

    loaded = dict(e3m4_weight_only_weights(talker, iter(stream)))

    qkv = talker.model.layers[0].self_attn.qkv_proj
    gate_up = talker.model.layers[0].mlp.gate_up_proj
    predictor = talker.code_predictor.model.layers[0].mlp.gate_proj
    # The talker body arrives as the code bytes the checkpoint stored.
    assert (
        loaded["talker.model.layers.0.self_attn.q_proj.weight"]
        is by_name["talker.model.layers.0.self_attn.q_proj.weight"]
    )
    assert qkv.weight.dtype == torch.float8_e4m3fn
    assert qkv.weight.shape == (6, 4)
    # Every scale row of a converted parameter must have been filled.
    assert getattr(qkv, E3M4_SCALE_ATTR).shape == (3, 2)
    assert getattr(gate_up, E3M4_SCALE_ATTR).shape == (2, 2)
    assert not bool(torch.isnan(getattr(qkv, E3M4_SCALE_ATTR)).any())
    assert not bool(torch.isnan(getattr(gate_up, E3M4_SCALE_ATTR)).any())
    # The predictor is outside the converted prefix, so it is expanded.
    expanded_predictor = loaded[
        "talker.code_predictor.model.layers.0.mlp.gate_proj.weight"
    ]
    assert expanded_predictor.dtype == torch.bfloat16
    assert predictor.weight.dtype == torch.bfloat16


def test_weight_only_scale_rows_follow_their_source_tensors(monkeypatch):
    from sglang_omni.models.qwen3_tts.e3m4_w8a16 import (
        E3M4_SCALE_ATTR,
        e3m4_weight_only_weights,
    )

    patch_selection_surfaces(monkeypatch)
    talker = make_weight_only_talker()
    stream = make_talker_weight_stream()
    scales = {
        name.removesuffix(".weight_scale_inv"): tensor
        for name, tensor in stream
        if name.endswith("_scale_inv")
    }

    list(e3m4_weight_only_weights(talker, iter(stream)))

    qkv_scale = getattr(talker.model.layers[0].self_attn.qkv_proj, E3M4_SCALE_ATTR)
    gate_up_scale = getattr(talker.model.layers[0].mlp.gate_up_proj, E3M4_SCALE_ATTR)
    assert torch.equal(
        qkv_scale[0], scales["talker.model.layers.0.self_attn.q_proj"][0]
    )
    assert torch.equal(
        qkv_scale[1], scales["talker.model.layers.0.self_attn.k_proj"][0]
    )
    assert torch.equal(
        qkv_scale[2], scales["talker.model.layers.0.self_attn.v_proj"][0]
    )
    assert torch.equal(
        gate_up_scale[0], scales["talker.model.layers.0.mlp.gate_proj"][0]
    )
    assert torch.equal(gate_up_scale[1], scales["talker.model.layers.0.mlp.up_proj"][0])


def test_weight_only_stream_expands_everything_at_tensor_parallelism_above_one(
    monkeypatch,
):
    from sglang_omni.models.qwen3_tts.e3m4_w8a16 import e3m4_weight_only_weights

    patch_selection_surfaces(monkeypatch, tp_size=2)
    talker = make_weight_only_talker()
    stream = make_talker_weight_stream()

    loaded = dict(e3m4_weight_only_weights(talker, iter(stream)))

    assert all(tensor.dtype == torch.bfloat16 for tensor in loaded.values())
    assert talker.model.layers[0].self_attn.qkv_proj.weight.dtype == torch.bfloat16


def test_weight_only_stream_refuses_a_scale_that_does_not_tile(monkeypatch):
    from sglang_omni.models.qwen3_tts.e3m4_w8a16 import e3m4_weight_only_weights

    patch_selection_surfaces(monkeypatch)
    talker = make_weight_only_talker()
    stream = make_talker_weight_stream()
    broken = [
        (
            name,
            torch.zeros(2, 2) if name.endswith("q_proj.weight_scale_inv") else tensor,
        )
        for name, tensor in stream
    ]

    with pytest.raises(RuntimeError, match="does not tile"):
        list(e3m4_weight_only_weights(talker, iter(broken)))


def test_a_second_load_reuses_the_resident_codes(monkeypatch):
    from sglang_omni.models.qwen3_tts.e3m4_w8a16 import (
        E3M4_SCALE_ATTR,
        E3M4W8A16LinearMethod,
        e3m4_weight_only_weights,
    )

    patch_selection_surfaces(monkeypatch)
    talker = make_weight_only_talker()

    list(e3m4_weight_only_weights(talker, iter(make_talker_weight_stream())))
    qkv = talker.model.layers[0].self_attn.qkv_proj
    scale_identity = getattr(qkv, E3M4_SCALE_ATTR)
    method = qkv.quant_method
    list(e3m4_weight_only_weights(talker, iter(make_talker_weight_stream())))

    assert isinstance(qkv.quant_method, E3M4W8A16LinearMethod)
    assert qkv.quant_method is method
    assert getattr(qkv, E3M4_SCALE_ATTR) is scale_identity


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_the_triton_dequant_expands_like_the_load_time_expansion():
    from sglang_omni.kernels.e3m4_w8a16 import dequantize_e3m4_codes_inplace

    codes, scales, expected = make_quantized_weight(256, 256, 128, seed=31)
    actual = torch.empty((256, 256), dtype=torch.bfloat16, device="cuda")

    dequantize_e3m4_codes_inplace(codes.cuda(), scales.cuda(), actual)

    assert torch.equal(actual, expected.cuda())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_the_fused_gemv_matches_a_gemm_on_the_expanded_weight():
    from sglang_omni.kernels.e3m4_w8a16 import fused_gemv, use_fused_gemv

    codes, scales, expected = make_quantized_weight(256, 512, 128, seed=41)
    if not use_fused_gemv(1, 256, 512):
        pytest.skip("the fused GEMV does not cover this device")
    expected = expected.cuda()
    activations = torch.randn(512, dtype=torch.bfloat16, device="cuda")

    actual = fused_gemv(activations, codes.cuda(), scales.cuda())

    reference = torch.nn.functional.linear(activations.unsqueeze(0), expected)
    relative_error = ((actual - reference.squeeze(0)).norm() / reference.norm()).item()
    assert relative_error < 5e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("token_count", [1, 3])
def test_weight_only_apply_matches_the_expanded_linear(token_count):
    from sglang_omni.models.qwen3_tts.e3m4_w8a16 import (
        E3M4_SCALE_ATTR,
        E3M4W8A16LinearMethod,
    )

    codes, scales, expected = make_quantized_weight(256, 512, 128, seed=51)
    linear = make_fake_linear(256, 512)
    linear.weight.data = codes.cuda()
    linear.register_buffer(E3M4_SCALE_ATTR, scales.cuda(), persistent=False)
    method = E3M4W8A16LinearMethod(torch.bfloat16)
    activations = torch.randn(token_count, 512, dtype=torch.bfloat16, device="cuda")
    expected_output = torch.nn.functional.linear(activations, expected.cuda())

    actual = method.apply(linear, activations)

    assert actual.shape == expected_output.shape
    # The fused GEMV (one row) and the block GEMM (the batched decode band)
    # both accumulate in fp32 and round once, so they differ from a cuBLAS GEMM
    # on the same values by summation order; the block GEMM additionally
    # quantizes activations to e4m3 per (row, 128 columns).
    relative_error = ((actual - expected_output).norm() / expected_output.norm()).item()
    if token_count == 1:
        assert relative_error < 5e-3
    else:
        assert relative_error < 5e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_disabling_the_block_gemm_restores_bit_exact_batches(monkeypatch):
    """The escape hatch has to reproduce the load-time expansion exactly."""
    from sglang_omni.kernels import e3m4_w8a16
    from sglang_omni.models.qwen3_tts.e3m4_w8a16 import (
        E3M4_SCALE_ATTR,
        E3M4W8A16LinearMethod,
    )

    monkeypatch.setenv(e3m4_w8a16.E3M4_BLOCK_GEMM_ENV, "0")
    codes, scales, expected = make_quantized_weight(256, 512, 128, seed=71)
    linear = make_fake_linear(256, 512)
    linear.weight.data = codes.cuda()
    linear.register_buffer(E3M4_SCALE_ATTR, scales.cuda(), persistent=False)
    activations = torch.randn(3, 512, dtype=torch.bfloat16, device="cuda")
    expected_output = torch.nn.functional.linear(activations, expected.cuda())

    actual = E3M4W8A16LinearMethod(torch.bfloat16).apply(linear, activations)

    assert torch.equal(actual, expected_output)


def test_use_block_gemm_gates_the_batched_decode_band(monkeypatch):
    from sglang_omni.kernels import e3m4_w8a16

    monkeypatch.delenv(e3m4_w8a16.E3M4_BLOCK_GEMM_ENV, raising=False)
    monkeypatch.setattr(e3m4_w8a16, "is_sm120", lambda: True)
    monkeypatch.setattr(e3m4_w8a16, "_block_gemm_failure", None)
    assert e3m4_w8a16.use_block_gemm(2, 1024, 1024)
    assert e3m4_w8a16.use_block_gemm(64, 3072, 6144)
    # One row keeps bf16 activations through the fused GEMV; M > 64 and the
    # shapes the cubin cannot tile fall back to the scratch expansion.
    assert not e3m4_w8a16.use_block_gemm(1, 1024, 1024)
    assert not e3m4_w8a16.use_block_gemm(65, 1024, 1024)
    assert not e3m4_w8a16.use_block_gemm(4, 100, 1024)
    assert not e3m4_w8a16.use_block_gemm(4, 1024, 100)
    monkeypatch.setenv(e3m4_w8a16.E3M4_BLOCK_GEMM_ENV, "0")
    assert not e3m4_w8a16.use_block_gemm(4, 1024, 1024)


def test_activation_quantization_matches_a_torch_reference():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    from sglang_omni.kernels.e3m4_w8a16 import quantize_activations_e4m3

    torch.manual_seed(7)
    rows, columns = 5, 512
    activations = (
        torch.randn(rows, columns, device="cuda")
        * torch.logspace(-4, 4, columns, device="cuda")
    ).to(torch.bfloat16)

    codes, scales = quantize_activations_e4m3(activations)

    group_count = columns // 128
    blocks = activations.float().view(rows, group_count, 128)
    reference_scale = (blocks.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-12)
    reference_codes = (blocks / reference_scale).to(torch.float8_e4m3fn)
    assert codes.shape == (8, columns) and scales.shape == (8, group_count)
    assert torch.equal(scales[:rows], reference_scale.squeeze(-1))
    # Rounding agrees everywhere but on rare subnormal ties; one code step is
    # 1/16 of a group's dynamic range, so bound the value error instead.
    mine = codes[:rows].float().view(rows, group_count, 128) * reference_scale
    theirs = reference_codes.float().view(rows, group_count, 128) * reference_scale
    assert ((mine - theirs).norm() / theirs.norm()).item() < 1e-6
    # Padded rows are exact zeros in both outputs.
    assert (codes[rows:].view(torch.uint8) == 0).all()
    assert (scales[rows:] == 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_the_block_gemm_matches_a_reference_on_quantized_operands():
    from sglang_omni.kernels.e3m4_w8a16 import (
        block_gemm,
        quantize_activations_e4m3,
        use_block_gemm,
    )

    codes, scales, expanded = make_quantized_weight(256, 512, 128, seed=61)
    if not use_block_gemm(4, 256, 512):
        pytest.skip("the block GEMM does not cover this device")
    codes, scales, expanded = codes.cuda(), scales.cuda(), expanded.cuda()
    activations = torch.randn(3, 512, dtype=torch.bfloat16, device="cuda")

    actual = block_gemm(activations, codes, scales)

    # Exact value of the operands the kernel is handed: e4m3 activations with
    # their group scales, times the e3m4 codes with their block scales.
    quantized, activation_scale = quantize_activations_e4m3(activations)
    rows, columns = activations.shape
    activation_values = (
        quantized[:rows].float().view(rows, columns // 128, 128)
        * activation_scale[:rows, :, None]
    ).view(rows, columns)
    reference = activation_values.double() @ expanded.double().t()
    relative_error = ((actual.double() - reference).norm() / reference.norm()).item()
    assert relative_error < 5e-3
