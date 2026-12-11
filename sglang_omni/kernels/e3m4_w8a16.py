# SPDX-License-Identifier: Apache-2.0
"""Kernels that read e3m4 block-FP8 weight codes at serving time.

An e3m4 checkpoint (1 sign + 3 exponent + 4 mantissa bits, exponent bias 3)
stores one code byte per weight plus one fp32 multiplier per 128x128 block.
:mod:`sglang_omni.quantization` can expand those codes into compute-dtype
weights while loading, which is the accurate but memory-wide option: the
expanded bf16 copy stays resident for the whole run.

The two kernels here keep the *codes* resident instead, and pay for the decode
where the weight is consumed:

* :func:`dequantize_e3m4_codes_inplace` expands a weight into a shared
  compute-dtype scratch that the following cuBLAS GEMM reads. Weight bytes are
  streamed 1 B (code read) + 2 B (scratch write) + 2 B (GEMM read) per element,
  so this path trades speed for the ~half-of-a-bf16-weight footprint.
* :func:`fused_gemv` decodes in registers for the single-row (M=1) decode
  band, where the GEMM is bandwidth-bound and reading 1 B per weight instead of
  2 B is what makes the layout pay for itself.

The dequant kernel and the GEMV are ported from the user's sglang fork
(``kernels/ops/quantization/e3m4_dequant.py``,
``kernels/jit/csrc/gemm/sm120_fp8_e3m4_gemv_w8a16.cuh``); they depend on
nothing but torch, Triton and the ``sgl_kernel`` headers the sglang wheel
ships, so sglang itself stays unpatched.
"""

from __future__ import annotations

import functools
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from tvm_ffi.module import Module
else:
    pass

logger = logging.getLogger(__name__)

E3M4_W8A16_ENV = "SGLANG_OMNI_TTS_E3M4_W8A16"
E3M4_GEMV_ENV = "SGLANG_OMNI_TTS_E3M4_GEMV"
CSRC_DIR = Path(__file__).resolve().parent / "csrc"
GEMV_KERNEL_SOURCE = CSRC_DIR / "qwen3_tts_e3m4_gemv_w8a16.cuh"
# The fused GEMV is templated on K and indexes four scale blocks per pass.
GEMV_K_MULTIPLE = 512
GEMV_K_RANGE = (512, 32768)
GEMV_N_RANGE = (256, 32768)

_scratch_by_key: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
# Superseded scratch buffers: a captured CUDA graph encodes the base pointer of
# the scratch it was captured against, so growing one must never hand the old
# storage back to the caching allocator. Growth is rare because load-time
# sizing (ensure_dequant_scratch) covers the common case, and each buffer is at
# most one weight, so retaining them is cheaper than reasoning about who still
# points at them.
_retired: list[torch.Tensor] = []
_gemv_failure: str | None = None


def is_truthy(value: object) -> bool:
    """Whether a config or environment value asks for a feature."""
    if isinstance(value, str):
        return value.strip().lower() not in ("", "0", "false", "no", "off", "none")
    else:
        pass
    return bool(value)


def e3m4_w8a16_requested() -> bool:
    """Whether the operator asked for the weight-only e3m4 serving path.

    Read from the environment because the sglang ``ServerArgs`` dataclass the
    stage engine is built from is a pinned dependency: it rejects unknown
    keys, so a sglang-omni-only knob has no field to live in.
    """
    return is_truthy(os.environ.get(E3M4_W8A16_ENV, "0"))


def e3m4_gemv_allowed() -> bool:
    """Whether the fused M=1 GEMV may be used (on unless switched off)."""
    return is_truthy(os.environ.get(E3M4_GEMV_ENV, "1"))


def get_dequant_scratch(
    shape: tuple[int, int], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Contiguous ``shape`` view of ``dtype`` over the per-(device, dtype) scratch.

    One grow-only buffer serves every e3m4 layer: linears run sequentially in
    the forward, so a buffer as large as the widest weight covers them all.
    """
    numel = shape[0] * shape[1]
    key = (device, dtype)
    buffer = _scratch_by_key.get(key)
    if buffer is None or buffer.numel() < numel:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"e3m4 {dtype} dequant scratch is too small "
                f"({0 if buffer is None else buffer.numel()} < {numel}) during CUDA "
                "graph capture; every e3m4 weight must size it at load time "
                "through ensure_dequant_scratch"
            )
        else:
            pass
        if buffer is not None:
            _retired.append(buffer)
        else:
            pass
        buffer = torch.empty(numel, dtype=dtype, device=device)
        _scratch_by_key[key] = buffer
    else:
        pass
    return buffer[:numel].view(shape)


def ensure_dequant_scratch(
    shape: tuple[int, int], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Grow the shared scratch to hold a weight of this shape, and view it."""
    return get_dequant_scratch(shape, dtype, device)


def dequant_scratch_numel() -> int:
    """Total elements held by the live scratch buffers, for logging and tests."""
    return sum(buffer.numel() for buffer in _scratch_by_key.values())


@triton.jit
def dequant_e3m4_kernel(
    w_ptr,
    sc_ptr,
    out_ptr,
    K,
    NKB,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    block_row = pid // NKB
    block_col = pid % NKB
    row = block_row * BM + tl.arange(0, BM)
    column = block_col * BK + tl.arange(0, BK)
    # note (int64): an int32 row * K wraps at 2**31 codes (2 GiB of a single
    # weight), which silently misreads codes and writes past the scratch.
    offsets = row[:, None].to(tl.int64) * K + column[None, :]
    code = tl.load(w_ptr + offsets).to(tl.int32)
    # e3m4 is s eee mmmm with bias 3: subnormals are m/64, normals are the bit
    # pattern (e+124)<<23 | m<<19 read back as fp32.
    exponent = (code >> 4) & 7
    mantissa = code & 15
    subnormal = mantissa.to(tl.float32) * 0.015625
    normal = (((exponent + 124) << 23) | (mantissa << 19)).to(tl.float32, bitcast=True)
    value = tl.where(exponent == 0, subnormal, normal)
    value = tl.where((code & 0x80) != 0, -value, value)
    scale = tl.load(sc_ptr + block_row * NKB + block_col)
    tl.store(out_ptr + offsets, (value * scale).to(out_ptr.dtype.element_ty))


def dequantize_e3m4_codes_inplace(
    weight_codes: torch.Tensor,
    weight_scale: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Write ``out[n, k] = dec34(codes) * weight_scale[n/128, k/128]``.

    ``weight_codes`` is a [N, K] tensor in the float8_e4m3fn container whose
    bytes are e3m4 codes; ``weight_scale`` is [N/128, K/128] fp32 and holds the
    multipliers; ``out`` must be contiguous with the code shape.
    """
    n, k = weight_codes.shape
    if n % 128 or k % 128:
        raise RuntimeError(f"e3m4 dequant needs 128-divisible dims, got {n}x{k}")
    else:
        pass
    block_column_count = k // 128
    codes = (
        weight_codes
        if weight_codes.dtype == torch.uint8
        else weight_codes.view(torch.uint8)
    )
    dequant_e3m4_kernel[(n // 128 * block_column_count,)](
        codes,
        weight_scale.contiguous(),
        out,
        k,
        block_column_count,
        BM=128,
        BK=128,
    )


def is_sm120() -> bool:
    """Whether the current device is SM120 (Blackwell consumer), the only
    architecture the vendored kernel is written and tuned for."""
    from sglang.srt.utils.device import is_sm120_supported

    return bool(is_sm120_supported())


@functools.lru_cache(maxsize=None)
def gemv_module(k: int) -> Module:
    from sglang.kernels.jit.utils import load_jit

    return load_jit(
        "sglang_omni_e3m4_gemv_w8a16",
        str(k),
        cuda_files=[str(GEMV_KERNEL_SOURCE)],
        cuda_wrappers=[("run", f"sglang::Sm120Fp8E3m4GemvW8A16Kernel<{k}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def use_fused_gemv(m: int, n: int, k: int) -> bool:
    """Whether the fused register-decode GEMV covers this GEMM shape."""
    return (
        m == 1
        and e3m4_gemv_allowed()
        and _gemv_failure is None
        and is_sm120()
        and k % GEMV_K_MULTIPLE == 0
        and GEMV_K_RANGE[0] <= k <= GEMV_K_RANGE[1]
        and n % 8 == 0
        and GEMV_N_RANGE[0] <= n <= GEMV_N_RANGE[1]
    )


def fused_gemv(
    activations: torch.Tensor,
    weight_codes: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    """``y[n] = sum_k dec34(w[n, k]) * x[k] * weight_scale[n/128, k/128]``.

    ``activations`` is one [K] bf16 row, ``weight_codes`` is [N, K] e3m4 codes,
    ``weight_scale`` is [N/128, K/128] fp32. Returns [N] bf16, accumulating in
    fp32, so it matches a bf16 GEMM on the dequantized weight up to fp32
    summation order.
    """
    global _gemv_failure  # noqa: PLW0603
    n = weight_codes.shape[0]
    out = torch.empty((n,), dtype=torch.bfloat16, device=activations.device)
    try:
        gemv_module(weight_codes.shape[1]).run(
            activations, weight_codes, weight_scale.contiguous(), out
        )
    except Exception as error:  # noqa: BLE001
        # One JIT build attempt per shape: a missing toolchain or a header
        # mismatch must cost a warning, not the server or a request.
        _gemv_failure = f"{type(error).__name__}: {error}"
        logger.warning(
            "e3m4 fused GEMV is unavailable (%s); expanding into the dequant "
            "scratch instead",
            _gemv_failure,
        )
        raise
    return out


def gemv_probe() -> str:
    """Compile and run one fused GEMV so the cost surfaces at load time.

    Returns a short status string for the launch log.
    """
    global _gemv_failure  # noqa: PLW0603
    if not e3m4_gemv_allowed():
        return f"disabled by {E3M4_GEMV_ENV}=0"
    else:
        pass
    if not is_sm120():
        return "skipped: the kernel targets SM120 only"
    else:
        pass
    if _gemv_failure is not None:
        return f"unavailable: {_gemv_failure}"
    else:
        pass
    n, k = 256, GEMV_K_MULTIPLE
    device = torch.cuda.current_device()
    codes = (
        torch.randint(0, 32, (n, k), dtype=torch.int32, device="cpu")
        .to(torch.uint8)
        .view(torch.float8_e4m3fn)
        .to(device)
    )
    scale = torch.full((n // 128, k // 128), 0.01, dtype=torch.float32, device=device)
    activations = torch.ones((k,), dtype=torch.bfloat16, device=device)
    try:
        fused_gemv(activations, codes, scale)
    except Exception:  # noqa: BLE001, PERF203
        return f"unavailable: {_gemv_failure}"
    return f"compiled for K={GEMV_K_MULTIPLE} and reused across shapes"


E3M4_BLOCK_GEMM_ENV = "SGLANG_OMNI_TTS_E3M4_BLOCK_GEMM"
BLOCK_GEMM_SOURCE = CSRC_DIR / "qwen3_tts_e3m4_gemm.cuh"
# The embedded cubin serves the decode band with a 16x32 tile (2 <= M <= 64);
# its 128x128 prefill tile needs a grid of hundreds of CTAs, which a TTS decode
# never builds. run() asserts N % 64 == 0 and K % 128 == 0.
BLOCK_GEMM_MAX_M = 64
BLOCK_GEMM_ROW_PAD = 4
ACTIVATION_GROUP = 128
# Largest finite e4m3 code, so a group's amax maps onto the top of the range.
E4M3_LIMIT = 448.0
_block_gemm_failure: str | None = None


def block_gemm_requested() -> bool:
    """Whether the block-FP8 GEMM may serve the batched decode band.

    Defaults on inside :data:`E3M4_W8A16_ENV`: it is what keeps that path from
    paying a per-step weight expansion. It quantizes *activations* to e4m3 per
    (row, 128-column group), which the weight-only GEMV does not, so it stays a
    separate switch and the single-stream band keeps its bf16 activations.
    """
    return is_truthy(os.environ.get(E3M4_BLOCK_GEMM_ENV, "1"))


@triton.jit
def quantize_e4m3_groups_kernel(
    x_ptr,
    codes_ptr,
    scale_ptr,
    row_count,
    group_count,
    GROUP: tl.constexpr,
):
    # One program per (row, group); the padded buffer's row length equals the
    # real one, so pid * GROUP is the element offset in both x and codes.
    pid = tl.program_id(0)
    row = pid // group_count
    columns = tl.arange(0, GROUP)
    if row >= row_count:
        # Padded rows get exact zeros in both outputs; the epilogue multiplies
        # them out of the result and the tile stays in bounds.
        tl.store(
            codes_ptr + pid * GROUP + columns,
            tl.zeros((GROUP,), dtype=tl.float32).to(tl.float8e4nv),
        )
        tl.store(scale_ptr + pid, 0.0)
    else:
        values = tl.load(x_ptr + pid * GROUP + columns).to(tl.float32)
        amax = tl.max(tl.abs(values), axis=0)
        scale = tl.maximum(amax / 448.0, 1e-12)
        quantized = (values / scale).to(tl.float8e4nv)
        tl.store(codes_ptr + pid * GROUP + columns, quantized)
        tl.store(scale_ptr + pid, scale)


def quantize_activations_e4m3(
    activations_2d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric e4m3 quantization per (row, 128 columns) with fp32 scales.

    Returns codes padded to a multiple of :data:`BLOCK_GEMM_BLOCK_ROW_PAD` rows
    and the matching [padded rows, K/128] scales, the layout the block GEMM
    indexes row-major.
    """
    rows, columns = activations_2d.shape
    if columns % ACTIVATION_GROUP:
        raise RuntimeError(
            f"e3m4 block GEMM needs K divisible by {ACTIVATION_GROUP}, got {columns}"
        )
    else:
        pass
    padded_rows = (
        (rows + BLOCK_GEMM_ROW_PAD - 1) // BLOCK_GEMM_ROW_PAD * BLOCK_GEMM_ROW_PAD
    )
    group_count = columns // ACTIVATION_GROUP
    codes = torch.empty(
        (padded_rows, columns),
        dtype=torch.float8_e4m3fn,
        device=activations_2d.device,
    )
    scales = torch.empty(
        (padded_rows, group_count),
        dtype=torch.float32,
        device=activations_2d.device,
    )
    quantize_e4m3_groups_kernel[(padded_rows * group_count,)](
        activations_2d,
        codes,
        scales,
        rows,
        group_count,
        GROUP=ACTIVATION_GROUP,
    )
    return codes, scales


@functools.lru_cache(maxsize=None)
def block_gemm_module() -> Module:
    from sglang.kernels.jit.utils import load_jit

    return load_jit(
        "sglang_omni_e3m4_block_gemm",
        cuda_files=[str(BLOCK_GEMM_SOURCE)],
        cuda_wrappers=[("run", "sglang::Sm120Fp8E3m4Gemm::run")],
        extra_cuda_cflags=["-O3"],
    )


def use_block_gemm(m: int, n: int, k: int) -> bool:
    """Whether the block-FP8 GEMM covers this GEMM shape."""
    return (
        2 <= m <= BLOCK_GEMM_MAX_M
        and block_gemm_requested()
        and _block_gemm_failure is None
        and is_sm120()
        and k % ACTIVATION_GROUP == 0
        and n % 64 == 0
    )


def block_gemm(
    activations_2d: torch.Tensor,
    weight_codes: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    """``out[m, n] = sum_k q(x[m, :]) * dec34(w)`` with block-128 scales.

    Activations go through :func:`quantize_activations_e4m3`; weights stay as
    e3m4 codes read by the kernel itself, so no bf16 copy is materialized.
    Returns [rows, N] bf16.
    """
    global _block_gemm_failure  # noqa: PLW0603
    rows, columns = activations_2d.shape
    out_rows = weight_codes.shape[0]
    codes, scales = quantize_activations_e4m3(activations_2d)
    out = torch.empty(
        (codes.shape[0], out_rows), dtype=torch.bfloat16, device=activations_2d.device
    )
    try:
        block_gemm_module().run(
            codes, weight_codes, scales, weight_scale.contiguous(), out
        )
    except Exception as error:  # noqa: BLE001
        # As with the GEMV: one build or launch failure costs a warning and the
        # expansion path, never a request.
        _block_gemm_failure = f"{type(error).__name__}: {error}"
        logger.warning(
            "e3m4 block GEMM is unavailable (%s); expanding into the dequant "
            "scratch instead",
            _block_gemm_failure,
        )
        raise
    else:
        pass
    return out[:rows]


def block_gemm_probe() -> str:
    """Compile and run one block GEMM so the cost surfaces at load time.

    Returns a short status string for the launch log.
    """
    global _block_gemm_failure  # noqa: PLW0603
    if not block_gemm_requested():
        return f"disabled by {E3M4_BLOCK_GEMM_ENV}=0"
    else:
        pass
    if not is_sm120():
        return "skipped: the kernel targets SM120 only"
    else:
        pass
    if _block_gemm_failure is not None:
        return f"unavailable: {_block_gemm_failure}"
    else:
        pass
    rows, out_rows, columns = 4, 256, 512
    device = torch.cuda.current_device()
    activations = torch.randn(rows, columns, dtype=torch.bfloat16, device=device)
    codes = torch.zeros(
        out_rows, columns, dtype=torch.float8_e4m3fn, device=device
    ).view(torch.uint8)
    scale = torch.ones(
        out_rows // 128, columns // 128, dtype=torch.float32, device=device
    )
    try:
        block_gemm(activations, codes, scale)
    except Exception:  # noqa: BLE001, PERF203
        return f"unavailable: {_block_gemm_failure}"
    else:
        pass
    return f"compiled for the 2..{BLOCK_GEMM_MAX_M} row band and reused across shapes"
