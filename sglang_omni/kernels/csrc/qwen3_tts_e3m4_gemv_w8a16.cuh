// SPDX-License-Identifier: Apache-2.0
// Ported from sglang-fork-dev python/sglang/kernels/jit/csrc/gemm/
// sm120_fp8_e3m4_gemv_w8a16.cuh (fork commit f627fb4fa1 and the fixes on top
// of it). Only the include of sgl_kernel headers and the tvm-ffi tensor view
// are borrowed from sglang; the decode and the accumulation are self-contained,
// so the file builds against the sgl_kernel headers the sglang wheel ships.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace sglang {

// M=1 decode GEMV for e3m4 weight codes with 128x128 block scales and BF16
// activations (W8A16):  y[n] = sum_k dec34(w[n,k]) * x[k] * w_s[n/128, k/128]
// Same warp layout as sm120_fp8_e3m4_gemv_kernel (one warp per output row,
// uint4 streaming over weight codes); the activation side reads bf16 instead
// of e4m3 codes and carries no per-group scale, so the dequantized weight
// meets full-precision activations and the output matches a bf16 GEMM up to
// fp32 accumulation order.

__device__ __forceinline__ float dec34_w8a16(uint32_t b) {  // fp8 e3m4: s eee mmmm, bias 3
  uint32_t e = (b >> 4) & 7u, m = b & 15u;
  float v = __uint_as_float(((e + 124u) << 23) | (m << 19));
  float den = static_cast<float>(m) * 0.015625f;
  v = (e == 0) ? den : v;
  return (b & 0x80u) ? -v : v;
}

template <int K>
__global__ void __launch_bounds__(256) sm120_fp8_e3m4_gemv_w8a16_kernel(
    bf16_t* __restrict__ out,
    const bf16_t* __restrict__ x,   // [K] bf16 activations
    const uint8_t* __restrict__ w,  // [N,K] e3m4 codes
    const float* __restrict__ w_s,  // [N/128, K/128]
    int N) {
  constexpr int kBlk = K / 128;
  static_assert(K % 512 == 0, "K must be a multiple of 512 (4 scale blocks per pass)");
  const int lane = threadIdx.x & 31;
  const int sub = lane >> 3;  // which 128-block (of the 4) this lane covers
  const int n = blockIdx.y * 8 + (threadIdx.x >> 5);
  if (n >= N) return;
  const uint8_t* pw = w + static_cast<size_t>(n) * K;
  float acc = 0.f;
  uint4 cur = *reinterpret_cast<const uint4*>(pw + (lane << 4));
  // 16 bf16 activations = 32 B per lane per pass: two uint4 loads.
  uint4 xlo = *reinterpret_cast<const uint4*>(x + (lane << 4));
  uint4 xhi = *reinterpret_cast<const uint4*>(x + (lane << 4) + 8);
#pragma unroll 2
  for (int kb = 0; kb < kBlk; kb += 4) {
    uint4 nxt;
    if (kb + 4 < kBlk)
      nxt = *reinterpret_cast<const uint4*>(pw + ((kb + 4) << 7) + (lane << 4));
    else
      nxt = cur;
    const uint32_t wb[4] = {cur.x, cur.y, cur.z, cur.w};
    const uint32_t xv[8] = {xlo.x, xlo.y, xlo.z, xlo.w, xhi.x, xhi.y, xhi.z, xhi.w};
    float xa[16];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv[q]));
      xa[q * 2 + 0] = f.x;
      xa[q * 2 + 1] = f.y;
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv[q + 4]));
      xa[8 + q * 2 + 0] = f.x;
      xa[8 + q * 2 + 1] = f.y;
    }
    float d0 = 0.f, d1 = 0.f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      d0 = fmaf(dec34_w8a16(wb[q] & 255u), xa[q * 4 + 0], d0);
      d1 = fmaf(dec34_w8a16((wb[q] >> 8) & 255u), xa[q * 4 + 1], d1);
      d0 = fmaf(dec34_w8a16((wb[q] >> 16) & 255u), xa[q * 4 + 2], d0);
      d1 = fmaf(dec34_w8a16(wb[q] >> 24), xa[q * 4 + 3], d1);
    }
    const int kbs = kb + sub;
    const float s = __ldg(w_s + static_cast<size_t>(n >> 7) * kBlk + kbs);
    acc = fmaf(d0 + d1, s, acc);
    cur = nxt;
    if (kb + 4 < kBlk) {
      xlo = *reinterpret_cast<const uint4*>(x + ((kb + 4) << 7) + (lane << 4));
      xhi = *reinterpret_cast<const uint4*>(x + ((kb + 4) << 7) + (lane << 4) + 8);
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1)
    acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (lane == 0) out[n] = static_cast<bf16_t>(acc);
}

template <int K>
struct Sm120Fp8E3m4GemvW8A16Kernel {
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView w_s,
      const tvm::ffi::TensorView out) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    const int N = static_cast<int>(w.shape()[0]);
    constexpr int kBlk = K / 128;
    TensorMatcher({K}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({N, K}).verify(w);
    TensorMatcher({N >> 7, kBlk}).with_dtype<fp32_t>().with_device(device).verify(w_s);
    dim3 grid(1, (N + 7) / 8, 1);
    LaunchKernel(grid, 256, device.unwrap())(
        sm120_fp8_e3m4_gemv_w8a16_kernel<K>,
        static_cast<bf16_t*>(out.data_ptr()),
        static_cast<const bf16_t*>(x.data_ptr()),
        static_cast<const uint8_t*>(w.data_ptr()),
        static_cast<const float*>(w_s.data_ptr()),
        N);
  }
};

}  // namespace sglang
