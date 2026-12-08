#pragma once

#include "quants.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cmath>
#include <cfloat>

// ============================================================================
// Core CUDA kernels for Qwen4-35B-A3B (qwen4exp) — Decode + Batched Prefill
// ============================================================================

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// Grouped RMSNorm (supports batched B tokens: grid = B * n_groups, w has n_groups * D or D if shared_w=1)
__global__ void rms_norm_kernel(const float* x, const float* __restrict__ w,
                                float* y, int D, float eps, int shared_w, int n_groups = 4) {
    int idx = blockIdx.x;
    int g = shared_w ? 0 : (idx % n_groups);
    const float* xg = x + (size_t)idx * D;
    const float* wg = w + (size_t)g * D;
    float* yg = y + (size_t)idx * D;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = xg[i];
        ss += v * v;
    }
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        ss = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        ss = warp_reduce_sum(ss);
        if (lane == 0) smem[0] = rsqrtf(ss / (float)D + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        yg[i] = xg[i] * inv * wg[i];
    }
}

// Fused RMSNorm + Q8_1 quantization (eliminates 80 quantize_q8_1 launches + 80 d_xn global reads per round!)
__global__ void rms_norm_q8_1_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                     float* __restrict__ y, block_q8_1* __restrict__ yq,
                                     int D, float eps, int n_groups = 4) {
    int idx = blockIdx.x;
    int g = idx % n_groups;
    const float* xg = x + (size_t)idx * D;
    const float* wg = w + (size_t)g * D;
    float* yg = y + (size_t)idx * D;

    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int nb   = D >> 5;

    float ss = 0.0f;
    for (int j = wid; j < nb; j += 8) {
        float v = xg[(j << 5) + lane];
        ss += v * v;
    }
    __shared__ float smem[8];
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        ss = (lane < 8) ? smem[lane] : 0.0f;
        ss = warp_reduce_sum(ss);
        if (lane == 0) smem[0] = rsqrtf(ss / (float)D + eps);
    }
    __syncthreads();
    float inv = smem[0];

    for (int j = wid; j < nb; j += 8) {
        int col = (j << 5) + lane;
        float v = xg[col] * inv * wg[col];
        yg[col] = v;

        float amax = warp_allreduce_max(fabsf(v));
        float d = amax / 127.0f;
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(v * id)));
        int blk = idx * nb + j;
        yq[blk].qs[lane] = (int8_t)q;
        int sum_q = warp_allreduce_sum_i32(q);
        if (lane == 0) {
            yq[blk].d = __float2half(d);
            yq[blk].s = __float2half(d * (float)sum_q);
        }
    }
}

// Fused split_lo_inject + SiLU + Q8_1 quantization (Grid = B, Block = 256 -> eliminates 80 launches + d_lo roundtrip!)
__global__ void split_lo_inject_q8_1_kernel(const float* __restrict__ lo_inject, block_q8_1* __restrict__ lo_q8_1,
                                            float* __restrict__ inject_out, int B, int hc_lr, int hc) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid  = threadIdx.x; // 0..255 (hc_lr == 256)
    int wid  = tid >> 5;
    int lane = tid & 31;
    int stride = hc_lr + hc;
    const float* src = lo_inject + (size_t)b * stride;

    if (tid < hc) inject_out[(size_t)b * hc + tid] = src[hc_lr + tid];

    if (tid < hc_lr) {
        float v = silu_f(src[tid]);
        float amax = warp_allreduce_max(fabsf(v));
        float d = amax / 127.0f;
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(v * id)));
        int blk = b * (hc_lr >> 5) + wid;
        lo_q8_1[blk].qs[lane] = (int8_t)q;
        int sum_q = warp_allreduce_sum_i32(q);
        if (lane == 0) {
            lo_q8_1[blk].d = __float2half(d);
            lo_q8_1[blk].s = __float2half(d * (float)sum_q);
        }
    }
}

// Fused HC Collapse + Q8_1 quantization (Grid = dim3(D / 256, B), Block = 256 -> eliminates 80 d_cur quantizes!)
__global__ void hc_collapse_q8_1_kernel(const float* __restrict__ xn, const float* __restrict__ gate,
                                        float* __restrict__ mixed, block_q8_1* __restrict__ mixed_q8_1,
                                        int B, int D, int hc) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int b = blockIdx.y;
    if (i >= D || b >= B) return;
    const float* xnb = xn + (size_t)b * hc * D;
    const float* gb  = gate + (size_t)b * hc * D;
    float acc = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int idx = c * D + i;
        acc += xnb[idx] * sigmoid_f(gb[idx]);
    }
    float v = acc * (1.0f / (float)hc);
    mixed[(size_t)b * D + i] = v;

    int lane = threadIdx.x & 31;
    int blk  = b * (D >> 5) + (i >> 5);
    float amax = warp_allreduce_max(fabsf(v));
    float d = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(v * id)));
    mixed_q8_1[blk].qs[lane] = (int8_t)q;
    int sum_q = warp_allreduce_sum_i32(q);
    if (lane == 0) {
        mixed_q8_1[blk].d = __float2half(d);
        mixed_q8_1[blk].s = __float2half(d * (float)sum_q);
    }
}

// Init res_hc[B, hc, D] from token embeddings[B, D]
__global__ void repeat_streams_batched_kernel(const float* __restrict__ emb, float* __restrict__ res_hc,
                                              int B, int D, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (i >= D || b >= B) return;
    float v = emb[(size_t)b * D + i];
    float* dst = res_hc + (size_t)b * hc * D;
    for (int c = 0; c < hc; ++c) dst[c * D + i] = v;
}

__global__ void silu_inplace_kernel(float* __restrict__ x, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) x[i] = silu_f(x[i]);
}

// Batched SiLU on first hc_lr elements of each row of stride row_stride (e.g., 256 of 260)
__global__ void silu_strided_kernel(float* __restrict__ x, int B, int active_cols, int row_stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (i < active_cols && b < B) {
        float& v = x[(size_t)b * row_stride + i];
        v = silu_f(v);
    }
}

// Extract/pack lo[B, 256] from lo_inject[B, 260] and inject[B, 4]
__global__ void split_lo_inject_kernel(const float* __restrict__ lo_inject, float* __restrict__ lo_out,
                                       float* __restrict__ inject_out, int B, int hc_lr, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    int stride = hc_lr + hc;
    if (b >= B || i >= stride) return;
    float v = lo_inject[(size_t)b * stride + i];
    if (i < hc_lr) lo_out[(size_t)b * hc_lr + i] = silu_f(v);
    else inject_out[(size_t)b * hc + (i - hc_lr)] = v;
}

__global__ void swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                              float* __restrict__ out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = silu_f(gate[i]) * up[i];
}

// Batched HC Mix collapse: mixed[b, i] = mean_c(xn[b, c, i] * sigmoid(gate[b, c, i]))
__global__ void hc_collapse_batched_kernel(const float* __restrict__ xn, const float* __restrict__ gate,
                                           float* __restrict__ mixed, int B, int D, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (i >= D || b >= B) return;
    const float* xnb = xn + (size_t)b * hc * D;
    const float* gb  = gate + (size_t)b * hc * D;
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) {
        int idx = c * D + i;
        acc += xnb[idx] * sigmoid_f(gb[idx]);
    }
    mixed[(size_t)b * D + i] = acc / (float)hc;
}

// Ultra-light HC collapse: reads 1-byte FP8 xn (scale=1/8, 2x less BW than FP16!) + FP16 gate!
__global__ void hc_collapse_batched_fp8_f16_kernel(const __nv_fp8_e4m3* __restrict__ xn_fp8, const __half* __restrict__ gate,
                                                   float* __restrict__ mixed, __nv_fp8_e4m3* __restrict__ out_fp8,
                                                   int B, int D, int hc) {
    int i2 = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    int D2 = D >> 1;
    if (i2 >= D2 || b >= B) return;
    const uint16_t* xnb2 = reinterpret_cast<const uint16_t*>(xn_fp8 + (size_t)b * hc * D);
    const __half2*  gb2  = reinterpret_cast<const __half2*>(gate + (size_t)b * hc * D);
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < hc) {
            int idx = c * D2 + i2;
            uint16_t pk = xnb2[idx];
            __nv_fp8_e4m3 f0, f1;
            f0.__x = (uint8_t)(pk & 0xFFu);
            f1.__x = (uint8_t)(pk >> 8);
            float2 gv = __half22float2(gb2[idx]);
            acc0 += (float)f0 / (1.0f + __expf(-gv.x));
            acc1 += (float)f1 / (1.0f + __expf(-gv.y));
        }
    }
    float inv_scale = 1.0f / (8.0f * (float)hc);
    float r0 = acc0 * inv_scale, r1 = acc1 * inv_scale;
    if (mixed) reinterpret_cast<float2*>(mixed + (size_t)b * D)[i2] = make_float2(r0, r1);
    if (out_fp8) {
        __nv_fp8_e4m3 o0(r0 * 8.0f), o1(r1 * 8.0f);
        reinterpret_cast<uint16_t*>(out_fp8 + (size_t)b * D)[i2] = (uint16_t)o0.__x | ((uint16_t)o1.__x << 8);
    }
}

// 1-pass SwiGLU FP16 -> FP8_E4M3 (scale=1/4, range [-112, 112]) for Shared Expert (eliminates 640 quant launches!)
__global__ void swiglu_f16_to_fp8_kernel(const __half* __restrict__ g, const __half* __restrict__ u,
                                         __nv_fp8_e4m3* __restrict__ out, size_t n) {
    size_t i2 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n2 = n >> 1;
    if (i2 >= n2) return;
    float2 gv = __half22float2(reinterpret_cast<const __half2*>(g)[i2]);
    float2 uv = __half22float2(reinterpret_cast<const __half2*>(u)[i2]);
    float r0 = (gv.x / (1.0f + __expf(-gv.x))) * uv.x;
    float r1 = (gv.y / (1.0f + __expf(-gv.y))) * uv.y;
    __nv_fp8_e4m3 f0(r0 * 4.0f), f1(r1 * 4.0f);
    reinterpret_cast<uint16_t*>(out)[i2] = (uint16_t)f0.__x | ((uint16_t)f1.__x << 8);
}

// Fused HC collapse: writes FP8 d_X_fp8 (scale=1/8) directly + optional FP32 mixed (nullptr skips 129 MB write in GDN!)
__global__ void hc_collapse_batched_f16_fp8_kernel(const __half* __restrict__ xn, const __half* __restrict__ gate,
                                                   float* __restrict__ mixed, __nv_fp8_e4m3* __restrict__ out_fp8,
                                                   int B, int D, int hc) {
    int i2 = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    int D2 = D >> 1;
    if (i2 >= D2 || b >= B) return;
    const __half2* xnb2 = reinterpret_cast<const __half2*>(xn + (size_t)b * hc * D);
    const __half2* gb2  = reinterpret_cast<const __half2*>(gate + (size_t)b * hc * D);
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < hc) {
            int idx = c * D2 + i2;
            float2 xv = __half22float2(xnb2[idx]);
            float2 gv = __half22float2(gb2[idx]);
            acc0 += xv.x / (1.0f + __expf(-gv.x));
            acc1 += xv.y / (1.0f + __expf(-gv.y));
        }
    }
    float inv_hc = 1.0f / (float)hc;
    float r0 = acc0 * inv_hc, r1 = acc1 * inv_hc;
    if (mixed) reinterpret_cast<float2*>(mixed + (size_t)b * D)[i2] = make_float2(r0, r1);
    if (out_fp8) {
        __nv_fp8_e4m3 f0(r0 * 8.0f), f1(r1 * 8.0f);
        reinterpret_cast<uint16_t*>(out_fp8 + (size_t)b * D)[i2] = (uint16_t)f0.__x | ((uint16_t)f1.__x << 8);
    }
}

__global__ void hc_collapse_batched_f16_kernel(const __half* __restrict__ xn, const __half* __restrict__ gate,
                                               float* __restrict__ mixed, int B, int D, int hc) {
    int i2 = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    int D2 = D >> 1;
    if (i2 >= D2 || b >= B) return;
    const __half2* xnb2 = reinterpret_cast<const __half2*>(xn + (size_t)b * hc * D);
    const __half2* gb2  = reinterpret_cast<const __half2*>(gate + (size_t)b * hc * D);
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < hc) {
            int idx = c * D2 + i2;
            float2 xv = __half22float2(xnb2[idx]);
            float2 gv = __half22float2(gb2[idx]);
            acc0 += xv.x / (1.0f + __expf(-gv.x));
            acc1 += xv.y / (1.0f + __expf(-gv.y));
        }
    }
    float inv_hc = 1.0f / (float)hc;
    reinterpret_cast<float2*>(mixed + (size_t)b * D)[i2] = make_float2(acc0 * inv_hc, acc1 * inv_hc);
}

// Batched HC Combine: res_hc[b, c, i] += block_out[b, i] * (2 * sigmoid(inject[b, c]))
__global__ void hc_combine_batched_kernel(float* __restrict__ res_hc, const float* __restrict__ block_out,
                                          const float* __restrict__ inject, int B, int D, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (i >= D || b >= B) return;
    float bv = block_out[(size_t)b * D + i];
    float* rh = res_hc + (size_t)b * hc * D;
    const float* inj = inject + (size_t)b * hc;
    for (int c = 0; c < hc; ++c) {
        rh[c * D + i] += bv * (2.0f * sigmoid_f(inj[c]));
    }
}

__global__ void hc_combine_batched_f16_kernel(float* __restrict__ res_hc, const __half* __restrict__ block_out,
                                              const float* __restrict__ inject, int B, int D, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (i >= D || b >= B) return;
    float bv = __half2float(block_out[(size_t)b * D + i]);
    float* rh = res_hc + (size_t)b * hc * D;
    const float* inj = inject + (size_t)b * hc;
    for (int c = 0; c < hc; ++c) {
        rh[c * D + i] += bv * (2.0f * sigmoid_f(inj[c]));
    }
}

// Vectorized __half2 / __nv_bfloat162 HC combine (2x memory throughput!)
__global__ void hc_combine_batched_bf16_f16_kernel(__nv_bfloat16* __restrict__ res_hc, const __half* __restrict__ block_out,
                                                   const float* __restrict__ inject, int B, int D, int hc) {
    int i2 = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    int D2 = D >> 1;
    if (i2 >= D2 || b >= B) return;
    float2 bv = __half22float2(reinterpret_cast<const __half2*>(block_out + (size_t)b * D)[i2]);
    __nv_bfloat162* rh2 = reinterpret_cast<__nv_bfloat162*>(res_hc + (size_t)b * hc * D);
    const float* inj = inject + (size_t)b * hc;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < hc) {
            float g = 2.0f * (1.0f / (1.0f + __expf(-inj[c])));
            float2 v = __bfloat1622float2(rh2[c * D2 + i2]);
            v.x += bv.x * g;
            v.y += bv.y * g;
            rh2[c * D2 + i2] = __float22bfloat162_rn(v);
        }
    }
}

__global__ void hc_combine_batched_bf16_f32_kernel(__nv_bfloat16* __restrict__ res_hc, const float* __restrict__ block_out,
                                                   const float* __restrict__ inject, int B, int D, int hc) {
    int i2 = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    int D2 = D >> 1;
    if (i2 >= D2 || b >= B) return;
    float2 bv = reinterpret_cast<const float2*>(block_out + (size_t)b * D)[i2];
    __nv_bfloat162* rh2 = reinterpret_cast<__nv_bfloat162*>(res_hc + (size_t)b * hc * D);
    const float* inj = inject + (size_t)b * hc;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < hc) {
            float g = 2.0f * (1.0f / (1.0f + __expf(-inj[c])));
            float2 v = __bfloat1622float2(rh2[c * D2 + i2]);
            v.x += bv.x * g;
            v.y += bv.y * g;
            rh2[c * D2 + i2] = __float22bfloat162_rn(v);
        }
    }
}

__global__ void expand_emb_bf16_to_hc_kernel(const __nv_bfloat16* __restrict__ emb, __nv_bfloat16* __restrict__ res_hc,
                                             int N, int D, int hc) {
    int i2 = blockIdx.x * blockDim.x + threadIdx.x;
    int t  = blockIdx.y;
    int D2 = D >> 1;
    if (i2 >= D2 || t >= N) return;
    __nv_bfloat162 v = reinterpret_cast<const __nv_bfloat162*>(emb + (size_t)t * D)[i2];
    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(res_hc + (size_t)t * hc * D);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < hc) dst[c * D2 + i2] = v;
    }
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ x, float* __restrict__ y, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __bfloat162float(x[i]);
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ x, __nv_bfloat16* __restrict__ y, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16(x[i]);
}

// ============================================================================
// PLE (Per-Layer N-gram Embedding) kernels — Batched
// ============================================================================

__global__ void ple_gate_value_batched_kernel(const float* __restrict__ key, const float* __restrict__ query,
                                              const float* __restrict__ value, float* __restrict__ gated,
                                              int B, int hc, int D) {
    int idx = blockIdx.x; // 0 .. B*hc - 1
    int b = idx / hc;
    const float* kc = key   + (size_t)idx * D;
    const float* qc = query + (size_t)idx * D;
    const float* vb = value + (size_t)b * D;
    float* gc       = gated + (size_t)idx * D;

    float dot = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) dot += kc[i] * qc[i];
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    dot = warp_reduce_sum(dot);
    if (lane == 0) smem[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        dot = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            float s = dot * rsqrtf((float)D);
            float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
            float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            smem[0] = sigmoid_f(sgn * mag);
        }
    }
    __syncthreads();
    float gate = smem[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        gc[i] = vb[i] * gate;
    }
}

// Batched PLE dilated causal conv1d (processes B tokens sequentially per channel in registers!)
// Optional snap0/snap1 save conv_hist after b=0 and b=1 for zero-replay speculative rollback.
__global__ void ple_conv_residual_batched_kernel(
    float* __restrict__ res_hc,       // [B, hc_dim]
    const float* __restrict__ gated,  // [B, hc_dim]
    const float* __restrict__ normed, // [B, hc_dim]
    float* __restrict__ conv_hist,    // [9, hc_dim]
    const uint16_t* __restrict__ w_conv1d_f16,
    int B, int hc_dim, int kern, int dil,
    float* __restrict__ snap_base = nullptr,
    size_t snap_stride = 0,
    int n_snaps = 0)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    (void)kern; (void)dil;

    float w0 = fp16_to_f32(w_conv1d_f16[c * 4 + 0]);
    float w1 = fp16_to_f32(w_conv1d_f16[c * 4 + 1]);
    float w2 = fp16_to_f32(w_conv1d_f16[c * 4 + 2]);
    float w3 = fp16_to_f32(w_conv1d_f16[c * 4 + 3]);

    float h[9];
    #pragma unroll
    for (int t = 0; t < 9; ++t) h[t] = conv_hist[t * hc_dim + c];

    for (int b = 0; b < B; ++b) {
        size_t off = (size_t)b * hc_dim + c;
        float x_cur = normed[off];
        float acc = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * x_cur;
        #pragma unroll
        for (int t = 0; t < 8; ++t) h[t] = h[t + 1];
        h[8] = x_cur;
        res_hc[off] += gated[off] + silu_f(acc);

        if (snap_base && b < n_snaps) {
            float* s_dst = snap_base + (size_t)b * snap_stride;
            #pragma unroll
            for (int t = 0; t < 9; ++t) s_dst[t * hc_dim + c] = h[t];
        }
    }

    #pragma unroll
    for (int t = 0; t < 9; ++t) conv_hist[t * hc_dim + c] = h[t];
}

// ============================================================================
// Gated DeltaNet — Batched Conv1d + State-in-Registers Chunked Recurrence
// ============================================================================

__global__ void ssm_conv1d_silu_batched_kernel(
    const float* __restrict__ qkvz,   // [B, 12288] (first 8192 is qkv)
    float* __restrict__ conv_state,   // [3, 8192]
    const float* __restrict__ w_conv, // [8192, 4]
    float* __restrict__ qkv_out,      // [B, 8192]
    int B, int C,
    float* __restrict__ snap_base = nullptr,
    size_t snap_stride = 0,
    int n_snaps = 0)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s0 = conv_state[0 * C + c];
    float s1 = conv_state[1 * C + c];
    float s2 = conv_state[2 * C + c];
    const float* wc = w_conv + c * 4;
    float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];

    for (int b = 0; b < B; ++b) {
        float x = qkvz[(size_t)b * 12288 + c];
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        s0 = s1; s1 = s2; s2 = x;
        qkv_out[(size_t)b * C + c] = silu_f(y);

        if (snap_base && b < n_snaps) {
            float* s_dst = snap_base + (size_t)b * snap_stride;
            s_dst[0 * C + c] = s0; s_dst[1 * C + c] = s1; s_dst[2 * C + c] = s2;
        }
    }

    conv_state[0 * C + c] = s0;
    conv_state[1 * C + c] = s1;
    conv_state[2 * C + c] = s2;
}

__global__ void ssm_conv1d_silu_batched_f16_kernel(
    const __half* __restrict__ qkvz,  // [B, 12288] FP16
    float* __restrict__ conv_state,   // [3, 8192]
    const float* __restrict__ w_conv, // [8192, 4]
    float* __restrict__ qkv_out,      // [B, 8192]
    int B, int C)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s0 = conv_state[0 * C + c];
    float s1 = conv_state[1 * C + c];
    float s2 = conv_state[2 * C + c];
    const float* wc = w_conv + c * 4;
    float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    for (int b = 0; b < B; ++b) {
        float x = __half2float(qkvz[(size_t)b * 12288 + c]);
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        s0 = s1; s1 = s2; s2 = x;
        qkv_out[(size_t)b * C + c] = silu_f(y);
    }
    conv_state[0 * C + c] = s0;
    conv_state[1 * C + c] = s1;
    conv_state[2 * C + c] = s2;
}

__global__ void ssm_conv1d_silu_batched_f16_to_f16_kernel(
    const __half* __restrict__ qkvz,  // [B, 12288] FP16
    float* __restrict__ conv_state,   // [3, 8192]
    const float* __restrict__ w_conv, // [8192, 4]
    __half* __restrict__ qkv_out,     // [B, 8192] FP16 (2x less BW, L2-hot!)
    int B, int C)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s0 = conv_state[0 * C + c];
    float s1 = conv_state[1 * C + c];
    float s2 = conv_state[2 * C + c];
    const float* wc = w_conv + c * 4;
    float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    for (int b = 0; b < B; ++b) {
        float x = __half2float(qkvz[(size_t)b * 12288 + c]);
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        s0 = s1; s1 = s2; s2 = x;
        qkv_out[(size_t)b * C + c] = __float2half(y / (1.0f + __expf(-y)));
    }
    conv_state[0 * C + c] = s0;
    conv_state[1 * C + c] = s1;
    conv_state[2 * C + c] = s2;
}

// Processes B tokens of Gated DeltaNet for all 32 V-heads (32 blocks x 512 threads = 4 threads/col).
// Each thread holds 32 floats of S[128, 128] in 100% PURE REGISTERS (0 bytes stack frame, 4x faster prefill & decode!).
template<typename OutT = float>
__global__ void gated_delta_net_batched_kernel(
    const float* __restrict__ qkv_all,  // [B, 8192]
    const float* __restrict__ qkvz_all, // [B, 12288] (z is at +8192)
    const float* __restrict__ ba_all,   // [B, 64]
    const float* __restrict__ ssm_dt,   // [32]
    const float* __restrict__ ssm_a,    // [32]
    const float* __restrict__ ssm_norm, // [128]
    float* __restrict__ S_all,          // [32, 128, 128]
    OutT* __restrict__ out_all,         // [B, 4096] (float or __half)
    int B, float eps,
    __half* __restrict__ S_snap_base = nullptr,
    size_t S_snap_stride = 0,
    int n_snaps = 0)
{
    int hv  = blockIdx.x;       // 0..31
    int hk  = hv & 15;          // GQA tile: h_idx % 16
    int tid = threadIdx.x;      // 0..511
    int col = tid & 127;        // 0..127 (V-dim column)
    int sub = tid >> 7;         // 0..3   (K-dim slice: k0..k0+31)
    int k0  = sub << 5;
    int lane = col & 31;
    int wid  = col >> 5;        // 0..3 within sub==0

    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float sv[128];
    __shared__ float s_part[4][128];
    __shared__ float smem_q[4];
    __shared__ float smem_k[4];
    __shared__ float s_beta_decay[2];

    size_t head_off = (size_t)hv * 128 * 128;
    float* S_gmem = S_all + head_off;
    float S_reg[32];
    #pragma unroll
    for (int k = 0; k < 32; ++k) S_reg[k] = S_gmem[(k0 + k) * 128 + col];

    float dt_b = ssm_dt[hv];
    float a_v  = ssm_a[hv];
    float norm_w = (sub == 0) ? ssm_norm[col] : 0.0f;

    for (int b = 0; b < B; ++b) {
        const float* qkv = qkv_all  + (size_t)b * 8192;
        const float* z   = qkvz_all + (size_t)b * 12288 + 8192;
        const float* ba  = ba_all   + (size_t)b * 64;

        float qv = 0.0f, kv = 0.0f;
        if (sub == 0) {
            qv = qkv[hk * 128 + col];
            kv = qkv[2048 + hk * 128 + col];
            sv[col] = qkv[4096 + hv * 128 + col];
            float q2 = warp_reduce_sum(qv * qv);
            float k2 = warp_reduce_sum(kv * kv);
            if (lane == 0) { smem_q[wid] = q2; smem_k[wid] = k2; }
            if (col == 0) {
                s_beta_decay[0] = sigmoid_f(ba[hv]);
                s_beta_decay[1] = expf(softplus_f(ba[32 + hv] + dt_b) * a_v);
            }
        }
        __syncthreads();

        if (sub == 0) {
            float qs = rsqrtf(smem_q[0] + smem_q[1] + smem_q[2] + smem_q[3] + eps) * rsqrtf(128.0f);
            float ks = rsqrtf(smem_k[0] + smem_k[1] + smem_k[2] + smem_k[3] + eps);
            sq[col] = qv * qs;
            sk[col] = kv * ks;
        }
        __syncthreads();

        float beta  = s_beta_decay[0];
        float decay = s_beta_decay[1];

        float vp = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            S_reg[k] *= decay;
            vp += S_reg[k] * sk[k0 + k];
        }
        s_part[sub][col] = vp;
        __syncthreads();

        float v_pred = s_part[0][col] + s_part[1][col] + s_part[2][col] + s_part[3][col];
        float delta  = beta * (sv[col] - v_pred);

        float ov = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            S_reg[k] += sk[k0 + k] * delta;
            ov += S_reg[k] * sq[k0 + k];
        }
        if (S_snap_base && b < n_snaps) {
            __half* dst = S_snap_base + (size_t)b * S_snap_stride + head_off;
            #pragma unroll
            for (int k = 0; k < 32; ++k) dst[(k0 + k) * 128 + col] = __float2half(S_reg[k]);
        }
        s_part[sub][col] = ov;
        __syncthreads();

        if (sub == 0) {
            float o_val = s_part[0][col] + s_part[1][col] + s_part[2][col] + s_part[3][col];
            float o2 = warp_reduce_sum(o_val * o_val);
            if (lane == 0) smem_q[wid] = o2;
            __syncwarp();
            // Need all 4 warps of sub==0 to finish writing smem_q; use s_part[0][col] to keep o_val across syncthreads
            s_part[0][col] = o_val;
        }
        __syncthreads();

        if (sub == 0) {
            float o_scale = rsqrtf((smem_q[0] + smem_q[1] + smem_q[2] + smem_q[3]) / 128.0f + eps);
            float o_norm  = s_part[0][col] * o_scale * norm_w;
            float zv = z[hv * 128 + col];
            float yv = o_norm * sigmoid_f(zv);
            if constexpr (sizeof(OutT) == 2) {
                out_all[(size_t)b * 4096 + hv * 128 + col] = __float2half(yv);
            } else {
                out_all[(size_t)b * 4096 + hv * 128 + col] = yv;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int k = 0; k < 32; ++k) S_gmem[(k0 + k) * 128 + col] = S_reg[k];
}

// ============================================================================
// v1.2 High-Throughput 2-Barrier GDN Prefill (splits L2-norm & post-norm to 8,192-block parallel kernels!)
// ============================================================================
// Step 1: Parallel L2-norm(q, k) + beta/decay for all (hv, b) -> Grid = dim3(32, B), Block = 128 (8,192 blocks!)
__global__ void gdn_prep_qkv_kernel(
    const float* __restrict__ qkv_all,  // [B, 8192]
    const float* __restrict__ ba_all,   // [B, 64]
    const float* __restrict__ ssm_dt,   // [32]
    const float* __restrict__ ssm_a,    // [32]
    float* __restrict__ q_norm_out,     // [B, 16, 128]
    float* __restrict__ k_norm_out,     // [B, 16, 128]
    float* __restrict__ bd_out,         // [B, 32, 2] (beta, decay)
    int B, float eps)
{
    int hv = blockIdx.x; // 0..31
    int b  = blockIdx.y; // 0..B-1
    int tid = threadIdx.x; // 0..127
    if (b >= B) return;

    if (hv < 16) {
        const float* qkv = qkv_all + (size_t)b * 8192;
        float qv = qkv[hv * 128 + tid];
        float kv = qkv[2048 + hv * 128 + tid];
        float q2 = warp_reduce_sum(qv * qv);
        float k2 = warp_reduce_sum(kv * kv);
        __shared__ float sq[4], sk[4];
        int lane = tid & 31, wid = tid >> 5;
        if (lane == 0) { sq[wid] = q2; sk[wid] = k2; }
        __syncthreads();
        float qs = rsqrtf(sq[0] + sq[1] + sq[2] + sq[3] + eps) * rsqrtf(128.0f);
        float ks = rsqrtf(sk[0] + sk[1] + sk[2] + sk[3] + eps);
        size_t off = ((size_t)b * 16 + hv) * 128 + tid;
        q_norm_out[off] = qv * qs;
        k_norm_out[off] = kv * ks;
    }
    if (tid == 0) {
        const float* ba = ba_all + (size_t)b * 64;
        float beta  = sigmoid_f(ba[hv]);
        float decay = expf(softplus_f(ba[32 + hv] + ssm_dt[hv]) * ssm_a[hv]);
        bd_out[((size_t)b * 32 + hv) * 2 + 0] = beta;
        bd_out[((size_t)b * 32 + hv) * 2 + 1] = decay;
    }
}

// Step 2: Pure 2-barrier FMA recurrence (32 blocks x 512 threads, 32 pure registers/thread, ZERO warp divergence!)
__global__ __launch_bounds__(512, 1) void gated_delta_net_prefill_2sync_kernel(
    const float* __restrict__ q_norm_all, // [B, 16, 128]
    const float* __restrict__ k_norm_all, // [B, 16, 128]
    const float* __restrict__ qkv_all,    // [B, 8192] (v is at +4096)
    const float* __restrict__ bd_all,     // [B, 32, 2]
    float* __restrict__ S_all,            // [32, 128, 128]
    float* __restrict__ o_raw_all,        // [B, 4096]
    int B)
{
    int hv  = blockIdx.x;       // 0..31
    int hk  = hv & 15;
    int tid = threadIdx.x;      // 0..511
    int col = tid & 127;        // 0..127
    int sub = tid >> 7;         // 0..3
    int k0  = sub << 5;

    __shared__ float s_vp[4][128];
    __shared__ float s_ov[4][128];

    size_t head_off = (size_t)hv * 128 * 128;
    float* S_gmem = S_all + head_off;
    float S_reg[32];
    #pragma unroll
    for (int k = 0; k < 32; ++k) S_reg[k] = S_gmem[(k0 + k) * 128 + col];

    for (int b = 0; b < B; ++b) {
        const float* qn = q_norm_all + ((size_t)b * 16 + hk) * 128 + k0;
        const float* kn = k_norm_all + ((size_t)b * 16 + hk) * 128 + k0;
        float vv    = qkv_all[(size_t)b * 8192 + 4096 + hv * 128 + col];
        float beta  = bd_all[((size_t)b * 32 + hv) * 2 + 0];
        float decay = bd_all[((size_t)b * 32 + hv) * 2 + 1];

        float vp = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            S_reg[k] *= decay;
            vp += S_reg[k] * __ldg(&kn[k]);
        }
        s_vp[sub][col] = vp;
        __syncthreads();

        float v_pred = s_vp[0][col] + s_vp[1][col] + s_vp[2][col] + s_vp[3][col];
        float delta  = beta * (vv - v_pred);

        float ov = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            S_reg[k] += __ldg(&kn[k]) * delta;
            ov += S_reg[k] * __ldg(&qn[k]);
        }
        s_ov[sub][col] = ov;
        __syncthreads();

        if (sub == 0) {
            o_raw_all[(size_t)b * 4096 + hv * 128 + col] =
                s_ov[0][col] + s_ov[1][col] + s_ov[2][col] + s_ov[3][col];
        }
    }

    #pragma unroll
    for (int k = 0; k < 32; ++k) S_gmem[(k0 + k) * 128 + col] = S_reg[k];
}

// Step 3: Parallel RMSNorm(o) * sigmoid(z) -> FP16 for all (hv, b) -> Grid = dim3(32, B), Block = 128 (8,192 blocks!)
__global__ void gdn_post_norm_gate_f16_kernel(
    const float* __restrict__ o_raw_all, // [B, 4096]
    const float* __restrict__ qkvz_all,  // [B, 12288] (z is at +8192)
    const float* __restrict__ ssm_norm,  // [128]
    __half* __restrict__ out_f16_all,    // [B, 4096]
    int B, float eps)
{
    int hv = blockIdx.x; // 0..31
    int b  = blockIdx.y; // 0..B-1
    int tid = threadIdx.x; // 0..127
    if (b >= B) return;

    size_t off = (size_t)b * 4096 + hv * 128 + tid;
    float ov = o_raw_all[off];
    float o2 = warp_reduce_sum(ov * ov);
    __shared__ float sm[4];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) sm[wid] = o2;
    __syncthreads();
    float o_scale = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / 128.0f + eps);
    float zv = qkvz_all[(size_t)b * 12288 + 8192 + hv * 128 + tid];
    out_f16_all[off] = __float2half(ov * o_scale * ssm_norm[tid] * sigmoid_f(zv));
}

__global__ void gdn_post_norm_gate_f16_z16_kernel(
    const float* __restrict__ o_raw_all,  // [B, 4096]
    const __half* __restrict__ qkvz_all,  // [B, 12288] FP16 (z is at +8192)
    const float* __restrict__ ssm_norm,   // [128]
    __half* __restrict__ out_f16_all,     // [B, 4096]
    int B, float eps)
{
    int hv  = blockIdx.x;
    int b   = blockIdx.y;
    int tid = threadIdx.x;
    if (b >= B) return;
    size_t off = (size_t)b * 4096 + hv * 128 + tid;
    float ov = o_raw_all[off];
    float o2 = warp_reduce_sum(ov * ov);
    __shared__ float sm[4];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) sm[wid] = o2;
    __syncthreads();
    float o_scale = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / 128.0f + eps);
    float zv = __half2float(qkvz_all[(size_t)b * 12288 + 8192 + hv * 128 + tid]);
    out_f16_all[off] = __float2half(ov * o_scale * ssm_norm[tid] * sigmoid_f(zv));
}

// ============================================================================
// v1.4 Chunk-64 WY-Transform Tensor-Core GDN Prefill (4x faster than sequential FMA!)
// ============================================================================
// v1.6 Fused gdn_prep_qkv + gdn_wy_pack_chunk64: ZERO d_qn/d_kn/d_bd VRAM roundtrip, ZERO expf/logf roundtrip!
// Grid: dim3(32, nc), Block: 128
__global__ void gdn_prep_wy_pack_chunk64_fused_f16_kernel(
    const __half* __restrict__ qkv_all, // [B, 8192] FP16
    const __half* __restrict__ ba_all,  // [B, 64] FP16
    const float* __restrict__ ssm_dt,   // [32]
    const float* __restrict__ ssm_a,    // [32]
    __half* __restrict__ Q_c,           // [nc, 32, 64, 128]
    __half* __restrict__ K_c,           // [nc, 32, 64, 128]
    __half* __restrict__ V_c,           // [nc, 32, 64, 128]
    __half* __restrict__ K_dec,         // [nc, 32, 64, 128]
    float*  __restrict__ G_c,           // [nc, 32, 64]
    float*  __restrict__ beta_c,        // [nc, 32, 64]
    int nc, float eps)
{
    int hv  = blockIdx.x;
    int c   = blockIdx.y;
    int hk  = hv & 15;
    int tid = threadIdx.x;
    int lane = tid & 31, wid = tid >> 5;

    __shared__ float s_G[64];
    __shared__ float s_b[64];
    __shared__ float sq[4], sk[4];

    if (tid == 0) {
        float acc = 0.0f;
        float dt_h = ssm_dt[hv];
        float a_h  = ssm_a[hv];
        for (int i = 0; i < 64; ++i) {
            int t = c * 64 + i;
            const __half* ba = ba_all + (size_t)t * 64;
            float beta = 1.0f / (1.0f + __expf(-__half2float(ba[hv])));
            float g    = softplus_f(__half2float(ba[32 + hv]) + dt_h) * a_h;
            acc += g;
            s_G[i] = acc;
            s_b[i] = beta;
        }
    }
    __syncthreads();

    size_t chunk_id = (size_t)c * 32 + hv;
    if (tid < 64) {
        G_c[chunk_id * 64 + tid]    = s_G[tid];
        beta_c[chunk_id * 64 + tid] = s_b[tid];
    }
    float G_last = s_G[63];
    size_t base_off = chunk_id * 64 * 128;
    const float inv_sqrt128 = rsqrtf(128.0f);

    for (int i = 0; i < 64; ++i) {
        int t = c * 64 + i;
        const __half* qkv = qkv_all + (size_t)t * 8192;
        float qv = __half2float(qkv[hk * 128 + tid]);
        float kv = __half2float(qkv[2048 + hk * 128 + tid]);
        float vv = __half2float(qkv[4096 + hv * 128 + tid]);
        float q2 = warp_reduce_sum(qv * qv);
        float k2 = warp_reduce_sum(kv * kv);
        if (lane == 0) { sq[wid] = q2; sk[wid] = k2; }
        __syncthreads();
        float qs = rsqrtf(sq[0] + sq[1] + sq[2] + sq[3] + eps) * inv_sqrt128;
        float ks = rsqrtf(sk[0] + sk[1] + sk[2] + sk[3] + eps);
        float qn = qv * qs;
        float kn = kv * ks;
        float dec = __expf(G_last - s_G[i]);
        size_t o = base_off + (size_t)i * 128 + tid;
        Q_c[o]   = __float2half(qn);
        K_c[o]   = __float2half(kn);
        V_c[o]   = __float2half(vv);
        K_dec[o] = __float2half(kn * dec);
    }
}

__global__ void gdn_prep_wy_pack_chunk64_fused_kernel(
    const float* __restrict__ qkv_all,  // [B, 8192]
    const float* __restrict__ ba_all,   // [B, 64]
    const float* __restrict__ ssm_dt,   // [32]
    const float* __restrict__ ssm_a,    // [32]
    __half* __restrict__ Q_c,           // [nc, 32, 64, 128]
    __half* __restrict__ K_c,           // [nc, 32, 64, 128]
    __half* __restrict__ V_c,           // [nc, 32, 64, 128]
    __half* __restrict__ K_dec,         // [nc, 32, 64, 128]
    float*  __restrict__ G_c,           // [nc, 32, 64]
    float*  __restrict__ beta_c,        // [nc, 32, 64]
    int nc, float eps)
{
    int hv  = blockIdx.x;  // 0..31
    int c   = blockIdx.y;  // 0..nc-1
    int hk  = hv & 15;
    int tid = threadIdx.x; // 0..127
    int lane = tid & 31, wid = tid >> 5;

    __shared__ float s_G[64];
    __shared__ float s_b[64];
    __shared__ float sq[4], sk[4];

    if (tid == 0) {
        float acc = 0.0f;
        float dt_h = ssm_dt[hv];
        float a_h  = ssm_a[hv];
        for (int i = 0; i < 64; ++i) {
            int t = c * 64 + i;
            const float* ba = ba_all + (size_t)t * 64;
            float beta = sigmoid_f(ba[hv]);
            float g    = softplus_f(ba[32 + hv] + dt_h) * a_h; // directly log(decay), no expf+logf!
            acc += g;
            s_G[i] = acc;
            s_b[i] = beta;
        }
    }
    __syncthreads();

    size_t chunk_id = (size_t)c * 32 + hv;
    if (tid < 64) {
        G_c[chunk_id * 64 + tid]    = s_G[tid];
        beta_c[chunk_id * 64 + tid] = s_b[tid];
    }
    float G_last = s_G[63];
    size_t base_off = chunk_id * 64 * 128;
    const float inv_sqrt128 = rsqrtf(128.0f);

    for (int i = 0; i < 64; ++i) {
        int t = c * 64 + i;
        const float* qkv = qkv_all + (size_t)t * 8192;
        float qv = qkv[hk * 128 + tid];
        float kv = qkv[2048 + hk * 128 + tid];
        float vv = qkv[4096 + hv * 128 + tid];
        float q2 = warp_reduce_sum(qv * qv);
        float k2 = warp_reduce_sum(kv * kv);
        if (lane == 0) { sq[wid] = q2; sk[wid] = k2; }
        __syncthreads();
        float qs = rsqrtf(sq[0] + sq[1] + sq[2] + sq[3] + eps) * inv_sqrt128;
        float ks = rsqrtf(sk[0] + sk[1] + sk[2] + sk[3] + eps);
        float qn = qv * qs;
        float kn = kv * ks;
        float kd = kn * expf(G_last - s_G[i]);
        size_t o = base_off + (size_t)i * 128 + tid;
        Q_c[o]   = __float2half(qn);
        K_c[o]   = __float2half(kn);
        V_c[o]   = __float2half(vv);
        K_dec[o] = __float2half(kd);
    }
}

// 1. Pack Q, K, V into [n_chunks, 32, 64, 128] FP16 + compute cumulative log-decay G[n_chunks, 32, 64] & K_dec
// Grid: dim3(32, n_chunks), Block: 128
__global__ void gdn_wy_pack_chunk64_kernel(
    const float* __restrict__ q_norm_all, // [B, 16, 128]
    const float* __restrict__ k_norm_all, // [B, 16, 128]
    const float* __restrict__ qkv_all,    // [B, 8192] (v at +4096)
    const float* __restrict__ bd_all,     // [B, 32, 2] (beta, decay)
    __half* __restrict__ Q_c,             // [nc, 32, 64, 128]
    __half* __restrict__ K_c,             // [nc, 32, 64, 128]
    __half* __restrict__ V_c,             // [nc, 32, 64, 128]
    __half* __restrict__ K_dec,           // [nc, 32, 64, 128]
    float*  __restrict__ G_c,             // [nc, 32, 64]
    float*  __restrict__ beta_c,          // [nc, 32, 64]
    int nc)
{
    int hv  = blockIdx.x;  // 0..31
    int c   = blockIdx.y;  // 0..nc-1
    int hk  = hv & 15;
    int tid = threadIdx.x; // 0..127

    __shared__ float s_G[64];
    __shared__ float s_b[64];
    if (tid == 0) {
        float acc = 0.0f;
        for (int i = 0; i < 64; ++i) {
            int t = c * 64 + i;
            float beta  = bd_all[((size_t)t * 32 + hv) * 2 + 0];
            float decay = bd_all[((size_t)t * 32 + hv) * 2 + 1];
            acc += logf(fmaxf(decay, 1e-20f));
            s_G[i] = acc;
            s_b[i] = beta;
        }
    }
    __syncthreads();

    size_t chunk_id = (size_t)c * 32 + hv;
    if (tid < 64) {
        G_c[chunk_id * 64 + tid]    = s_G[tid];
        beta_c[chunk_id * 64 + tid] = s_b[tid];
    }
    float G_last = s_G[63];
    size_t base_off = chunk_id * 64 * 128;
    for (int i = 0; i < 64; ++i) {
        int t = c * 64 + i;
        float qv = q_norm_all[((size_t)t * 16 + hk) * 128 + tid];
        float kv = k_norm_all[((size_t)t * 16 + hk) * 128 + tid];
        float vv = qkv_all[(size_t)t * 8192 + 4096 + hv * 128 + tid];
        float kd = kv * expf(G_last - s_G[i]);
        size_t o = base_off + (size_t)i * 128 + tid;
        Q_c[o]   = __float2half(qv);
        K_c[o]   = __float2half(kv);
        V_c[o]   = __float2half(vv);
        K_dec[o] = __float2half(kd);
    }
}

// 2. Zero-Sync Column-Parallel (I + A)^-1 + Causal Decay Mask M_c in SMEM (< 3 us for all 128 chunks!)
// Grid: 32 * nc, Block: 64 (thread j owns column j of T = (I + A)^-1!)
__global__ void gdn_wy_inv_mask64_kernel(
    const __half* __restrict__ KK,     // [32*nc, 64, 64]
    const __half* __restrict__ QK,     // [32*nc, 64, 64]
    const float*  __restrict__ G_c,    // [32*nc, 64]
    const float*  __restrict__ beta_c, // [32*nc, 64]
    __half* __restrict__ T_bg,         // [32*nc, 64, 64] = (I+A)^-1 * diag(beta * exp(G))
    __half* __restrict__ T_b,          // [32*nc, 64, 64] = (I+A)^-1 * diag(beta)
    __half* __restrict__ M_c)          // [32*nc, 64, 64] = causal exp(G[i]-G[j]) * QK[i,j]
{
    int cid = blockIdx.x;
    int j   = threadIdx.x; // 0..63

    __shared__ float s_A[64][65]; // padded to avoid bank conflicts
    __shared__ float s_G[64];
    __shared__ float s_b[64];

    s_G[j] = G_c[(size_t)cid * 64 + j];
    s_b[j] = beta_c[(size_t)cid * 64 + j];
    __syncthreads();

    const __half* kk_ptr = KK + (size_t)cid * 64 * 64;
    const __half* qk_ptr = QK + (size_t)cid * 64 * 64;
    __half* m_ptr        = M_c + (size_t)cid * 64 * 64;

    // Build strict lower-triangular A[i, j] and causal M_c[i, j]
    float Gj = s_G[j];
    for (int i = 0; i < 64; ++i) {
        float Gi = s_G[i];
        if (j < i) {
            float d_ij = expf(Gi - Gj);
            s_A[i][j] = s_b[i] * d_ij * __half2float(kk_ptr[i * 64 + j]);
            m_ptr[i * 64 + j] = __float2half(d_ij * __half2float(qk_ptr[i * 64 + j]));
        } else if (j == i) {
            s_A[i][j] = 0.0f;
            m_ptr[i * 64 + j] = qk_ptr[i * 64 + j]; // exp(0) = 1
        } else {
            s_A[i][j] = 0.0f;
            m_ptr[i * 64 + j] = __float2half(0.0f);
        }
    }
    __syncthreads();

    // Column-parallel forward substitution for T[:, j] = (I + A)^-1 e_j (ZERO syncthreads inside!)
    float col_T[64];
    for (int i = 0; i < 64; ++i) col_T[i] = 0.0f;
    col_T[j] = 1.0f;
    for (int i = j + 1; i < 64; ++i) {
        float sum = 0.0f;
        for (int k = j; k < i; ++k) sum += s_A[i][k] * col_T[k];
        col_T[i] = -sum;
    }

    float bj  = s_b[j];
    float bgj = bj * expf(Gj);
    __half* tbg_ptr = T_bg + (size_t)cid * 64 * 64;
    __half* tb_ptr  = T_b  + (size_t)cid * 64 * 64;
    for (int i = 0; i < 64; ++i) {
        tbg_ptr[i * 64 + j] = __float2half(col_T[i] * bgj);
        tb_ptr[i * 64 + j]  = __float2half(col_T[i] * bj);
    }
}

// 3. Fused Chunk-64 Output Combine + RMSNorm + Sigmoid(z) -> FP16 [64, 4096]
// Grid: dim3(32, 64), Block: 128
__global__ void gdn_wy_finalize_chunk64_kernel(
    const __half* __restrict__ O_inter, // [32, 64, 128]
    const __half* __restrict__ O_intra, // [32, 64, 128]
    const float*  __restrict__ G_c,     // [32, 64] (for this chunk c)
    const __half* __restrict__ qkvz_c,  // [64, 12288] FP16
    const float*  __restrict__ ssm_norm,// [128]
    __half* __restrict__ out_f16_c,     // [64, 4096] FP16
    float eps)
{
    int hv  = blockIdx.x;  // 0..31
    int i   = blockIdx.y;  // 0..63
    int tid = threadIdx.x; // 0..127
    size_t off_h = ((size_t)hv * 64 + i) * 128 + tid;
    float ov = expf(G_c[hv * 64 + i]) * __half2float(O_inter[off_h]) + __half2float(O_intra[off_h]);
    float o2 = warp_reduce_sum(ov * ov);
    __shared__ float sm[4];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) sm[wid] = o2;
    __syncthreads();
    float o_scale = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / 128.0f + eps);
    float zv = __half2float(qkvz_c[(size_t)i * 12288 + 8192 + hv * 128 + tid]);
    out_f16_c[(size_t)i * 4096 + hv * 128 + tid] = __float2half(ov * o_scale * ssm_norm[tid] * sigmoid_f(zv));
}

// Batched all-chunks GDN WY finalize directly to FP8_E4M3 (eliminates 11.6 GB d_gdn_out_f16 + quantize_f16!)
__global__ void gdn_wy_finalize_all_chunks_fp8_kernel(
    const __half* __restrict__ O_inter, // [nc, 32, 64, 128]
    const __half* __restrict__ O_intra, // [nc, 32, 64, 128]
    const float*  __restrict__ G_c,     // [nc, 32, 64]
    const __half* __restrict__ qkvz,    // [nc*64, 12288] FP16
    const float*  __restrict__ ssm_norm,// [128]
    __nv_fp8_e4m3* __restrict__ out_fp8,// [nc*64, 4096] FP8 (scale = 1/8)
    float eps)
{
    int hv  = blockIdx.x;  // 0..31
    int i   = blockIdx.y;  // 0..63
    int c   = blockIdx.z;  // 0..nc-1
    int tid = threadIdx.x; // 0..127
    size_t chunk_id = (size_t)c * 32 + hv;
    size_t off_h = (chunk_id * 64 + i) * 128 + tid;
    int t = c * 64 + i;
    float ov = __expf(G_c[chunk_id * 64 + i]) * __half2float(O_inter[off_h]) + __half2float(O_intra[off_h]);
    float o2 = warp_reduce_sum(ov * ov);
    __shared__ float sm[4];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) sm[wid] = o2;
    __syncthreads();
    float o_scale = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / 128.0f + eps);
    float zv = __half2float(qkvz[(size_t)t * 12288 + 8192 + hv * 128 + tid]);
    float res = ov * o_scale * ssm_norm[tid] * (1.0f / (1.0f + __expf(-zv)));
    out_fp8[(size_t)t * 4096 + hv * 128 + tid] = __nv_fp8_e4m3(res * 8.0f);
}

__global__ void gdn_post_norm_gate_fp8_z16_kernel(
    const float* __restrict__ o_in,
    const __half* __restrict__ qkvz,
    const float* __restrict__ ssm_norm,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    int B, float eps)
{
    int hv  = blockIdx.x;
    int b   = blockIdx.y;
    int tid = threadIdx.x;
    if (b >= B) return;
    float ov = o_in[(size_t)b * 4096 + hv * 128 + tid];
    float o2 = warp_reduce_sum(ov * ov);
    __shared__ float sm[4];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) sm[wid] = o2;
    __syncthreads();
    float o_scale = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / 128.0f + eps);
    float zv = __half2float(qkvz[(size_t)b * 12288 + 8192 + hv * 128 + tid]);
    float res = ov * o_scale * ssm_norm[tid] * (1.0f / (1.0f + __expf(-zv)));
    out_fp8[(size_t)b * 4096 + hv * 128 + tid] = __nv_fp8_e4m3(res * 8.0f);
}

// Batched all-chunks GDN WY finalize: Grid = (32, 64, nc), Block = 128 (replaces nc launches with 1!)
__global__ void gdn_wy_finalize_all_chunks_kernel(
    const __half* __restrict__ O_inter, // [nc, 32, 64, 128]
    const __half* __restrict__ O_intra, // [nc, 32, 64, 128]
    const float*  __restrict__ G_c,     // [nc, 32, 64]
    const __half* __restrict__ qkvz,    // [nc*64, 12288] FP16
    const float*  __restrict__ ssm_norm,// [128]
    __half* __restrict__ out_f16,       // [nc*64, 4096] FP16
    float eps)
{
    int hv  = blockIdx.x;  // 0..31
    int i   = blockIdx.y;  // 0..63
    int c   = blockIdx.z;  // 0..nc-1
    int tid = threadIdx.x; // 0..127
    size_t chunk_id = (size_t)c * 32 + hv;
    size_t off_h = (chunk_id * 64 + i) * 128 + tid;
    int t = c * 64 + i;
    float ov = __expf(G_c[chunk_id * 64 + i]) * __half2float(O_inter[off_h]) + __half2float(O_intra[off_h]);
    float o2 = warp_reduce_sum(ov * ov);
    __shared__ float sm[4];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) sm[wid] = o2;
    __syncthreads();
    float o_scale = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / 128.0f + eps);
    float zv = __half2float(qkvz[(size_t)t * 12288 + 8192 + hv * 128 + tid]);
    out_f16[(size_t)t * 4096 + hv * 128 + tid] = __float2half(ov * o_scale * ssm_norm[tid] * (1.0f / (1.0f + __expf(-zv))));
}

// 4. Convert S_all [32, 128, 128] F32 -> S_f16 AND decay S_all *= exp(G_last[hv]) in one pass!
// Grid: 32, Block: 256
__global__ void gdn_wy_prep_state_f16_and_decay_kernel(
    float* __restrict__ S_all,        // [32, 16384]
    __half* __restrict__ S_f16,       // [32, 16384]
    const float* __restrict__ G_c,    // [32, 64]
    const __half* __restrict__ dS_prev = nullptr)
{
    int hv = blockIdx.x;
    float g_dec = __expf(G_c[hv * 64 + 63]);
    float2* s_row2  = reinterpret_cast<float2*>(S_all + (size_t)hv * 16384);
    __half2* h_row2 = reinterpret_cast<__half2*>(S_f16 + (size_t)hv * 16384);
    const __half2* d_row2 = dS_prev ? reinterpret_cast<const __half2*>(dS_prev + (size_t)hv * 16384) : nullptr;
    for (int i = threadIdx.x; i < 8192; i += 256) {
        float2 sv = s_row2[i];
        if (d_row2) {
            float2 dv = __half22float2(d_row2[i]);
            sv.x += dv.x;
            sv.y += dv.y;
        }
        h_row2[i] = __float22half2_rn(sv);
        sv.x *= g_dec;
        sv.y *= g_dec;
        s_row2[i] = sv;
    }
}

// MTP eh_concat: for each (b, c), eh_in[(b*hc + c), 0..4095] = [e_norm[b, 0..2047] | h_norm[b, c, 0..2047]]
__global__ void mtp_eh_concat_kernel(const float* __restrict__ e_norm, const float* __restrict__ h_norm,
                                     float* __restrict__ eh_in, int B, int hc, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int bc = blockIdx.y; // 0 .. B*hc - 1
    if (i >= 2 * D || bc >= B * hc) return;
    int b = bc / hc;
    if (i < D) eh_in[(size_t)bc * (2 * D) + i] = e_norm[(size_t)b * D + i];
    else       eh_in[(size_t)bc * (2 * D) + i] = h_norm[(size_t)bc * D + (i - D)];
}

__global__ void add_vec_kernel(float* __restrict__ dst, const float* __restrict__ src, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] += src[i];
}

__global__ void add_f16_to_f32_kernel(float* __restrict__ dst, const __half* __restrict__ src, size_t N) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] += __half2float(src[i]);
}

__global__ void fp16_to_f32_copy_kernel(const __half* __restrict__ src, float* __restrict__ dst, size_t N) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __half2float(src[i]);
}

__global__ void swiglu_to_fp16_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                      __half* __restrict__ out_f16, size_t N) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float g = gate[i];
        out_f16[i] = __float2half((g / (1.0f + expf(-g))) * up[i]);
    }
}

// Fused RMSNorm -> writes BOTH FP32 (for hc_collapse) AND FP16 (for cuBLAS) in 1 pass!
__global__ void rms_norm_dual_f16_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                         float* __restrict__ y_f32, __half* __restrict__ y_f16,
                                         int D, float eps, int w_stride_groups) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* xr = x + (size_t)row * D;
    float*       yr = y_f32 + (size_t)row * D;
    __half*      yh = y_f16 + (size_t)row * D;
    const float* wr = w + (size_t)(row % w_stride_groups) * D;

    float sum = 0.0f;
    for (int i = tid; i < D; i += 256) { float v = xr[i]; sum += v * v; }
    sum = warp_reduce_sum(sum);
    __shared__ float smem[8];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float s = smem[0];
    for (int i = tid; i < D; i += 256) {
        float v = xr[i] * s * wr[i];
        yr[i] = v;
        yh[i] = __float2half(v);
    }
}

// Fused split_lo_inject_silu -> writes lo directly in FP16 for cuBLAS (eliminates d_lo FP32 roundtrip!)
__global__ void split_lo_inject_f16_kernel(const float* __restrict__ lo_inject, __half* __restrict__ lo_f16,
                                           float* __restrict__ inject, int B, int hc_lr, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    int tot = hc_lr + hc;
    if (i >= tot || b >= B) return;
    float v = lo_inject[(size_t)b * tot + i];
    if (i < hc_lr) lo_f16[(size_t)b * hc_lr + i] = __float2half(silu_f(v));
    else           inject[(size_t)b * hc + (i - hc_lr)] = v;
}

__global__ void rms_norm_f16_only_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                         __half* __restrict__ y_f16, int D, float eps, int w_stride_groups) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* xr = x + (size_t)row * D;
    __half*      yh = y_f16 + (size_t)row * D;
    const float* wr = w + (size_t)(row % w_stride_groups) * D;
    float sum = 0.0f;
    for (int i = tid; i < D; i += 256) { float v = xr[i]; sum += v * v; }
    sum = warp_reduce_sum(sum);
    __shared__ float smem[8];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float s = smem[0];
    for (int i = tid; i < D; i += 256) {
        yh[i] = __float2half(xr[i] * s * wr[i]);
    }
}

// Vectorized BF16 RMSNorm -> FP8_E4M3 ONLY (scale=1/8) — eliminates 41.6 GB of d_X_fp16 write+read in HC mix!
__global__ void rms_norm_bf16_to_fp8_only_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ w,
                                                 __nv_fp8_e4m3* __restrict__ y_fp8,
                                                 int D, float eps, int w_stride_groups) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const __nv_bfloat162* xr2 = reinterpret_cast<const __nv_bfloat162*>(x + (size_t)row * D);
    uint16_t*             yp2 = reinterpret_cast<uint16_t*>(y_fp8 + (size_t)row * D);
    const float2*         wr2 = reinterpret_cast<const float2*>(w + (size_t)(row % w_stride_groups) * D);
    int D2 = D >> 1;
    float sum = 0.0f;
    for (int i = tid; i < D2; i += 256) {
        float2 v = __bfloat1622float2(xr2[i]);
        sum += v.x * v.x + v.y * v.y;
    }
    sum = warp_reduce_sum(sum);
    __shared__ float smem[8];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float s = smem[0] * 8.0f;
    for (int i = tid; i < D2; i += 256) {
        float2 v = __bfloat1622float2(xr2[i]);
        float2 wv = wr2[i];
        __nv_fp8_e4m3 f0(v.x * s * wv.x), f1(v.y * s * wv.y);
        yp2[i] = (uint16_t)f0.__x | ((uint16_t)f1.__x << 8);
    }
}

// Vectorized BF16 RMSNorm -> FP16 + FP8_E4M3 (scale=1/8) in 1 pass for 100% Ada FP8 HC mix!
__global__ void rms_norm_bf16_to_f16_and_fp8_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ w,
                                                    __half* __restrict__ y_f16, __nv_fp8_e4m3* __restrict__ y_fp8,
                                                    int D, float eps, int w_stride_groups) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const __nv_bfloat162* xr2 = reinterpret_cast<const __nv_bfloat162*>(x + (size_t)row * D);
    __half2*              yh2 = reinterpret_cast<__half2*>(y_f16 + (size_t)row * D);
    uint16_t*             yp2 = reinterpret_cast<uint16_t*>(y_fp8 + (size_t)row * D);
    const float2*         wr2 = reinterpret_cast<const float2*>(w + (size_t)(row % w_stride_groups) * D);
    int D2 = D >> 1;
    float sum = 0.0f;
    for (int i = tid; i < D2; i += 256) {
        float2 v = __bfloat1622float2(xr2[i]);
        sum += v.x * v.x + v.y * v.y;
    }
    sum = warp_reduce_sum(sum);
    __shared__ float smem[8];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float s = smem[0];
    for (int i = tid; i < D2; i += 256) {
        float2 v = __bfloat1622float2(xr2[i]);
        float2 wv = wr2[i];
        float o0 = v.x * s * wv.x;
        float o1 = v.y * s * wv.y;
        yh2[i] = __floats2half2_rn(o0, o1);
        __nv_fp8_e4m3 f0(o0 * 8.0f), f1(o1 * 8.0f);
        yp2[i] = (uint16_t)f0.__x | ((uint16_t)f1.__x << 8);
    }
}

__global__ void split_lo_inject_f16_to_fp8_kernel(const __half* __restrict__ lo_inject, __nv_fp8_e4m3* __restrict__ lo_fp8,
                                                  float* __restrict__ inject, int B, int B_pad, int hc_lr, int hc, int ld_in) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    int tot = hc_lr + hc;
    if (i >= tot || b >= B_pad) return;
    if (b >= B) {
        if (i < hc_lr) lo_fp8[(size_t)b * hc_lr + i] = __nv_fp8_e4m3(0.0f);
        return;
    }
    float v = __half2float(lo_inject[(size_t)b * ld_in + i]);
    if (i < hc_lr) lo_fp8[(size_t)b * hc_lr + i] = __nv_fp8_e4m3((v / (1.0f + __expf(-v))) * 8.0f);
    else           inject[(size_t)b * hc + (i - hc_lr)] = v;
}

__global__ void rms_norm_bf16_to_f16_only_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ w,
                                                 __half* __restrict__ y_f16, int D, float eps, int w_stride_groups) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const __nv_bfloat162* xr2 = reinterpret_cast<const __nv_bfloat162*>(x + (size_t)row * D);
    __half2*              yh2 = reinterpret_cast<__half2*>(y_f16 + (size_t)row * D);
    const float2*         wr2 = reinterpret_cast<const float2*>(w + (size_t)(row % w_stride_groups) * D);
    int D2 = D >> 1;
    float sum = 0.0f;
    for (int i = tid; i < D2; i += 256) {
        float2 v = __bfloat1622float2(xr2[i]);
        sum += v.x * v.x + v.y * v.y;
    }
    sum = warp_reduce_sum(sum);
    __shared__ float smem[8];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float s = smem[0];
    for (int i = tid; i < D2; i += 256) {
        float2 v = __bfloat1622float2(xr2[i]);
        float2 wv = wr2[i];
        yh2[i] = __floats2half2_rn(v.x * s * wv.x, v.y * s * wv.y);
    }
}

__global__ void split_lo_inject_f16_in_kernel(const __half* __restrict__ lo_inject, __half* __restrict__ lo_f16,
                                              float* __restrict__ inject, int B, int hc_lr, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    int tot = hc_lr + hc;
    if (i >= tot || b >= B) return;
    float v = __half2float(lo_inject[(size_t)b * tot + i]);
    if (i < hc_lr) lo_f16[(size_t)b * hc_lr + i] = __float2half(silu_f(v));
    else           inject[(size_t)b * hc + (i - hc_lr)] = v;
}

// In-place scale block_out[b, :] *= sigmoid(dot(cur[b, :], gate_w[:])) for full-N Shared Expert prefill!
// Grid = N, Block = 256
__global__ void scale_gated_shexp_inplace_kernel(float* __restrict__ block_out,
                                                 const float* __restrict__ cur,
                                                 const float* __restrict__ gate_w,
                                                 int N, int D) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    if (b >= N) return;
    const float* c = cur + (size_t)b * D;
    float sum = 0.0f;
    for (int i = tid; i < D; i += 256) sum += c[i] * gate_w[i];
    sum = warp_reduce_sum(sum);
    __shared__ float smem[8];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = sigmoid_f(v);
    }
    __syncthreads();
    float g = smem[0];
    float* dst = block_out + (size_t)b * D;
    for (int i = tid; i < D; i += 256) dst[i] *= g;
}

// ============================================================================
// QSA (10 full_attention layers) — Batched + FlashDecoding Split-K!
// ============================================================================

__global__ void split_q_gate_batched_kernel(const float* __restrict__ q_full, float* __restrict__ q_out,
                                            float* __restrict__ gate_out, int B, int n_head, int head_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    int total = n_head * head_dim;
    if (idx >= total || b >= B) return;
    int h = idx / head_dim;
    int d = idx % head_dim;
    const float* src = q_full + (size_t)b * (2 * total);
    q_out[(size_t)b * total + idx]    = src[h * (2 * head_dim) + d];
    gate_out[(size_t)b * total + idx] = src[h * (2 * head_dim) + head_dim + d];
}

__global__ void split_q_gate_batched_f16_kernel(const __half* __restrict__ q_full, float* __restrict__ q_out,
                                                float* __restrict__ gate_out, int B, int n_head, int head_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    int total = n_head * head_dim;
    if (idx >= total || b >= B) return;
    int h = idx / head_dim;
    int d = idx % head_dim;
    const __half* src = q_full + (size_t)b * (2 * total);
    q_out[(size_t)b * total + idx]    = __half2float(src[h * (2 * head_dim) + d]);
    gate_out[(size_t)b * total + idx] = __half2float(src[h * (2 * head_dim) + head_dim + d]);
}

__global__ void swiglu_f16_to_fp16_kernel(const __half* __restrict__ g, const __half* __restrict__ u,
                                          __half* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = __half2float(g[i]);
    float uv = __half2float(u[i]);
    out[i] = __float2half(silu_f(gv) * uv);
}

__global__ void scale_gated_shexp_f16_to_f32_kernel(const __half* __restrict__ shexp_f16,
                                                    float* __restrict__ block_out,
                                                    const float* __restrict__ cur,
                                                    const float* __restrict__ gate_w,
                                                    int N, int D) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    if (b >= N) return;
    const float* c = cur + (size_t)b * D;
    float sum = 0.0f;
    for (int i = tid; i < D; i += 256) sum += c[i] * gate_w[i];
    sum = warp_reduce_sum(sum);
    __shared__ float smem[8];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = sigmoid_f(v);
    }
    __syncthreads();
    float gate = smem[0];
    const __half* src = shexp_f16 + (size_t)b * D;
    float* dst = block_out + (size_t)b * D;
    for (int i = tid; i < D; i += 256) dst[i] = __half2float(src[i]) * gate;
}

__global__ void rope_neox_partial_batched_kernel(float* __restrict__ x, int B, int n_head, int head_dim,
                                                 int rope_dim, int pos0, float freq_base) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int i = threadIdx.x;
    int half = rope_dim >> 1;
    if (i >= half || b >= B) return;
    int pos = pos0 + b;
    float theta = (float)pos * powf(freq_base, -2.0f * (float)i / (float)rope_dim);
    float cs = cosf(theta);
    float sn = sinf(theta);
    float* xh = x + ((size_t)b * n_head + h) * head_dim;
    float x0 = xh[i];
    float x1 = xh[i + half];
    xh[i]        = x0 * cs - x1 * sn;
    xh[i + half] = x0 * sn + x1 * cs;
}

// Store K,V into per-head symmetric INT8 KV Cache (2x smaller VRAM + 2x faster long-context bandwidth -> 256K on 12GB!)
// Grid = dim3(n_head_kv, B), Block = head_dim (256)
__global__ void store_kv_int8_batched_kernel(
    const float* __restrict__ K, const float* __restrict__ V,
    int8_t* __restrict__ K_cache, __half* __restrict__ K_scale,
    int8_t* __restrict__ V_cache, __half* __restrict__ V_scale,
    int pos0, int B, int n_head_kv, int head_dim)
{
    int hkv = blockIdx.x;
    int b   = blockIdx.y;
    int tid = threadIdx.x;
    if (b >= B || hkv >= n_head_kv || tid >= head_dim) return;

    int lane = tid & 31;
    int wid  = tid >> 5;
    int kv_dim = n_head_kv * head_dim;
    size_t src = (size_t)b * kv_dim + hkv * head_dim + tid;
    float kv = K[src];
    float vv = V[src];

    __shared__ float sk[8], sv[8];
    float km = fabsf(kv), vm = fabsf(vv);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        km = fmaxf(km, __shfl_down_sync(0xffffffff, km, off));
        vm = fmaxf(vm, __shfl_down_sync(0xffffffff, vm, off));
    }
    if (lane == 0) { sk[wid] = km; sv[wid] = vm; }
    __syncthreads();
    if (wid == 0) {
        float bkm = (lane < 8) ? sk[lane] : 0.0f;
        float bvm = (lane < 8) ? sv[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            bkm = fmaxf(bkm, __shfl_down_sync(0xffffffff, bkm, off));
            bvm = fmaxf(bvm, __shfl_down_sync(0xffffffff, bvm, off));
        }
        if (lane == 0) { sk[0] = bkm; sv[0] = bvm; }
    }
    __syncthreads();

    float kmax = sk[0], vmax = sv[0];
    float ks = kmax / 127.0f, ki = (kmax > 0.0f) ? (127.0f / kmax) : 0.0f;
    float vs = vmax / 127.0f, vi = (vmax > 0.0f) ? (127.0f / vmax) : 0.0f;

    size_t dst = (size_t)(pos0 + b) * kv_dim + hkv * head_dim + tid;
    K_cache[dst] = (int8_t)max(-127, min(127, __float2int_rn(kv * ki)));
    V_cache[dst] = (int8_t)max(-127, min(127, __float2int_rn(vv * vi)));
    if (tid == 0) {
        size_t s_idx = (size_t)(pos0 + b) * n_head_kv + hkv;
        K_scale[s_idx] = __float2half(ks);
        V_scale[s_idx] = __float2half(vs);
    }
}

// ============================================================================
// v1.1 Paged Elastic KV Cache (PAGE_TOKENS = 1024) — Supports both k8v4 & int8!
// ============================================================================
// Page layout per QSA layer q_idx (0..n_qsa_layers-1):
//   k8v4: [K_data: 512KB][K_scale: 4KB][V_data: 256KB][V_scale: 32KB] = 823,296 B/layer -> 8.23 MB/page (10 layers)
//   int8: [K_data: 512KB][K_scale: 4KB][V_data: 512KB][V_scale: 4KB]  = 1,056,768 B/layer -> 10.57 MB/page (10 layers)
constexpr int KV_PAGE_SHIFT  = 10;
constexpr int KV_PAGE_TOKENS = 1 << KV_PAGE_SHIFT; // 1024
constexpr int KV_PAGE_MASK   = KV_PAGE_TOKENS - 1;

constexpr size_t KV_K8V4_KDATA_OFF  = 0;
constexpr size_t KV_K8V4_KSCALE_OFF = 524288;                  // 1024 * 2 * 256
constexpr size_t KV_K8V4_VDATA_OFF  = 524288 + 4096;           // + 1024 * 2 * 2
constexpr size_t KV_K8V4_VSCALE_OFF = 524288 + 4096 + 262144;  // + 1024 * 2 * 128
constexpr size_t KV_K8V4_LAYER_STRIDE = 524288 + 4096 + 262144 + 32768; // 823,296 B

constexpr size_t KV_INT8_KDATA_OFF  = 0;
constexpr size_t KV_INT8_KSCALE_OFF = 524288;
constexpr size_t KV_INT8_VDATA_OFF  = 524288 + 4096;
constexpr size_t KV_INT8_VSCALE_OFF = 524288 + 4096 + 524288;
constexpr size_t KV_INT8_LAYER_STRIDE = 524288 + 4096 + 524288 + 4096;  // 1,056,768 B

// v1.3 Walsh-Hadamard Rotated KV Formats (tq4: 4.5 bits/val, seal2: 2.5 bits/val -> 512K-1M on 12GB!)
// tq4:   [K_data: 256KB][K_scale: 32KB][V_data: 256KB][V_scale: 32KB] = 589,824 B/layer -> 5.90 MB/page (4 slots!)
// seal2: [K_data: 128KB][K_scale: 32KB][V_data: 128KB][V_scale: 32KB] = 327,680 B/layer -> 3.28 MB/page (2 slots!)
constexpr size_t KV_TQ4_KDATA_OFF    = 0;
constexpr size_t KV_TQ4_KSCALE_OFF   = 262144;
constexpr size_t KV_TQ4_VDATA_OFF    = 262144 + 32768;
constexpr size_t KV_TQ4_VSCALE_OFF   = 262144 + 32768 + 262144;
constexpr size_t KV_TQ4_LAYER_STRIDE = 262144 + 32768 + 262144 + 32768; // 589,824 B

constexpr size_t KV_SEAL2_KDATA_OFF    = 0;
constexpr size_t KV_SEAL2_KSCALE_OFF   = 131072;
constexpr size_t KV_SEAL2_VDATA_OFF    = 131072 + 32768;
constexpr size_t KV_SEAL2_VSCALE_OFF   = 131072 + 32768 + 131072;
constexpr size_t KV_SEAL2_LAYER_STRIDE = 131072 + 32768 + 131072 + 32768; // 327,680 B

// 5-cycle warp-level orthogonal Walsh-Hadamard Transform (32-dim) with fixed Rademacher sign vector
__device__ __forceinline__ float wht32_warp(float x, int lane) {
    if ((0xA53C965Au >> lane) & 1u) x = -x;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float o = __shfl_xor_sync(0xffffffff, x, off);
        x = (lane & off) ? (o - x) : (x + o);
    }
    return x * 0.1767766953f; // 1/sqrt(32)
}

__device__ __forceinline__ float iwht32_warp(float x, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float o = __shfl_xor_sync(0xffffffff, x, off);
        x = (lane & off) ? (o - x) : (x + o);
    }
    x *= 0.1767766953f;
    if ((0xA53C965Au >> lane) & 1u) x = -x;
    return x;
}

// Optimal 2-bit Gaussian Lloyd-Max codebook for WHT-rotated unit-variance vectors (SealKV/TurboQuant!)
__device__ __forceinline__ int quant_lloyd2(float z) {
    // Thresholds: -0.9816, 0.0, +0.9816 -> codes 0, 1, 2, 3
    if (z < -0.9816f) return 0;
    if (z <  0.0f)    return 1;
    if (z <  0.9816f) return 2;
    return 3;
}
__device__ __forceinline__ float dequant_lloyd2(int c) {
    constexpr float LUT[4] = {-1.5104f, -0.4528f, 0.4528f, 1.5104f};
    return LUT[c & 3];
}

// Store WHT-rotated K & V in 4-bit (tq4: 5.90 MB/page, 4 expert slots/page!)
__global__ void store_kv_paged_tq4_batched_kernel(
    const float* __restrict__ K, const float* __restrict__ V,
    uint8_t* const* __restrict__ kv_pages, int q_idx,
    int pos0, int B, int n_head_kv, int head_dim)
{
    int hkv = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    if (b >= B || hkv >= n_head_kv || tid >= head_dim) return;
    int lane = tid & 31, wid = tid >> 5;
    int kv_dim = n_head_kv * head_dim;
    size_t src = (size_t)b * kv_dim + hkv * head_dim + tid;
    float kr = wht32_warp(K[src], lane);
    float vr = wht32_warp(V[src], lane);

    float kmax = fabsf(kr), vmax = fabsf(vr);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        kmax = fmaxf(kmax, __shfl_xor_sync(0xffffffff, kmax, off));
        vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffff, vmax, off));
    }
    float ks = kmax / 7.0f, ki = (kmax > 0.0f) ? (7.0f / kmax) : 0.0f;
    float vs = vmax / 7.0f, vi = (vmax > 0.0f) ? (7.0f / vmax) : 0.0f;
    int qk = max(-7, min(7, __float2int_rn(kr * ki))) + 8;
    int qv = max(-7, min(7, __float2int_rn(vr * vi))) + 8;
    int qk_hi = __shfl_down_sync(0xffffffff, qk, 16);
    int qv_hi = __shfl_down_sync(0xffffffff, qv, 16);

    int pos = pos0 + b;
    uint8_t* pg = kv_pages[pos >> KV_PAGE_SHIFT] + (size_t)q_idx * KV_TQ4_LAYER_STRIDE;
    int off_t = pos & KV_PAGE_MASK;
    if (lane < 16) {
        size_t boff = ((size_t)off_t * n_head_kv + hkv) * 128 + wid * 16 + lane;
        (pg + KV_TQ4_KDATA_OFF)[boff] = (uint8_t)(qk | (qk_hi << 4));
        (pg + KV_TQ4_VDATA_OFF)[boff] = (uint8_t)(qv | (qv_hi << 4));
    }
    if (lane == 0) {
        size_t soff = ((size_t)off_t * n_head_kv + hkv) * 8 + wid;
        reinterpret_cast<__half*>(pg + KV_TQ4_KSCALE_OFF)[soff] = __float2half(ks);
        reinterpret_cast<__half*>(pg + KV_TQ4_VSCALE_OFF)[soff] = __float2half(vs);
    }
}

// Store WHT-rotated K & V in 2-bit Gaussian Lloyd-Max (seal2: 3.28 MB/page, 2 expert slots/page -> 512K-1M on 12GB!)
__global__ void store_kv_paged_seal2_batched_kernel(
    const float* __restrict__ K, const float* __restrict__ V,
    uint8_t* const* __restrict__ kv_pages, int q_idx,
    int pos0, int B, int n_head_kv, int head_dim)
{
    int hkv = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    if (b >= B || hkv >= n_head_kv || tid >= head_dim) return;
    int lane = tid & 31, wid = tid >> 5;
    int kv_dim = n_head_kv * head_dim;
    size_t src = (size_t)b * kv_dim + hkv * head_dim + tid;
    float kr = wht32_warp(K[src], lane);
    float vr = wht32_warp(V[src], lane);

    float k2 = kr * kr, v2 = vr * vr;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        k2 += __shfl_xor_sync(0xffffffff, k2, off);
        v2 += __shfl_xor_sync(0xffffffff, v2, off);
    }
    float ks = sqrtf(k2 / 32.0f + 1e-12f);
    float vs = sqrtf(v2 / 32.0f + 1e-12f);
    int ck = quant_lloyd2(kr / ks);
    int cv = quant_lloyd2(vr / vs);

    // Pack 4 lanes (lane, lane+8, lane+16, lane+24) into 1 byte on lanes 0..7!
    int ck1 = __shfl_down_sync(0xffffffff, ck, 8);
    int ck2 = __shfl_down_sync(0xffffffff, ck, 16);
    int ck3 = __shfl_down_sync(0xffffffff, ck, 24);
    int cv1 = __shfl_down_sync(0xffffffff, cv, 8);
    int cv2 = __shfl_down_sync(0xffffffff, cv, 16);
    int cv3 = __shfl_down_sync(0xffffffff, cv, 24);

    int pos = pos0 + b;
    uint8_t* pg = kv_pages[pos >> KV_PAGE_SHIFT] + (size_t)q_idx * KV_SEAL2_LAYER_STRIDE;
    int off_t = pos & KV_PAGE_MASK;
    if (lane < 8) {
        size_t boff = ((size_t)off_t * n_head_kv + hkv) * 64 + wid * 8 + lane;
        (pg + KV_SEAL2_KDATA_OFF)[boff] = (uint8_t)(ck | (ck1 << 2) | (ck2 << 4) | (ck3 << 6));
        (pg + KV_SEAL2_VDATA_OFF)[boff] = (uint8_t)(cv | (cv1 << 2) | (cv2 << 4) | (cv3 << 6));
    }
    if (lane == 0) {
        size_t soff = ((size_t)off_t * n_head_kv + hkv) * 8 + wid;
        reinterpret_cast<__half*>(pg + KV_SEAL2_KSCALE_OFF)[soff] = __float2half(ks);
        reinterpret_cast<__half*>(pg + KV_SEAL2_VSCALE_OFF)[soff] = __float2half(vs);
    }
}

__global__ void dequant_kv_tile_paged_tq4_to_fp16_kernel(
    uint8_t* const* __restrict__ kv_pages, int q_idx,
    __half* __restrict__ K_tile, __half* __restrict__ V_tile,
    int t0, int T, int hkv, int n_head_kv, int head_dim)
{
    int j = blockIdx.x, d = threadIdx.x;
    if (j >= T || d >= head_dim) return;
    int t = t0 + j;
    const uint8_t* pg = kv_pages[t >> KV_PAGE_SHIFT] + (size_t)q_idx * KV_TQ4_LAYER_STRIDE;
    int off_t = t & KV_PAGE_MASK;
    int g = d >> 5, lane = d & 31;
    size_t boff = ((size_t)off_t * n_head_kv + hkv) * 128 + g * 16 + (lane & 15);
    size_t soff = ((size_t)off_t * n_head_kv + hkv) * 8 + g;
    uint8_t pk = (pg + KV_TQ4_KDATA_OFF)[boff];
    uint8_t pv = (pg + KV_TQ4_VDATA_OFF)[boff];
    float ks = __half2float(reinterpret_cast<const __half*>(pg + KV_TQ4_KSCALE_OFF)[soff]);
    float vs = __half2float(reinterpret_cast<const __half*>(pg + KV_TQ4_VSCALE_OFF)[soff]);
    float kr = (float)(((lane >= 16) ? (pk >> 4) : (pk & 0x0F)) - 8) * ks;
    float vr = (float)(((lane >= 16) ? (pv >> 4) : (pv & 0x0F)) - 8) * vs;
    size_t dst = (size_t)j * head_dim + d;
    K_tile[dst] = __float2half(iwht32_warp(kr, lane));
    V_tile[dst] = __float2half(iwht32_warp(vr, lane));
}

__global__ void dequant_kv_tile_paged_seal2_to_fp16_kernel(
    uint8_t* const* __restrict__ kv_pages, int q_idx,
    __half* __restrict__ K_tile, __half* __restrict__ V_tile,
    int t0, int T, int hkv, int n_head_kv, int head_dim)
{
    int j = blockIdx.x, d = threadIdx.x;
    if (j >= T || d >= head_dim) return;
    int t = t0 + j;
    const uint8_t* pg = kv_pages[t >> KV_PAGE_SHIFT] + (size_t)q_idx * KV_SEAL2_LAYER_STRIDE;
    int off_t = t & KV_PAGE_MASK;
    int g = d >> 5, lane = d & 31;
    int sh = (lane >> 3) * 2;
    size_t boff = ((size_t)off_t * n_head_kv + hkv) * 64 + g * 8 + (lane & 7);
    size_t soff = ((size_t)off_t * n_head_kv + hkv) * 8 + g;
    uint8_t pk = (pg + KV_SEAL2_KDATA_OFF)[boff];
    uint8_t pv = (pg + KV_SEAL2_VDATA_OFF)[boff];
    float ks = __half2float(reinterpret_cast<const __half*>(pg + KV_SEAL2_KSCALE_OFF)[soff]);
    float vs = __half2float(reinterpret_cast<const __half*>(pg + KV_SEAL2_VSCALE_OFF)[soff]);
    float kr = dequant_lloyd2((pk >> sh) & 3) * ks;
    float vr = dequant_lloyd2((pv >> sh) & 3) * vs;
    size_t dst = (size_t)j * head_dim + d;
    K_tile[dst] = __float2half(iwht32_warp(kr, lane));
    V_tile[dst] = __float2half(iwht32_warp(vr, lane));
}

// v1.8 Rotated-Space O(S) WHT QSA Prefill: ZERO iwht32_warp inside the O(S^2) KV tile loop!
__global__ void dequant_kv_tile_paged_tq4_rot_to_fp16_kernel(
    uint8_t* const* __restrict__ kv_pages, int q_idx,
    __half* __restrict__ K_tile, __half* __restrict__ V_tile,
    int t0, int T, int hkv, int n_head_kv, int head_dim)
{
    int j = blockIdx.x, d = threadIdx.x;
    if (j >= T || d >= head_dim) return;
    int t = t0 + j;
    const uint8_t* pg = kv_pages[t >> KV_PAGE_SHIFT] + (size_t)q_idx * KV_TQ4_LAYER_STRIDE;
    int off_t = t & KV_PAGE_MASK;
    int g = d >> 5, lane = d & 31;
    size_t boff = ((size_t)off_t * n_head_kv + hkv) * 128 + g * 16 + (lane & 15);
    size_t soff = ((size_t)off_t * n_head_kv + hkv) * 8 + g;
    uint8_t pk = __ldg(&(pg + KV_TQ4_KDATA_OFF)[boff]);
    uint8_t pv = __ldg(&(pg + KV_TQ4_VDATA_OFF)[boff]);
    float ks = __half2float(__ldg(&reinterpret_cast<const __half*>(pg + KV_TQ4_KSCALE_OFF)[soff]));
    float vs = __half2float(__ldg(&reinterpret_cast<const __half*>(pg + KV_TQ4_VSCALE_OFF)[soff]));
    size_t dst = (size_t)j * head_dim + d;
    K_tile[dst] = __float2half((float)(((lane >= 16) ? (pk >> 4) : (pk & 0x0F)) - 8) * ks);
    V_tile[dst] = __float2half((float)(((lane >= 16) ? (pv >> 4) : (pv & 0x0F)) - 8) * vs);
}

__global__ void dequant_kv_tile_paged_seal2_rot_to_fp16_kernel(
    uint8_t* const* __restrict__ kv_pages, int q_idx,
    __half* __restrict__ K_tile, __half* __restrict__ V_tile,
    int t0, int T, int hkv, int n_head_kv, int head_dim)
{
    int j = blockIdx.x, d = threadIdx.x;
    if (j >= T || d >= head_dim) return;
    int t = t0 + j;
    const uint8_t* pg = kv_pages[t >> KV_PAGE_SHIFT] + (size_t)q_idx * KV_SEAL2_LAYER_STRIDE;
    int off_t = t & KV_PAGE_MASK;
    int g = d >> 5, lane = d & 31;
    int sh = (lane >> 3) * 2;
    size_t boff = ((size_t)off_t * n_head_kv + hkv) * 64 + g * 8 + (lane & 7);
    size_t soff = ((size_t)off_t * n_head_kv + hkv) * 8 + g;
    uint8_t pk = __ldg(&(pg + KV_SEAL2_KDATA_OFF)[boff]);
    uint8_t pv = __ldg(&(pg + KV_SEAL2_VDATA_OFF)[boff]);
    float ks = __half2float(__ldg(&reinterpret_cast<const __half*>(pg + KV_SEAL2_KSCALE_OFF)[soff]));
    float vs = __half2float(__ldg(&reinterpret_cast<const __half*>(pg + KV_SEAL2_VSCALE_OFF)[soff]));
    size_t dst = (size_t)j * head_dim + d;
    K_tile[dst] = __float2half(dequant_lloyd2((pk >> sh) & 3) * ks);
    V_tile[dst] = __float2half(dequant_lloyd2((pv >> sh) & 3) * vs);
}

// GQA-Shared Batched FlashDecoding on WHT-rotated tq4 or seal2 KV (ZERO WHT inside the t loop!!)
template<int B, int MODE> // MODE 0 = tq4, MODE 1 = seal2
__global__ void gqa_flash_decode_paged_rot_kernel(
    const float* __restrict__ Q,
    uint8_t* const* __restrict__ kv_pages, int q_idx,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int pos0, int n_splits, int n_head_kv, int head_dim, float kq_scale,
    int sparse_stride = 1)
{
    constexpr int G = 8;
    constexpr int NQ = B * G;
    int hkv = blockIdx.x, sp = blockIdx.y, tid = threadIdx.x;
    int lane = tid & 31, wid = tid >> 5;

    int max_seq = pos0 + B;
    int chunk = (max_seq + n_splits - 1) / n_splits;
    int t0 = sp * chunk;
    int t1 = min(max_seq, t0 + chunk);

    float q_reg[NQ];
    float acc_o[NQ];
    #pragma unroll
    for (int b = 0; b < B; ++b) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            int q = b * G + g;
            // Rotate Q ONCE into WHT domain so dot(Q_rot, K_rot) == dot(Q, K) with ZERO per-step WHT!
            q_reg[q] = wht32_warp(Q[((size_t)b * 16 + (hkv * G + g)) * head_dim + tid], lane);
            acc_o[q] = 0.0f;
        }
    }

    __shared__ float s_dot[NQ][8];
    __shared__ float s_m[NQ], s_l[NQ], s_alpha[NQ], s_p[NQ];
    if (tid < NQ) { s_m[tid] = -FLT_MAX; s_l[tid] = 0.0f; }
    __syncthreads();

    constexpr size_t LSTRIDE = (MODE == 0) ? KV_TQ4_LAYER_STRIDE : KV_SEAL2_LAYER_STRIDE;
    int cur_pg_id = -1;
    const uint8_t* pg = nullptr;
    for (int t = t0; t < t1; ++t) {
        // Optional Sparse QSA fast-path for ultra-long contexts (>16K): keep sink (0..511) & local tail (last 4096) dense, stride middle!
        if (sparse_stride > 1 && t >= 512 && t < max_seq - 4096 && ((t & (sparse_stride - 1)) != 0)) continue;
        int pg_id = t >> KV_PAGE_SHIFT;
        if (pg_id != cur_pg_id) {
            cur_pg_id = pg_id;
            pg = kv_pages[pg_id] + (size_t)q_idx * LSTRIDE;
        }
        int off_t = t & KV_PAGE_MASK;
        size_t soff = ((size_t)off_t * n_head_kv + hkv) * 8 + wid;
        float kv, vv;
        if constexpr (MODE == 0) {
            size_t boff = ((size_t)off_t * n_head_kv + hkv) * 128 + wid * 16 + (lane & 15);
            uint8_t pk = __ldg(&(pg + KV_TQ4_KDATA_OFF)[boff]);
            uint8_t pv = __ldg(&(pg + KV_TQ4_VDATA_OFF)[boff]);
            float ks = __half2float(__ldg(&reinterpret_cast<const __half*>(pg + KV_TQ4_KSCALE_OFF)[soff]));
            float vs = __half2float(__ldg(&reinterpret_cast<const __half*>(pg + KV_TQ4_VSCALE_OFF)[soff]));
            kv = (float)(((lane >= 16) ? (pk >> 4) : (pk & 0x0F)) - 8) * ks;
            vv = (float)(((lane >= 16) ? (pv >> 4) : (pv & 0x0F)) - 8) * vs;
        } else {
            int sh = (lane >> 3) * 2;
            size_t boff = ((size_t)off_t * n_head_kv + hkv) * 64 + wid * 8 + (lane & 7);
            uint8_t pk = __ldg(&(pg + KV_SEAL2_KDATA_OFF)[boff]);
            uint8_t pv = __ldg(&(pg + KV_SEAL2_VDATA_OFF)[boff]);
            float ks = __half2float(__ldg(&reinterpret_cast<const __half*>(pg + KV_SEAL2_KSCALE_OFF)[soff]));
            float vs = __half2float(__ldg(&reinterpret_cast<const __half*>(pg + KV_SEAL2_VSCALE_OFF)[soff]));
            kv = dequant_lloyd2((pk >> sh) & 3) * ks;
            vv = dequant_lloyd2((pv >> sh) & 3) * vs;
        }

        #pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float prod = warp_reduce_sum(q_reg[q] * kv);
            if (lane == 0) s_dot[q][wid] = prod;
        }
        __syncthreads();

        if (tid < NQ) {
            int b = tid >> 3;
            if (t <= pos0 + b) {
                float sc = (s_dot[tid][0] + s_dot[tid][1] + s_dot[tid][2] + s_dot[tid][3] +
                            s_dot[tid][4] + s_dot[tid][5] + s_dot[tid][6] + s_dot[tid][7]) * kq_scale;
                float m_old = s_m[tid];
                float m_new = fmaxf(m_old, sc);
                float alpha = (m_old > -1e30f) ? expf(m_old - m_new) : 0.0f;
                float p = expf(sc - m_new);
                s_l[tid] = s_l[tid] * alpha + p;
                s_m[tid] = m_new;
                s_alpha[tid] = alpha;
                s_p[tid] = p;
            } else {
                s_alpha[tid] = 1.0f;
                s_p[tid] = 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int q = 0; q < NQ; ++q) acc_o[q] = acc_o[q] * s_alpha[q] + s_p[q] * vv;
    }

    #pragma unroll
    for (int b = 0; b < B; ++b) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            int q = b * G + g;
            int hq = hkv * G + g;
            size_t slot = ((size_t)b * 16 + hq) * n_splits + sp;
            // Inverse-WHT ONCE at the end of the split (WHT is linear -> exact!)
            partial_o[slot * head_dim + tid] = iwht32_warp(acc_o[q], lane);
            if (tid == 0) {
                partial_m[slot] = s_m[q];
                partial_l[slot] = s_l[q];
            }
        }
    }
}

// Store K (INT8 per-head) + V (4-bit per-32-elem group) into Paged Elastic KV Cache
// Grid = dim3(n_head_kv=2, B), Block = 256 (8 warps = 8 V groups of 32!)
__global__ void store_kv_paged_k8v4_batched_kernel(
    const float* __restrict__ K, const float* __restrict__ V,
    uint8_t* const* __restrict__ kv_pages, int q_idx,
    int pos0, int B, int n_head_kv, int head_dim)
{
    int hkv = blockIdx.x;
    int b   = blockIdx.y;
    int tid = threadIdx.x;
    if (b >= B || hkv >= n_head_kv || tid >= head_dim) return;

    int lane = tid & 31;
    int wid  = tid >> 5; // 0..7 = V group index!
    int kv_dim = n_head_kv * head_dim;
    size_t src = (size_t)b * kv_dim + hkv * head_dim + tid;
    float kv = K[src];
    float vv = V[src];

    // 1. K: block-wide max reduction -> symmetric INT8 per head
    __shared__ float sk[8];
    float km = fabsf(kv);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) km = fmaxf(km, __shfl_down_sync(0xffffffff, km, off));
    if (lane == 0) sk[wid] = km;
    __syncthreads();
    if (wid == 0) {
        float bkm = (lane < 8) ? sk[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) bkm = fmaxf(bkm, __shfl_down_sync(0xffffffff, bkm, off));
        if (lane == 0) sk[0] = bkm;
    }
    __syncthreads();

    int pos = pos0 + b;
    uint8_t* pg = kv_pages[pos >> KV_PAGE_SHIFT] + (size_t)q_idx * KV_K8V4_LAYER_STRIDE;
    int off_t = pos & KV_PAGE_MASK;

    float kmax = sk[0];
    float ks = kmax / 127.0f;
    float ki = (kmax > 0.0f) ? (127.0f / kmax) : 0.0f;
    int8_t* K_cache = reinterpret_cast<int8_t*>(pg + KV_K8V4_KDATA_OFF);
    __half* K_scale = reinterpret_cast<__half*>(pg + KV_K8V4_KSCALE_OFF);
    K_cache[(size_t)off_t * kv_dim + hkv * head_dim + tid] = (int8_t)max(-127, min(127, __float2int_rn(kv * ki)));
    if (tid == 0) K_scale[(size_t)off_t * n_head_kv + hkv] = __float2half(ks);

    // 2. V: warp-only max reduction -> symmetric 4-bit [-7..+7] (+8 bias) per 32-elem group!
    float vmax = fabsf(vv);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffff, vmax, off));
    float vs = vmax / 7.0f;
    float vi = (vmax > 0.0f) ? (7.0f / vmax) : 0.0f;
    int qv = max(-7, min(7, __float2int_rn(vv * vi))) + 8; // [1..15]
    int qv_hi = __shfl_down_sync(0xffffffff, qv, 16);
    if (lane < 16) {
        uint8_t* V_cache = pg + KV_K8V4_VDATA_OFF;
        V_cache[((size_t)off_t * n_head_kv + hkv) * 128 + wid * 16 + lane] = (uint8_t)(qv | (qv_hi << 4));
    }
    if (lane == 0) {
        __half* V_scale = reinterpret_cast<__half*>(pg + KV_K8V4_VSCALE_OFF);
        V_scale[((size_t)off_t * n_head_kv + hkv) * 8 + wid] = __float2half(vs);
    }
}

// Store K,V (INT8 per-head) into Paged Elastic KV Cache
__global__ void store_kv_paged_int8_batched_kernel(
    const float* __restrict__ K, const float* __restrict__ V,
    uint8_t* const* __restrict__ kv_pages, int q_idx,
    int pos0, int B, int n_head_kv, int head_dim)
{
    int hkv = blockIdx.x;
    int b   = blockIdx.y;
    int tid = threadIdx.x;
    if (b >= B || hkv >= n_head_kv || tid >= head_dim) return;

    int lane = tid & 31;
    int wid  = tid >> 5;
    int kv_dim = n_head_kv * head_dim;
    size_t src = (size_t)b * kv_dim + hkv * head_dim + tid;
    float kv = K[src];
    float vv = V[src];

    __shared__ float sk[8], sv[8];
    float km = fabsf(kv), vm = fabsf(vv);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        km = fmaxf(km, __shfl_down_sync(0xffffffff, km, off));
        vm = fmaxf(vm, __shfl_down_sync(0xffffffff, vm, off));
    }
    if (lane == 0) { sk[wid] = km; sv[wid] = vm; }
    __syncthreads();
    if (wid == 0) {
        float bkm = (lane < 8) ? sk[lane] : 0.0f;
        float bvm = (lane < 8) ? sv[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            bkm = fmaxf(bkm, __shfl_down_sync(0xffffffff, bkm, off));
            bvm = fmaxf(bvm, __shfl_down_sync(0xffffffff, bvm, off));
        }
        if (lane == 0) { sk[0] = bkm; sv[0] = bvm; }
    }
    __syncthreads();

    int pos = pos0 + b;
    uint8_t* pg = kv_pages[pos >> KV_PAGE_SHIFT] + (size_t)q_idx * KV_INT8_LAYER_STRIDE;
    int off_t = pos & KV_PAGE_MASK;

    float kmax = sk[0], vmax = sv[0];
    float ks = kmax / 127.0f, ki = (kmax > 0.0f) ? (127.0f / kmax) : 0.0f;
    float vs = vmax / 127.0f, vi = (vmax > 0.0f) ? (127.0f / vmax) : 0.0f;

    int8_t* K_cache = reinterpret_cast<int8_t*>(pg + KV_INT8_KDATA_OFF);
    int8_t* V_cache = reinterpret_cast<int8_t*>(pg + KV_INT8_VDATA_OFF);
    __half* K_scale = reinterpret_cast<__half*>(pg + KV_INT8_KSCALE_OFF);
    __half* V_scale = reinterpret_cast<__half*>(pg + KV_INT8_VSCALE_OFF);

    size_t dst = (size_t)off_t * kv_dim + hkv * head_dim + tid;
    K_cache[dst] = (int8_t)max(-127, min(127, __float2int_rn(kv * ki)));
    V_cache[dst] = (int8_t)max(-127, min(127, __float2int_rn(vv * vi)));
    if (tid == 0) {
        size_t s_idx = (size_t)off_t * n_head_kv + hkv;
        K_scale[s_idx] = __float2half(ks);
        V_scale[s_idx] = __float2half(vs);
    }
}

// Dequantize one KV head tile [t0..t0+T-1, 256] from Paged k8v4 KV Cache -> FP16 [T, 256]
__global__ void dequant_kv_tile_paged_k8v4_to_fp16_kernel(
    uint8_t* const* __restrict__ kv_pages, int q_idx,
    __half* __restrict__ K_tile, __half* __restrict__ V_tile,
    int t0, int T, int hkv, int n_head_kv, int head_dim)
{
    int j = blockIdx.x;
    int d = threadIdx.x;
    if (j >= T || d >= head_dim) return;
    int t = t0 + j;
    const uint8_t* pg = kv_pages[t >> KV_PAGE_SHIFT] + (size_t)q_idx * KV_K8V4_LAYER_STRIDE;
    int off_t = t & KV_PAGE_MASK;

    const int8_t*  K_cache = reinterpret_cast<const int8_t*>(pg + KV_K8V4_KDATA_OFF);
    const __half*  K_scale = reinterpret_cast<const __half*>(pg + KV_K8V4_KSCALE_OFF);
    const uint8_t* V_cache = pg + KV_K8V4_VDATA_OFF;
    const __half*  V_scale = reinterpret_cast<const __half*>(pg + KV_K8V4_VSCALE_OFF);

    float ks = __half2float(K_scale[(size_t)off_t * n_head_kv + hkv]);
    float kv = (float)K_cache[(size_t)off_t * (n_head_kv * head_dim) + hkv * head_dim + d] * ks;

    int g = d >> 5;
    int lane = d & 31;
    uint8_t packed = V_cache[((size_t)off_t * n_head_kv + hkv) * 128 + g * 16 + (lane & 15)];
    int qv = (lane >= 16) ? (packed >> 4) : (packed & 0x0F);
    float vs = __half2float(V_scale[((size_t)off_t * n_head_kv + hkv) * 8 + g]);
    float vv = (float)(qv - 8) * vs;

    size_t dst = (size_t)j * head_dim + d;
    K_tile[dst] = __float2half(kv);
    V_tile[dst] = __float2half(vv);
}

// Dequantize one KV head tile [t0..t0+T-1, 256] from Paged INT8 KV Cache -> FP16 [T, 256]
__global__ void dequant_kv_tile_paged_int8_to_fp16_kernel(
    uint8_t* const* __restrict__ kv_pages, int q_idx,
    __half* __restrict__ K_tile, __half* __restrict__ V_tile,
    int t0, int T, int hkv, int n_head_kv, int head_dim)
{
    int j = blockIdx.x;
    int d = threadIdx.x;
    if (j >= T || d >= head_dim) return;
    int t = t0 + j;
    const uint8_t* pg = kv_pages[t >> KV_PAGE_SHIFT] + (size_t)q_idx * KV_INT8_LAYER_STRIDE;
    int off_t = t & KV_PAGE_MASK;

    const int8_t* K_cache = reinterpret_cast<const int8_t*>(pg + KV_INT8_KDATA_OFF);
    const __half* K_scale = reinterpret_cast<const __half*>(pg + KV_INT8_KSCALE_OFF);
    const int8_t* V_cache = reinterpret_cast<const int8_t*>(pg + KV_INT8_VDATA_OFF);
    const __half* V_scale = reinterpret_cast<const __half*>(pg + KV_INT8_VSCALE_OFF);

    size_t s_idx = (size_t)off_t * n_head_kv + hkv;
    float ks = __half2float(K_scale[s_idx]);
    float vs = __half2float(V_scale[s_idx]);
    size_t src = (size_t)off_t * (n_head_kv * head_dim) + hkv * head_dim + d;
    size_t dst = (size_t)j * head_dim + d;
    K_tile[dst] = __float2half((float)K_cache[src] * ks);
    V_tile[dst] = __float2half((float)V_cache[src] * vs);
}

// GQA-Shared Batched FlashDecoding on Paged Elastic k8v4 KV Cache (22% less KV bandwidth!)
template<int B>
__global__ void gqa_flash_decode_paged_k8v4_kernel(
    const float* __restrict__ Q,
    uint8_t* const* __restrict__ kv_pages, int q_idx,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int pos0, int n_splits, int n_head_kv, int head_dim, float kq_scale)
{
    constexpr int G = 8;
    constexpr int NQ = B * G;
    int hkv = blockIdx.x;
    int sp  = blockIdx.y;
    int tid = threadIdx.x; // 0..255
    int lane = tid & 31;
    int wid  = tid >> 5;   // 0..7 = V group!
    int v_byte_off = wid * 16 + (lane & 15);
    bool v_hi = (lane >= 16);
    int kv_dim = n_head_kv * head_dim;

    int max_seq = pos0 + B;
    int chunk = (max_seq + n_splits - 1) / n_splits;
    int t0 = sp * chunk;
    int t1 = min(max_seq, t0 + chunk);

    float q_reg[NQ];
    float acc_o[NQ];
    #pragma unroll
    for (int b = 0; b < B; ++b) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            int q = b * G + g;
            q_reg[q] = Q[((size_t)b * 16 + (hkv * G + g)) * head_dim + tid];
            acc_o[q] = 0.0f;
        }
    }

    __shared__ float s_dot[NQ][8];
    __shared__ float s_m[NQ];
    __shared__ float s_l[NQ];
    __shared__ float s_alpha[NQ];
    __shared__ float s_p[NQ];

    if (tid < NQ) { s_m[tid] = -FLT_MAX; s_l[tid] = 0.0f; }
    __syncthreads();

    int cur_pg_id = -1;
    const uint8_t* pg = nullptr;
    for (int t = t0; t < t1; ++t) {
        int pg_id = t >> KV_PAGE_SHIFT;
        if (pg_id != cur_pg_id) {
            cur_pg_id = pg_id;
            pg = kv_pages[pg_id] + (size_t)q_idx * KV_K8V4_LAYER_STRIDE;
        }
        int off_t = t & KV_PAGE_MASK;
        const int8_t*  K_cache = reinterpret_cast<const int8_t*>(pg + KV_K8V4_KDATA_OFF);
        const __half*  K_scale = reinterpret_cast<const __half*>(pg + KV_K8V4_KSCALE_OFF);
        const uint8_t* V_cache = pg + KV_K8V4_VDATA_OFF;
        const __half*  V_scale = reinterpret_cast<const __half*>(pg + KV_K8V4_VSCALE_OFF);

        float ks = __half2float(K_scale[(size_t)off_t * n_head_kv + hkv]);
        float kv = (float)K_cache[(size_t)off_t * kv_dim + hkv * head_dim + tid] * ks;

        uint8_t packed = V_cache[((size_t)off_t * n_head_kv + hkv) * 128 + v_byte_off];
        int qv = v_hi ? (packed >> 4) : (packed & 0x0F);
        float vs = __half2float(V_scale[((size_t)off_t * n_head_kv + hkv) * 8 + wid]);
        float vv = (float)(qv - 8) * vs;

        #pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float prod = warp_reduce_sum(q_reg[q] * kv);
            if (lane == 0) s_dot[q][wid] = prod;
        }
        __syncthreads();

        if (tid < NQ) {
            int b = tid >> 3;
            if (t <= pos0 + b) {
                float sc = (s_dot[tid][0] + s_dot[tid][1] + s_dot[tid][2] + s_dot[tid][3] +
                            s_dot[tid][4] + s_dot[tid][5] + s_dot[tid][6] + s_dot[tid][7]) * kq_scale;
                float m_old = s_m[tid];
                float m_new = fmaxf(m_old, sc);
                float alpha = (m_old > -1e30f) ? expf(m_old - m_new) : 0.0f;
                float p = expf(sc - m_new);
                s_l[tid] = s_l[tid] * alpha + p;
                s_m[tid] = m_new;
                s_alpha[tid] = alpha;
                s_p[tid] = p;
            } else {
                s_alpha[tid] = 1.0f;
                s_p[tid] = 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int q = 0; q < NQ; ++q) {
            acc_o[q] = acc_o[q] * s_alpha[q] + s_p[q] * vv;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int b = 0; b < B; ++b) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            int q = b * G + g;
            int hq = hkv * G + g;
            size_t slot = ((size_t)b * 16 + hq) * n_splits + sp;
            partial_o[slot * head_dim + tid] = acc_o[q];
            if (tid == 0) {
                partial_m[slot] = s_m[q];
                partial_l[slot] = s_l[q];
            }
        }
    }
}

// GQA-Shared Batched FlashDecoding on Paged Elastic INT8 KV Cache
template<int B>
__global__ void gqa_flash_decode_paged_int8_kernel(
    const float* __restrict__ Q,
    uint8_t* const* __restrict__ kv_pages, int q_idx,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int pos0, int n_splits, int n_head_kv, int head_dim, float kq_scale)
{
    constexpr int G = 8;
    constexpr int NQ = B * G;
    int hkv = blockIdx.x;
    int sp  = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid  = tid >> 5;
    int kv_dim = n_head_kv * head_dim;

    int max_seq = pos0 + B;
    int chunk = (max_seq + n_splits - 1) / n_splits;
    int t0 = sp * chunk;
    int t1 = min(max_seq, t0 + chunk);

    float q_reg[NQ];
    float acc_o[NQ];
    #pragma unroll
    for (int b = 0; b < B; ++b) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            int q = b * G + g;
            q_reg[q] = Q[((size_t)b * 16 + (hkv * G + g)) * head_dim + tid];
            acc_o[q] = 0.0f;
        }
    }

    __shared__ float s_dot[NQ][8];
    __shared__ float s_m[NQ];
    __shared__ float s_l[NQ];
    __shared__ float s_alpha[NQ];
    __shared__ float s_p[NQ];

    if (tid < NQ) { s_m[tid] = -FLT_MAX; s_l[tid] = 0.0f; }
    __syncthreads();

    int cur_pg_id = -1;
    const uint8_t* pg = nullptr;
    for (int t = t0; t < t1; ++t) {
        int pg_id = t >> KV_PAGE_SHIFT;
        if (pg_id != cur_pg_id) {
            cur_pg_id = pg_id;
            pg = kv_pages[pg_id] + (size_t)q_idx * KV_INT8_LAYER_STRIDE;
        }
        int off_t = t & KV_PAGE_MASK;
        const int8_t* K_cache = reinterpret_cast<const int8_t*>(pg + KV_INT8_KDATA_OFF);
        const __half* K_scale = reinterpret_cast<const __half*>(pg + KV_INT8_KSCALE_OFF);
        const int8_t* V_cache = reinterpret_cast<const int8_t*>(pg + KV_INT8_VDATA_OFF);
        const __half* V_scale = reinterpret_cast<const __half*>(pg + KV_INT8_VSCALE_OFF);

        size_t s_idx = (size_t)off_t * n_head_kv + hkv;
        float ks = __half2float(K_scale[s_idx]);
        float vs = __half2float(V_scale[s_idx]);
        size_t base = (size_t)off_t * kv_dim + hkv * head_dim;
        float kv = (float)K_cache[base + tid] * ks;
        float vv = (float)V_cache[base + tid] * vs;

        #pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float prod = warp_reduce_sum(q_reg[q] * kv);
            if (lane == 0) s_dot[q][wid] = prod;
        }
        __syncthreads();

        if (tid < NQ) {
            int b = tid >> 3;
            if (t <= pos0 + b) {
                float sc = (s_dot[tid][0] + s_dot[tid][1] + s_dot[tid][2] + s_dot[tid][3] +
                            s_dot[tid][4] + s_dot[tid][5] + s_dot[tid][6] + s_dot[tid][7]) * kq_scale;
                float m_old = s_m[tid];
                float m_new = fmaxf(m_old, sc);
                float alpha = (m_old > -1e30f) ? expf(m_old - m_new) : 0.0f;
                float p = expf(sc - m_new);
                s_l[tid] = s_l[tid] * alpha + p;
                s_m[tid] = m_new;
                s_alpha[tid] = alpha;
                s_p[tid] = p;
            } else {
                s_alpha[tid] = 1.0f;
                s_p[tid] = 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int q = 0; q < NQ; ++q) {
            acc_o[q] = acc_o[q] * s_alpha[q] + s_p[q] * vv;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int b = 0; b < B; ++b) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            int q = b * G + g;
            int hq = hkv * G + g;
            size_t slot = ((size_t)b * 16 + hq) * n_splits + sp;
            partial_o[slot * head_dim + tid] = acc_o[q];
            if (tid == 0) {
                partial_m[slot] = s_m[q];
                partial_l[slot] = s_l[q];
            }
        }
    }
}

// Dequantize one KV head tile [t0..t0+T-1, 256] from INT8 KV Cache -> contiguous FP16 [T, 256] for Tensor-Core Prefill!
// Grid = T, Block = 256
__global__ void dequant_kv_tile_int8_to_fp16_kernel(
    const int8_t* __restrict__ K_cache, const __half* __restrict__ K_scale,
    const int8_t* __restrict__ V_cache, const __half* __restrict__ V_scale,
    __half* __restrict__ K_tile, __half* __restrict__ V_tile,
    int t0, int T, int hkv, int n_head_kv, int head_dim)
{
    int j = blockIdx.x;
    int d = threadIdx.x;
    if (j >= T || d >= head_dim) return;
    int t = t0 + j;
    size_t s_idx = (size_t)t * n_head_kv + hkv;
    float ks = __half2float(K_scale[s_idx]);
    float vs = __half2float(V_scale[s_idx]);
    size_t src = (size_t)t * (n_head_kv * head_dim) + hkv * head_dim + d;
    size_t dst = (size_t)j * head_dim + d;
    K_tile[dst] = __float2half((float)K_cache[src] * ks);
    V_tile[dst] = __float2half((float)V_cache[src] * vs);
}

// v0.8 GQA-Shared Batched FlashDecoding on INT8 KV Cache (32x less VRAM traffic than v0.7!)
template<int B>
__global__ void gqa_flash_decode_shared_kv_int8_kernel(
    const float* __restrict__ Q,         // [B, 16, 256]
    const int8_t* __restrict__ K_cache,  // [max_ctx, 2, 256]
    const __half* __restrict__ K_scale,  // [max_ctx, 2]
    const int8_t* __restrict__ V_cache,  // [max_ctx, 2, 256]
    const __half* __restrict__ V_scale,  // [max_ctx, 2]
    float* __restrict__ partial_o,       // [B, 16, n_splits, 256]
    float* __restrict__ partial_m,       // [B, 16, n_splits]
    float* __restrict__ partial_l,       // [B, 16, n_splits]
    int pos0, int n_splits, int n_head_kv, int head_dim, float kq_scale)
{
    constexpr int G = 8;
    constexpr int NQ = B * G;
    int hkv = blockIdx.x;
    int sp  = blockIdx.y;
    int tid = threadIdx.x; // 0..255
    int lane = tid & 31;
    int wid  = tid >> 5;
    int kv_dim = n_head_kv * head_dim;

    int max_seq = pos0 + B;
    int chunk = (max_seq + n_splits - 1) / n_splits;
    int t0 = sp * chunk;
    int t1 = min(max_seq, t0 + chunk);

    float q_reg[NQ];
    float acc_o[NQ];
    #pragma unroll
    for (int b = 0; b < B; ++b) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            int q = b * G + g;
            q_reg[q] = Q[((size_t)b * 16 + (hkv * G + g)) * head_dim + tid];
            acc_o[q] = 0.0f;
        }
    }

    __shared__ float s_dot[NQ][8];
    __shared__ float s_m[NQ];
    __shared__ float s_l[NQ];
    __shared__ float s_alpha[NQ];
    __shared__ float s_p[NQ];

    if (tid < NQ) { s_m[tid] = -FLT_MAX; s_l[tid] = 0.0f; }
    __syncthreads();

    for (int t = t0; t < t1; ++t) {
        size_t s_idx = (size_t)t * n_head_kv + hkv;
        float ks = __half2float(K_scale[s_idx]);
        float vs = __half2float(V_scale[s_idx]);
        size_t base = (size_t)t * kv_dim + hkv * head_dim;
        float kv = (float)K_cache[base + tid] * ks;
        float vv = (float)V_cache[base + tid] * vs;

        #pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float prod = warp_reduce_sum(q_reg[q] * kv);
            if (lane == 0) s_dot[q][wid] = prod;
        }
        __syncthreads();

        if (tid < NQ) {
            int b = tid >> 3;
            if (t <= pos0 + b) {
                float sc = (s_dot[tid][0] + s_dot[tid][1] + s_dot[tid][2] + s_dot[tid][3] +
                            s_dot[tid][4] + s_dot[tid][5] + s_dot[tid][6] + s_dot[tid][7]) * kq_scale;
                float m_old = s_m[tid];
                float m_new = fmaxf(m_old, sc);
                float alpha = (m_old > -1e30f) ? expf(m_old - m_new) : 0.0f;
                float p = expf(sc - m_new);
                s_l[tid] = s_l[tid] * alpha + p;
                s_m[tid] = m_new;
                s_alpha[tid] = alpha;
                s_p[tid] = p;
            } else {
                s_alpha[tid] = 1.0f;
                s_p[tid] = 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int q = 0; q < NQ; ++q) {
            acc_o[q] = acc_o[q] * s_alpha[q] + s_p[q] * vv;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int b = 0; b < B; ++b) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            int q = b * G + g;
            int hq = hkv * G + g;
            size_t slot = ((size_t)b * 16 + hq) * n_splits + sp;
            partial_o[slot * head_dim + tid] = acc_o[q];
            if (tid == 0) {
                partial_m[slot] = s_m[q];
                partial_l[slot] = s_l[q];
            }
        }
    }
}

__global__ void store_kv_f16_batched_kernel(const float* __restrict__ K, const float* __restrict__ V,
                                            __half* __restrict__ K_cache, __half* __restrict__ V_cache,
                                            int pos0, int B, int kv_dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (i >= kv_dim || b >= B) return;
    size_t dst = (size_t)(pos0 + b) * kv_dim + i;
    size_t src = (size_t)b * kv_dim + i;
    K_cache[dst] = __float2half(K[src]);
    V_cache[dst] = __float2half(V[src]);
}

// FlashDecoding Split-K Stage 1: Grid = (n_head=16, n_splits), Block = 256 threads
// Saturates all 58 SMs of RTX 4080 during long-context decode!
__global__ void gqa_flash_decode_split_kernel(
    const float* __restrict__ Q,        // [16, 256]
    const __half* __restrict__ K_cache, // [max_ctx, 2, 256]
    const __half* __restrict__ V_cache, // [max_ctx, 2, 256]
    float* __restrict__ partial_o,      // [16, n_splits, 256]
    float* __restrict__ partial_m,      // [16, n_splits]
    float* __restrict__ partial_l,      // [16, n_splits]
    int seq_len, int n_splits, int n_head_kv, int head_dim, float kq_scale)
{
    int hq = blockIdx.x;
    int sp = blockIdx.y;
    int hkv = hq / (16 / n_head_kv);
    int tid = threadIdx.x;
    int kv_dim = n_head_kv * head_dim;

    int chunk = (seq_len + n_splits - 1) / n_splits;
    int t0 = sp * chunk;
    int t1 = min(seq_len, t0 + chunk);

    float q_val = Q[hq * head_dim + tid];
    float acc_o = 0.0f;
    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    __shared__ float smem[8];
    int lane = tid & 31;
    int wid  = tid >> 5;

    for (int t = t0; t < t1; ++t) {
        size_t base = (size_t)t * kv_dim + hkv * head_dim;
        float k_val = __half2float(K_cache[base + tid]);
        float prod = warp_reduce_sum(q_val * k_val);
        if (lane == 0) smem[wid] = prod;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? smem[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) smem[0] = v * kq_scale;
        }
        __syncthreads();
        float score = smem[0];

        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        acc_o = acc_o * alpha + p * __half2float(V_cache[base + tid]);
        m_i = m_new;
    }

    partial_o[((size_t)hq * n_splits + sp) * head_dim + tid] = acc_o;
    if (tid == 0) {
        partial_m[hq * n_splits + sp] = m_i;
        partial_l[hq * n_splits + sp] = l_i;
    }
}

// FlashDecoding Split-K Stage 2: Combine splits + apply sigmoid(gate), Grid = (16), Block = 256
__global__ void gqa_flash_decode_reduce_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_splits, int head_dim)
{
    int hq = blockIdx.x;
    int tid = threadIdx.x;

    float m_global = -FLT_MAX;
    for (int sp = 0; sp < n_splits; ++sp) {
        m_global = fmaxf(m_global, partial_m[hq * n_splits + sp]);
    }
    float l_global = 0.0f;
    float o_global = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float l_s = partial_l[hq * n_splits + sp];
        if (l_s == 0.0f) continue;
        float w = expf(partial_m[hq * n_splits + sp] - m_global);
        l_global += l_s * w;
        o_global += partial_o[((size_t)hq * n_splits + sp) * head_dim + tid] * w;
    }
    float attn_val = (l_global > 0.0f) ? (o_global / l_global) : 0.0f;
    out[hq * head_dim + tid] = attn_val * sigmoid_f(gate[hq * head_dim + tid]);
}

// Batched Causal GQA Attention for Prefill: Grid = (16, B), Block = 256 threads
// For B=128 -> 2048 blocks, completely saturates all 58 SMs!
__global__ void gqa_attn_prefill_gated_kernel(
    const float* __restrict__ Q,        // [B, 16, 256]
    const float* __restrict__ gate,     // [B, 16, 256]
    const __half* __restrict__ K_cache, // [max_ctx, 2, 256]
    const __half* __restrict__ V_cache, // [max_ctx, 2, 256]
    float* __restrict__ out,            // [B, 16, 256]
    int pos0, int B, int n_head_kv, int head_dim, float kq_scale)
{
    int hq = blockIdx.x;
    int b  = blockIdx.y;
    if (b >= B) return;
    int hkv = hq / (16 / n_head_kv);
    int tid = threadIdx.x;
    int kv_dim = n_head_kv * head_dim;
    int seq_len = pos0 + b + 1;

    size_t q_off = ((size_t)b * 16 + hq) * head_dim + tid;
    float q_val = Q[q_off];
    float acc_o = 0.0f;
    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    __shared__ float smem[8];
    int lane = tid & 31;
    int wid  = tid >> 5;

    for (int t = 0; t < seq_len; ++t) {
        size_t base = (size_t)t * kv_dim + hkv * head_dim;
        float k_val = __half2float(K_cache[base + tid]);
        float prod = warp_reduce_sum(q_val * k_val);
        if (lane == 0) smem[wid] = prod;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? smem[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) smem[0] = v * kq_scale;
        }
        __syncthreads();
        float score = smem[0];

        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        acc_o = acc_o * alpha + p * __half2float(V_cache[base + tid]);
        m_i = m_new;
    }

    out[q_off] = (acc_o / l_i) * sigmoid_f(gate[q_off]);
}

// ============================================================================
// v0.7.1 GQA-Shared Batched FlashDecoding (reads K & V ONCE for all 8 Q-heads x B tokens = 16x less VRAM!)
// ============================================================================
// Grid = (n_head_kv=2, n_splits), Block = 256 threads
// partial_o: [B, 16, n_splits, 256], partial_m/l: [B, 16, n_splits]
template<int B>
__global__ void gqa_flash_decode_shared_kv_kernel(
    const float* __restrict__ Q,        // [B, 16, 256]
    const __half* __restrict__ K_cache, // [max_ctx, 2, 256]
    const __half* __restrict__ V_cache, // [max_ctx, 2, 256]
    float* __restrict__ partial_o,      // [B, 16, n_splits, 256]
    float* __restrict__ partial_m,      // [B, 16, n_splits]
    float* __restrict__ partial_l,      // [B, 16, n_splits]
    int pos0, int n_splits, int n_head_kv, int head_dim, float kq_scale)
{
    constexpr int G = 8;
    constexpr int NQ = B * G;
    int hkv = blockIdx.x;
    int sp  = blockIdx.y;
    int tid = threadIdx.x; // 0..255
    int lane = tid & 31;
    int wid  = tid >> 5;
    int kv_dim = n_head_kv * head_dim;

    int max_seq = pos0 + B;
    int chunk = (max_seq + n_splits - 1) / n_splits;
    int t0 = sp * chunk;
    int t1 = min(max_seq, t0 + chunk);

    float q_reg[NQ];
    float acc_o[NQ];
    #pragma unroll
    for (int b = 0; b < B; ++b) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            int q = b * G + g;
            q_reg[q] = Q[((size_t)b * 16 + (hkv * G + g)) * head_dim + tid];
            acc_o[q] = 0.0f;
        }
    }

    __shared__ float s_dot[NQ][8];
    __shared__ float s_m[NQ];
    __shared__ float s_l[NQ];
    __shared__ float s_alpha[NQ];
    __shared__ float s_p[NQ];

    if (tid < NQ) { s_m[tid] = -FLT_MAX; s_l[tid] = 0.0f; }
    __syncthreads();

    for (int t = t0; t < t1; ++t) {
        size_t base = (size_t)t * kv_dim + hkv * head_dim;
        float kv = __half2float(K_cache[base + tid]);
        float vv = __half2float(V_cache[base + tid]);

        #pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float prod = warp_reduce_sum(q_reg[q] * kv);
            if (lane == 0) s_dot[q][wid] = prod;
        }
        __syncthreads();

        if (tid < NQ) {
            int b = tid >> 3;
            if (t <= pos0 + b) {
                float sc = (s_dot[tid][0] + s_dot[tid][1] + s_dot[tid][2] + s_dot[tid][3] +
                            s_dot[tid][4] + s_dot[tid][5] + s_dot[tid][6] + s_dot[tid][7]) * kq_scale;
                float m_old = s_m[tid];
                float m_new = fmaxf(m_old, sc);
                float alpha = (m_old > -1e30f) ? expf(m_old - m_new) : 0.0f;
                float p = expf(sc - m_new);
                s_l[tid] = s_l[tid] * alpha + p;
                s_m[tid] = m_new;
                s_alpha[tid] = alpha;
                s_p[tid] = p;
            } else {
                s_alpha[tid] = 1.0f;
                s_p[tid] = 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int q = 0; q < NQ; ++q) {
            acc_o[q] = acc_o[q] * s_alpha[q] + s_p[q] * vv;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int b = 0; b < B; ++b) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            int q = b * G + g;
            int hq = hkv * G + g;
            size_t slot = ((size_t)b * 16 + hq) * n_splits + sp;
            partial_o[slot * head_dim + tid] = acc_o[q];
            if (tid == 0) {
                partial_m[slot] = s_m[q];
                partial_l[slot] = s_l[q];
            }
        }
    }
}

// Grid = dim3(16, B), Block = 256
__global__ void gqa_flash_decode_shared_reduce_kernel(
    const float* __restrict__ partial_o, // [B, 16, n_splits, 256]
    const float* __restrict__ partial_m, // [B, 16, n_splits]
    const float* __restrict__ partial_l, // [B, 16, n_splits]
    const float* __restrict__ gate,      // [B, 16, 256]
    float* __restrict__ out,             // [B, 16, 256]
    int n_splits, int head_dim)
{
    int hq = blockIdx.x;
    int b  = blockIdx.y;
    int tid = threadIdx.x;
    size_t row = (size_t)b * 16 + hq;

    float m_max = -FLT_MAX;
    for (int sp = 0; sp < n_splits; ++sp) {
        float l = partial_l[row * n_splits + sp];
        if (l > 0.0f) m_max = fmaxf(m_max, partial_m[row * n_splits + sp]);
    }
    float o_acc = 0.0f;
    float l_acc = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float l = partial_l[row * n_splits + sp];
        if (l > 0.0f) {
            float w = expf(partial_m[row * n_splits + sp] - m_max);
            o_acc += partial_o[(row * n_splits + sp) * head_dim + tid] * w;
            l_acc += l * w;
        }
    }
    size_t idx = row * head_dim + tid;
    out[idx] = (o_acc / fmaxf(l_acc, 1e-9f)) * sigmoid_f(gate[idx]);
}

// ============================================================================
// v0.7.1 Tiled Tensor-Core QSA Prefill Helper Kernels (100x faster 10K prefill!)
// ============================================================================

// Repack Q[B, 16, 256] (FP32) -> Q_tc[2, B*8, 256] (FP16) grouped by KV head
__global__ void repack_q_for_tc_kernel(const float* __restrict__ Q, __half* __restrict__ Q_tc, int B) {
    int d  = threadIdx.x; // 0..255
    int hq = blockIdx.x;  // 0..15
    int b  = blockIdx.y;  // 0..B-1
    int hkv = hq >> 3;
    int g   = hq & 7;
    int r   = b * 8 + g;
    size_t src = ((size_t)b * 16 + hq) * 256 + d;
    size_t dst = ((size_t)hkv * (B * 8) + r) * 256 + d;
    Q_tc[dst] = __float2half(Q[src]);
}

// Online causal softmax on S_tile[M, T] (FP32) -> P_tile[M, T] (FP16) + per-row alpha/m/l update
// Grid = M (B*8), Block = 256
__global__ void flash_prefill_softmax_tile_kernel(
    const float* __restrict__ S_tile, // [M, T]
    __half* __restrict__ P_tile,      // [M, T]
    float* __restrict__ m_row,        // [M]
    float* __restrict__ l_row,        // [M]
    float* __restrict__ alpha_row,    // [M]
    int pos0, int t0, int T)
{
    int r = blockIdx.x; // b * 8 + g
    int b = r >> 3;
    int causal_lim = pos0 + b;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid  = tid >> 5;
    const float* sr = S_tile + (size_t)r * T;
    __half* pr      = P_tile + (size_t)r * T;

    float local_m = -FLT_MAX;
    for (int j = tid; j < T; j += 256) {
        if (t0 + j <= causal_lim) local_m = fmaxf(local_m, sr[j]);
    }
    __shared__ float smem[8];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_m = fmaxf(local_m, __shfl_down_sync(0xffffffff, local_m, off));
    if (lane == 0) smem[wid] = local_m;
    __syncthreads();
    if (wid == 0) {
        float bm = (lane < 8) ? smem[lane] : -FLT_MAX;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) bm = fmaxf(bm, __shfl_down_sync(0xffffffff, bm, off));
        if (lane == 0) smem[0] = bm;
    }
    __syncthreads();
    float m_tile = smem[0];

    float m_old = m_row[r];
    if (m_tile <= -1e30f) {
        // Entire tile is masked out for this query row
        for (int j = tid; j < T; j += 256) pr[j] = __float2half(0.0f);
        if (tid == 0) alpha_row[r] = 1.0f;
        return;
    }

    float m_new = fmaxf(m_old, m_tile);
    float alpha = (m_old > -1e30f) ? expf(m_old - m_new) : 0.0f;

    float local_l = 0.0f;
    for (int j = tid; j < T; j += 256) {
        float p = (t0 + j <= causal_lim) ? expf(sr[j] - m_new) : 0.0f;
        pr[j] = __float2half(p);
        local_l += p;
    }
    local_l = warp_reduce_sum(local_l);
    if (lane == 0) smem[wid] = local_l;
    __syncthreads();
    if (wid == 0) {
        float bl = (lane < 8) ? smem[lane] : 0.0f;
        bl = warp_reduce_sum(bl);
        if (lane == 0) {
            m_row[r] = m_new;
            l_row[r] = l_row[r] * alpha + bl;
            alpha_row[r] = alpha;
        }
    }
}

// Accumulate O_acc[M, 256] = O_acc[M, 256] * alpha[M] + O_tile[M, 256]
__global__ void flash_prefill_accum_o_kernel(float* __restrict__ O_acc, const float* __restrict__ O_tile,
                                             const float* __restrict__ alpha_row, int M) {
    int r = blockIdx.x;
    int d = threadIdx.x;
    float a = alpha_row[r];
    size_t idx = (size_t)r * 256 + d;
    O_acc[idx] = O_acc[idx] * a + O_tile[idx];
}

// Ada FP8 online softmax tile: reads FP16 scores [M, T_pad], writes 1-byte FP8_E4M3 probs [M, T_pad] (scale = 1/256)!
__global__ void flash_prefill_softmax_tile_f16_to_fp8_kernel(
    const __half* __restrict__ S_tile,
    __nv_fp8_e4m3* __restrict__ P_tile,
    float* __restrict__ m_row,
    float* __restrict__ l_row,
    float* __restrict__ alpha_row,
    int pos0, int t0, int T, int T_pad)
{
    int r = blockIdx.x;
    int b = r >> 3;
    int causal_lim = pos0 + b;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid  = tid >> 5;
    const __half* sr   = S_tile + (size_t)r * T_pad;
    __nv_fp8_e4m3* pr  = P_tile + (size_t)r * T_pad;

    float local_m = -FLT_MAX;
    bool all_valid = (t0 + T - 1 <= causal_lim);
    if (all_valid && ((T & 1) == 0)) {
        const __half2* sr2 = reinterpret_cast<const __half2*>(sr);
        int T2 = T >> 1;
        for (int j = tid; j < T2; j += 256) {
            float2 v = __half22float2(sr2[j]);
            local_m = fmaxf(local_m, fmaxf(v.x, v.y));
        }
    } else {
        for (int j = tid; j < T; j += 256) {
            if (t0 + j <= causal_lim) local_m = fmaxf(local_m, __half2float(sr[j]));
        }
    }
    __shared__ float smem[8];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_m = fmaxf(local_m, __shfl_down_sync(0xffffffff, local_m, off));
    if (lane == 0) smem[wid] = local_m;
    __syncthreads();
    if (wid == 0) {
        float bm = (lane < 8) ? smem[lane] : -FLT_MAX;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) bm = fmaxf(bm, __shfl_down_sync(0xffffffff, bm, off));
        if (lane == 0) smem[0] = bm;
    }
    __syncthreads();
    float m_tile = smem[0];

    float m_old = m_row[r];
    if (m_tile <= -1e30f) {
        for (int j = tid; j < T_pad; j += 256) pr[j] = __nv_fp8_e4m3(0.0f);
        if (tid == 0) alpha_row[r] = 1.0f;
        return;
    }

    float m_new = fmaxf(m_old, m_tile);
    float alpha = (m_old > -1e30f) ? __expf(m_old - m_new) : 0.0f;

    float local_l = 0.0f;
    if (all_valid && ((T & 1) == 0)) {
        const __half2* sr2 = reinterpret_cast<const __half2*>(sr);
        uint16_t* pr2      = reinterpret_cast<uint16_t*>(pr);
        int T2 = T >> 1;
        for (int j = tid; j < T2; j += 256) {
            float2 v = __half22float2(sr2[j]);
            float p0 = __expf(v.x - m_new);
            float p1 = __expf(v.y - m_new);
            __nv_fp8_e4m3 f0(p0 * 256.0f), f1(p1 * 256.0f);
            pr2[j] = (uint16_t)f0.__x | ((uint16_t)f1.__x << 8);
            local_l += p0 + p1;
        }
        for (int j = T + tid; j < T_pad; j += 256) pr[j] = __nv_fp8_e4m3(0.0f);
    } else {
        for (int j = tid; j < T_pad; j += 256) {
            float p = (j < T && t0 + j <= causal_lim) ? __expf(__half2float(sr[j]) - m_new) : 0.0f;
            pr[j] = __nv_fp8_e4m3(p * 256.0f);
            local_l += p;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_l += __shfl_down_sync(0xffffffff, local_l, off);
    if (lane == 0) smem[wid] = local_l;
    __syncthreads();
    if (wid == 0) {
        float bl = (lane < 8) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) bl += __shfl_down_sync(0xffffffff, bl, off);
        if (lane == 0) {
            m_row[r] = m_new;
            l_row[r] = l_row[r] * alpha + bl;
            alpha_row[r] = alpha;
        }
    }
}

// Ada 2x-rate FP16-score online softmax tile (reads FP16 scores, writes FP16 probs -> 2x less VRAM traffic!)
__global__ void flash_prefill_softmax_tile_f16_kernel(
    const __half* S_tile,              // [M, T] FP16 (may alias P_tile for in-place L2-hot softmax!)
    __half* P_tile,                    // [M, T] FP16
    float* __restrict__ m_row,         // [M]
    float* __restrict__ l_row,         // [M]
    float* __restrict__ alpha_row,     // [M]
    int pos0, int t0, int T)
{
    int r = blockIdx.x;
    int b = r >> 3;
    int causal_lim = pos0 + b;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid  = tid >> 5;
    const __half* sr = S_tile + (size_t)r * T;
    __half* pr       = P_tile + (size_t)r * T;

    float local_m = -FLT_MAX;
    bool all_valid = (t0 + T - 1 <= causal_lim);
    if (all_valid && ((T & 1) == 0)) {
        const __half2* sr2 = reinterpret_cast<const __half2*>(sr);
        int T2 = T >> 1;
        for (int j = tid; j < T2; j += 256) {
            float2 v = __half22float2(sr2[j]);
            local_m = fmaxf(local_m, fmaxf(v.x, v.y));
        }
    } else {
        for (int j = tid; j < T; j += 256) {
            if (t0 + j <= causal_lim) local_m = fmaxf(local_m, __half2float(sr[j]));
        }
    }
    __shared__ float smem[8];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_m = fmaxf(local_m, __shfl_down_sync(0xffffffff, local_m, off));
    if (lane == 0) smem[wid] = local_m;
    __syncthreads();
    if (wid == 0) {
        float bm = (lane < 8) ? smem[lane] : -FLT_MAX;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) bm = fmaxf(bm, __shfl_down_sync(0xffffffff, bm, off));
        if (lane == 0) smem[0] = bm;
    }
    __syncthreads();
    float m_tile = smem[0];

    float m_old = m_row[r];
    if (m_tile <= -1e30f) {
        for (int j = tid; j < T; j += 256) pr[j] = __float2half(0.0f);
        if (tid == 0) alpha_row[r] = 1.0f;
        return;
    }

    float m_new = fmaxf(m_old, m_tile);
    float alpha = (m_old > -1e30f) ? __expf(m_old - m_new) : 0.0f;

    float local_l = 0.0f;
    if (all_valid && ((T & 1) == 0)) {
        const __half2* sr2 = reinterpret_cast<const __half2*>(sr);
        __half2* pr2       = reinterpret_cast<__half2*>(pr);
        int T2 = T >> 1;
        for (int j = tid; j < T2; j += 256) {
            float2 v = __half22float2(sr2[j]);
            float p0 = __expf(v.x - m_new);
            float p1 = __expf(v.y - m_new);
            pr2[j] = __floats2half2_rn(p0, p1);
            local_l += p0 + p1;
        }
    } else {
        for (int j = tid; j < T; j += 256) {
            float p = (t0 + j <= causal_lim) ? __expf(__half2float(sr[j]) - m_new) : 0.0f;
            pr[j] = __float2half(p);
            local_l += p;
        }
    }
    local_l = warp_reduce_sum(local_l);
    if (lane == 0) smem[wid] = local_l;
    __syncthreads();
    if (wid == 0) {
        float bl = (lane < 8) ? smem[lane] : 0.0f;
        bl = warp_reduce_sum(bl);
        if (lane == 0) {
            m_row[r] = m_new;
            l_row[r] = l_row[r] * alpha + bl;
            alpha_row[r] = alpha;
        }
    }
}

__global__ void flash_prefill_accum_o_f16_kernel(float* __restrict__ O_acc, const __half* __restrict__ O_tile,
                                                 const float* __restrict__ alpha_row, int M, int is_first = 0) {
    int r = blockIdx.x;
    int d2 = threadIdx.x; // 0..127 (vectorized float2 / __half2!)
    float2 tv = __half22float2(reinterpret_cast<const __half2*>(O_tile + (size_t)r * 256)[d2]);
    float2* dst = reinterpret_cast<float2*>(O_acc + (size_t)r * 256) + d2;
    if (is_first) {
        *dst = tv;
    } else {
        float a = alpha_row[r];
        float2 ov = *dst;
        *dst = make_float2(ov.x * a + tv.x, ov.y * a + tv.y);
    }
}

__global__ void flash_prefill_finalize_o_fp8_kernel(const float* __restrict__ O_acc, const float* __restrict__ l_row,
                                                    const float* __restrict__ gate, __nv_fp8_e4m3* __restrict__ out_fp8,
                                                    int B, int hkv) {
    int r = blockIdx.x;
    int d = threadIdx.x;
    int b = r >> 3;
    int g = r & 7;
    int hq = hkv * 8 + g;
    size_t out_idx = ((size_t)b * 16 + hq) * 256 + d;
    float inv_l = 1.0f / fmaxf(l_row[r], 1e-9f);
    float res = (O_acc[(size_t)r * 256 + d] * inv_l) * (1.0f / (1.0f + __expf(-gate[out_idx])));
    out_fp8[out_idx] = __nv_fp8_e4m3(res * 8.0f);
}

__global__ void flash_prefill_finalize_o_fp8_iwht_kernel(const float* __restrict__ O_acc, const float* __restrict__ l_row,
                                                         const float* __restrict__ gate, __nv_fp8_e4m3* __restrict__ out_fp8,
                                                         int B, int hkv) {
    int r = blockIdx.x;
    int d = threadIdx.x;
    int b = r >> 3;
    int g = r & 7;
    int hq = hkv * 8 + g;
    size_t out_idx = ((size_t)b * 16 + hq) * 256 + d;
    float inv_l = 1.0f / fmaxf(l_row[r], 1e-9f);
    float v = O_acc[(size_t)r * 256 + d] * inv_l;
    v = iwht32_warp(v, d & 31);
    float res = v * (1.0f / (1.0f + __expf(-gate[out_idx])));
    out_fp8[out_idx] = __nv_fp8_e4m3(res * 8.0f);
}

__global__ void flash_prefill_finalize_o_f16_kernel(const float* __restrict__ O_acc, const float* __restrict__ l_row,
                                                    const float* __restrict__ gate, __half* __restrict__ out_f16,
                                                    int B, int hkv) {
    int r = blockIdx.x;
    int d = threadIdx.x;
    int b = r >> 3;
    int g = r & 7;
    int hq = hkv * 8 + g;
    size_t out_idx = ((size_t)b * 16 + hq) * 256 + d;
    float inv_l = 1.0f / fmaxf(l_row[r], 1e-9f);
    out_f16[out_idx] = __float2half((O_acc[(size_t)r * 256 + d] * inv_l) * sigmoid_f(gate[out_idx]));
}

// v1.8 Rotate Q ONCE during TC repack (O(S) instead of O(S^2)!)
__global__ void repack_q_for_tc_wht_kernel(const float* __restrict__ q_in, __half* __restrict__ q_tc, int B) {
    int hq = blockIdx.x;
    int b  = blockIdx.y;
    int d  = threadIdx.x;
    int hkv = hq >> 3;
    int g   = hq & 7;
    float qv = q_in[((size_t)b * 16 + hq) * 256 + d];
    float qr = wht32_warp(qv, d & 31);
    size_t dst = ((size_t)hkv * (B * 8) + (size_t)b * 8 + g) * 256 + d;
    q_tc[dst] = __float2half(qr);
}

// v1.8 Inverse-rotate O_acc ONCE during finalize (O(S) instead of O(S^2)!)
__global__ void flash_prefill_finalize_o_f16_iwht_kernel(const float* __restrict__ O_acc, const float* __restrict__ l_row,
                                                         const float* __restrict__ gate, __half* __restrict__ out_f16,
                                                         int B, int hkv) {
    int r = blockIdx.x;
    int d = threadIdx.x;
    int b = r >> 3;
    int g = r & 7;
    int hq = hkv * 8 + g;
    size_t out_idx = ((size_t)b * 16 + hq) * 256 + d;
    float inv_l = 1.0f / fmaxf(l_row[r], 1e-9f);
    float ov = iwht32_warp(O_acc[(size_t)r * 256 + d] * inv_l, d & 31);
    out_f16[out_idx] = __float2half(ov * sigmoid_f(gate[out_idx]));
}

__global__ void fill_float_kernel(float* __restrict__ dst, float val, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = val;
}

// Finalize O_acc[B*8, 256] -> out[B, 16, 256] with 1/l_row and sigmoid(gate)
__global__ void flash_prefill_finalize_o_kernel(const float* __restrict__ O_acc, const float* __restrict__ l_row,
                                                const float* __restrict__ gate, float* __restrict__ out,
                                                int B, int hkv) {
    int r = blockIdx.x; // b * 8 + g
    int d = threadIdx.x;
    int b = r >> 3;
    int g = r & 7;
    int hq = hkv * 8 + g;
    size_t out_idx = ((size_t)b * 16 + hq) * 256 + d;
    float inv_l = 1.0f / fmaxf(l_row[r], 1e-9f);
    out[out_idx] = (O_acc[(size_t)r * 256 + d] * inv_l) * sigmoid_f(gate[out_idx]);
}

// ============================================================================
// MoE Router (Batched Top-8), Gather/Scatter for Grouped MoE, Shared Expert
// ============================================================================

// Fused Coalesced FP16 Router GEMV + Softmax + Top-8 (N=256, K=2048) — eliminates 40 launches + d_router_logits roundtrip!
// Grid = B blocks, Block = 256 threads (8 warps).
__global__ void fused_router_f16_top8_kernel(
    const __half* __restrict__ W_f16, // [256, 2048]
    const float*  __restrict__ X,     // [B, 2048]
    int*   __restrict__ top_ids,      // [B, 8]
    float* __restrict__ top_weights,  // [B, 8]
    int B)
{
    int b = blockIdx.x;
    if (b >= B) return;
    int tid  = threadIdx.x;
    int lane = tid & 31;
    int wid  = tid >> 5; // 0..7

    __shared__ float s_x[2048];
    __shared__ float s_logits[256];
    __shared__ float s_v[8];
    __shared__ int   s_i[8];
    __shared__ float s_top_v[8];
    __shared__ int   s_top_i[8];
    __shared__ int   s_winner;

    // 1. Collaboratively load X[b, 0..2047] into shared memory (100% coalesced)
    const float4* x4 = reinterpret_cast<const float4*>(X + (size_t)b * 2048);
    float4* sx4 = reinterpret_cast<float4*>(s_x);
    for (int i = tid; i < 512; i += 256) sx4[i] = x4[i];
    __syncthreads();

    // 2. 8 warps compute all 256 expert logits (32 rounds, 100% coalesced 128-bit loads on W_f16!)
    for (int r = 0; r < 32; ++r) {
        int e = r * 8 + wid;
        const int4* w4 = reinterpret_cast<const int4*>(W_f16 + (size_t)e * 2048);
        float sum = 0.0f;
        #pragma unroll 4
        for (int i = lane; i < 256; i += 32) {
            int4 pack = w4[i];
            const __half2* h2 = reinterpret_cast<const __half2*>(&pack);
            int col = i * 8;
            float2 a0 = __half22float2(h2[0]);
            float2 a1 = __half22float2(h2[1]);
            float2 a2 = __half22float2(h2[2]);
            float2 a3 = __half22float2(h2[3]);
            sum += a0.x * s_x[col + 0] + a0.y * s_x[col + 1]
                 + a1.x * s_x[col + 2] + a1.y * s_x[col + 3]
                 + a2.x * s_x[col + 4] + a2.y * s_x[col + 5]
                 + a3.x * s_x[col + 6] + a3.y * s_x[col + 7];
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) s_logits[e] = sum;
    }
    __syncthreads();

    // 3. Softmax + Top-8 directly in shared memory (zero global roundtrip!)
    float v = s_logits[tid];
    float wm = v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_down_sync(0xffffffff, wm, off));
    if (lane == 0) s_v[wid] = wm;
    __syncthreads();
    if (wid == 0) {
        float bm = (lane < 8) ? s_v[lane] : -FLT_MAX;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) bm = fmaxf(bm, __shfl_down_sync(0xffffffff, bm, off));
        if (lane == 0) s_v[0] = bm;
    }
    __syncthreads();
    float max_v = s_v[0];

    float val = expf(v - max_v);
    float ws = warp_reduce_sum(val);
    if (lane == 0) s_v[wid] = ws;
    __syncthreads();
    if (wid == 0) {
        float bs = (lane < 8) ? s_v[lane] : 0.0f;
        bs = warp_reduce_sum(bs);
        if (lane == 0) s_v[0] = 1.0f / fmaxf(bs, 1e-9f);
    }
    __syncthreads();
    val *= s_v[0];

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float mv = val;
        int   mi = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, mv, off);
            int   oi = __shfl_down_sync(0xffffffff, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0) { s_v[wid] = mv; s_i[wid] = mi; }
        __syncthreads();
        if (wid == 0) {
            float fv = (lane < 8) ? s_v[lane] : -1.0f;
            int   fi = (lane < 8) ? s_i[lane] : 999999;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffff, fv, off);
                int   oi = __shfl_down_sync(0xffffffff, fi, off);
                if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
            }
            if (lane == 0) { s_top_v[k] = fv; s_top_i[k] = fi; s_winner = fi; }
        }
        __syncthreads();
        if (tid == s_winner) val = -1.0f;
    }

    if (tid == 0) {
        float w_sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) w_sum += s_top_v[k];
        float w_inv = 1.0f / fmaxf(w_sum, 1e-9f);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            top_ids[b * 8 + k]     = s_top_i[k];
            top_weights[b * 8 + k] = s_top_v[k] * w_inv;
        }
    }
}

// Fast 256-thread warp-parallel Softmax + Top-8 Router (25x faster than serial tid==0!)
template<typename LogitT = float>
__global__ void moe_router_top8_batched_kernel(const LogitT* __restrict__ logits, int B, int n_expert,
                                               int* __restrict__ top_ids, float* __restrict__ top_weights) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid  = tid >> 5;

    float v = -FLT_MAX;
    if (tid < n_expert) {
        if constexpr (std::is_same_v<LogitT, __half>) v = __half2float(logits[(size_t)b * n_expert + tid]);
        else                                          v = (float)logits[(size_t)b * n_expert + tid];
    }

    // 1. Parallel block max
    __shared__ float s_v[8];
    __shared__ int   s_i[8];
    __shared__ float s_top_v[8];
    __shared__ int   s_top_i[8];
    __shared__ int   s_winner;

    float wm = v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_down_sync(0xffffffff, wm, off));
    if (lane == 0) s_v[wid] = wm;
    __syncthreads();
    if (wid == 0) {
        float bm = (lane < 8) ? s_v[lane] : -FLT_MAX;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) bm = fmaxf(bm, __shfl_down_sync(0xffffffff, bm, off));
        if (lane == 0) s_v[0] = bm;
    }
    __syncthreads();
    float mx = s_v[0];

    // 2. Parallel expf (global softmax denominator cancels out during Top-8 renormalization!)
    float val = (tid < n_expert) ? expf(v - mx) : -1.0f;

    // 3. 8 parallel warp-reduced argmax iterations across all 256 threads
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = val;
        int   bi = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, bv, off);
            int   oi = __shfl_down_sync(0xffffffff, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_v[wid] = bv; s_i[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            float fv = (lane < 8) ? s_v[lane] : -2.0f;
            int   fi = (lane < 8) ? s_i[lane] : 999999;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffff, fv, off);
                int   oi = __shfl_down_sync(0xffffffff, fi, off);
                if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
            }
            if (lane == 0) {
                s_top_v[k] = fv;
                s_top_i[k] = fi;
                s_winner   = fi;
            }
        }
        __syncthreads();
        if (tid == s_winner) val = -1.0f;
    }

    if (tid == 0) {
        float w_sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) w_sum += s_top_v[k];
        float w_inv = 1.0f / fmaxf(w_sum, 1e-9f);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            top_ids[b * 8 + k]     = s_top_i[k];
            top_weights[b * 8 + k] = s_top_v[k] * w_inv;
        }
    }
}

// Gather m rows from X[B, D] into dst[m, D] using token indices tok_idx[m]
__global__ void gather_rows_kernel(const float* __restrict__ X, const int* __restrict__ tok_idx,
                                   float* __restrict__ dst, int m, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if (i >= D || r >= m) return;
    int t = tok_idx[r];
    dst[(size_t)r * D + i] = X[(size_t)t * D + i];
}

// Weighted scatter-add m rows from src[m, D] into Y[B, D]: Y[tok_idx[r], i] += weights[r] * src[r, i]
__global__ void scatter_add_weighted_kernel(const float* __restrict__ src, const int* __restrict__ tok_idx,
                                            const float* __restrict__ weights, float* __restrict__ Y, int m, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if (i >= D || r >= m) return;
    int t = tok_idx[r];
    Y[(size_t)t * D + i] += weights[r] * src[(size_t)r * D + i];
}

// FP16-input weighted scatter-add for Ada 2x-rate CUBLAS_COMPUTE_16F MoE down projection!
__global__ void scatter_add_weighted_f16_kernel(const __half* __restrict__ src, const int* __restrict__ tok_idx,
                                                const float* __restrict__ weights, float* __restrict__ Y, int m, int D) {
    int i2 = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    int D2 = D >> 1;
    if (i2 >= D2 || r >= m) return;
    int t = tok_idx[r];
    float w = weights[r];
    float2 sv = __half22float2(reinterpret_cast<const __half2*>(src + (size_t)r * D)[i2]);
    float2* y2 = reinterpret_cast<float2*>(Y + (size_t)t * D) + i2;
    float2 yv = *y2;
    yv.x += w * sv.x;
    yv.y += w * sv.y;
    *y2 = yv;
}

// Batched Shared Expert gated add: Grid = (B), Block = 256
__global__ void add_gated_shexp_batched_kernel(float* __restrict__ moe_out, const float* __restrict__ shexp_out,
                                               const float* __restrict__ cur, const float* __restrict__ w_gate,
                                               int B, int D) {
    int b = blockIdx.x;
    if (b >= B) return;
    const float* curb = cur + (size_t)b * D;
    const float* shb  = shexp_out + (size_t)b * D;
    float* moeb       = moe_out + (size_t)b * D;

    float dot = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) dot += curb[i] * w_gate[i];
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    dot = warp_reduce_sum(dot);
    if (lane == 0) smem[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = sigmoid_f(v);
    }
    __syncthreads();
    float g = smem[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        moeb[i] += g * shb[i];
    }
}
