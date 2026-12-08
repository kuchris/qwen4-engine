#pragma once

#include "quants.cuh"
#include <cublasLt.h>
#include <cuda_fp8.h>
#include <unordered_map>

// ============================================================================
// Ada Lovelace (sm_89) Native FP8 (E4M3) Tensor Core Prefill Engine
// - Direct Q4_K / Q5_K / Q6_K / Q8_0 / IQ4_XS / IQ4_NL / F16 / BF16 -> FP8_E4M3
// - Zero-sync GPU dynamic amax scaling for activations
// - Precomputed per-tensor weight scales (ZERO runtime amax overhead)
// - Cached cublasLtMatmul heuristics with CUBLASLT_MATMUL_DESC_FAST_ACCUM = 1
// ============================================================================

#define CUBLASLT_CHECK(call) do { \
    cublasStatus_t st_ = (call); \
    if (st_ != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLASLt error %d at %s:%d\n", (int)st_, __FILE__, __LINE__); \
        exit(1); \
    } \
} while(0)

// --- GPU Amax Reductions (F32 & F16) ---
__global__ void fp8_reduce_amax_f32_kernel(const float* __restrict__ x, size_t n, int* __restrict__ d_amax_bits) {
    float local_max = 0.0f;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        float v = fabsf(x[i]);
        if (v > local_max) local_max = v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        float other = __shfl_down_sync(0xffffffff, local_max, off);
        if (other > local_max) local_max = other;
    }
    __shared__ float smem[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            float other = __shfl_down_sync(0xffffffff, v, off);
            if (other > v) v = other;
        }
        if (lane == 0) atomicMax(d_amax_bits, __float_as_int(v));
    }
}

__global__ void fp8_reduce_amax_f16_kernel(const __half* __restrict__ x, size_t n, int* __restrict__ d_amax_bits) {
    float local_max = 0.0f;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        float v = fabsf(__half2float(x[i]));
        if (v > local_max) local_max = v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        float other = __shfl_down_sync(0xffffffff, local_max, off);
        if (other > local_max) local_max = other;
    }
    __shared__ float smem[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            float other = __shfl_down_sync(0xffffffff, v, off);
            if (other > v) v = other;
        }
        if (lane == 0) atomicMax(d_amax_bits, __float_as_int(v));
    }
}

// Quantize F32 -> FP8_E4M3 using GPU-resident d_amax_bits; also writes *d_scale = amax / 448.0f
__global__ void fp8_quant_f32_dynamic_kernel(const float* __restrict__ x, __nv_fp8_e4m3* __restrict__ y,
                                             const int* __restrict__ d_amax_bits, float* __restrict__ d_scale,
                                             size_t n) {
    float amax = fmaxf(__int_as_float(*d_amax_bits), 1e-8f);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_scale = amax / 448.0f;
    }
    float inv_scale = 448.0f / amax;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = __nv_fp8_e4m3(x[i] * inv_scale);
    }
}

__global__ void fp8_quant_f16_dynamic_kernel(const __half* __restrict__ x, __nv_fp8_e4m3* __restrict__ y,
                                             const int* __restrict__ d_amax_bits, float* __restrict__ d_scale,
                                             size_t n) {
    float amax = fmaxf(__int_as_float(*d_amax_bits), 1e-8f);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_scale = amax / 448.0f;
    }
    float inv_scale = 448.0f / amax;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = __nv_fp8_e4m3(__half2float(x[i]) * inv_scale);
    }
}

// --- Direct Quantized Weight -> FP8_E4M3 Dequant Kernels (2x less VRAM write BW!) ---
__global__ void f32_to_fp8_kernel(const float* __restrict__ src, __nv_fp8_e4m3* __restrict__ dst, size_t n, float inv_s) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __nv_fp8_e4m3(src[i] * inv_s);
}
__global__ void f16_to_fp8_kernel(const __half* __restrict__ src, __nv_fp8_e4m3* __restrict__ dst, size_t n, float inv_s) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __nv_fp8_e4m3(__half2float(src[i]) * inv_s);
}
__global__ void bf16_to_fp8_kernel(const uint16_t* __restrict__ src, __nv_fp8_e4m3* __restrict__ dst, size_t n, float inv_s) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __nv_fp8_e4m3(bf16_to_f32(src[i]) * inv_s);
}
__global__ void dequant_q8_0_fp8_kernel(const block_q8_0* __restrict__ blocks, __nv_fp8_e4m3* __restrict__ dst, size_t n_blocks, float inv_s) {
    size_t b = (size_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    float d = fp16_to_f32(blocks[b].d) * inv_s;
    dst[b * 32 + lane] = __nv_fp8_e4m3(d * (float)blocks[b].qs[lane]);
}
__global__ void dequant_q8_0_soa_fp8_kernel(const int8_t* __restrict__ Wq, const __half* __restrict__ Ws, __nv_fp8_e4m3* __restrict__ dst, size_t n_blocks, float inv_s) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t b = tid >> 1;
    if (b >= n_blocks) return;
    int half_i = tid & 1;
    float d = __half2float(__ldg(&Ws[b])) * inv_s;
    int4 wv = __ldg(reinterpret_cast<const int4*>(Wq + (b << 5) + (half_i << 4)));
    uint32_t* out4 = reinterpret_cast<uint32_t*>(dst + (b << 5) + (half_i << 4));
    auto pack4 = [&](int word) -> uint32_t {
        __nv_fp8_e4m3 f0(d * (float)(int8_t)(word & 0xFF));
        __nv_fp8_e4m3 f1(d * (float)(int8_t)((word >> 8) & 0xFF));
        __nv_fp8_e4m3 f2(d * (float)(int8_t)((word >> 16) & 0xFF));
        __nv_fp8_e4m3 f3(d * (float)(int8_t)((word >> 24) & 0xFF));
        return (uint32_t)f0.__x | ((uint32_t)f1.__x << 8) | ((uint32_t)f2.__x << 16) | ((uint32_t)f3.__x << 24);
    };
    out4[0] = pack4(wv.x);
    out4[1] = pack4(wv.y);
    out4[2] = pack4(wv.z);
    out4[3] = pack4(wv.w);
}
__global__ void dequant_iq4_nl_fp8_kernel(const block_iq4_nl* __restrict__ blocks, __nv_fp8_e4m3* __restrict__ dst, size_t n_blocks, float inv_s) {
    size_t b = (size_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    float d = fp16_to_f32(blocks[b].d) * inv_s;
    int j = lane & 15, hi = lane >> 4;
    uint8_t byte = blocks[b].qs[j];
    dst[b * 32 + lane] = __nv_fp8_e4m3(d * (float)d_kvalues_iq4nl[hi ? (byte >> 4) : (byte & 0x0F)]);
}
__global__ void dequant_q4_k_fp8_kernel(const block_q4_K* __restrict__ blocks, __nv_fp8_e4m3* __restrict__ dst, size_t n_blocks, float inv_s) {
    size_t b = (size_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const auto& blk = blocks[b];
    float d = fp16_to_f32(blk.d) * inv_s, dmin = fp16_to_f32(blk.dmin) * inv_s;
    __nv_fp8_e4m3* y = dst + b * 256;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(2 * g,     blk.scales, sc1, m1);
        get_scale_min_k4(2 * g + 1, blk.scales, sc2, m2);
        uint8_t q = blk.qs[g * 32 + lane];
        y[g * 64 + lane]      = __nv_fp8_e4m3(d * sc1 * (float)(q & 0x0F) - dmin * m1);
        y[g * 64 + 32 + lane] = __nv_fp8_e4m3(d * sc2 * (float)(q >> 4)   - dmin * m2);
    }
}
__global__ void dequant_q5_k_fp8_kernel(const block_q5_K* __restrict__ blocks, __nv_fp8_e4m3* __restrict__ dst, size_t n_blocks, float inv_s) {
    size_t b = (size_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const auto& blk = blocks[b];
    float d = fp16_to_f32(blk.d) * inv_s, dmin = fp16_to_f32(blk.dmin) * inv_s;
    uint8_t qh_byte = blk.qh[lane];
    __nv_fp8_e4m3* y = dst + b * 256;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(2 * g,     blk.scales, sc1, m1);
        get_scale_min_k4(2 * g + 1, blk.scales, sc2, m2);
        uint8_t q = blk.qs[g * 32 + lane];
        int h1 = (qh_byte & (1 << (2 * g)))     ? 16 : 0;
        int h2 = (qh_byte & (1 << (2 * g + 1))) ? 16 : 0;
        y[g * 64 + lane]      = __nv_fp8_e4m3(d * sc1 * (float)((q & 0x0F) + h1) - dmin * m1);
        y[g * 64 + 32 + lane] = __nv_fp8_e4m3(d * sc2 * (float)((q >> 4)   + h2) - dmin * m2);
    }
}
__global__ void dequant_q6_k_fp8_kernel(const block_q6_K* __restrict__ blocks, __nv_fp8_e4m3* __restrict__ dst, size_t n_blocks, float inv_s) {
    size_t b = (size_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const auto& blk = blocks[b];
    float d = fp16_to_f32(blk.d) * inv_s;
    int is = lane >> 4;
    __nv_fp8_e4m3* y = dst + b * 256;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint8_t* ql = blk.ql + half * 64;
        const uint8_t* qh = blk.qh + half * 32;
        const int8_t*  sc = blk.scales + half * 8;
        __nv_fp8_e4m3* yh = y + half * 128;
        uint8_t qhv = qh[lane];
        int q1 = (int)((ql[lane]      & 0x0F) | (((qhv >> 0) & 3) << 4)) - 32;
        int q2 = (int)((ql[lane + 32] & 0x0F) | (((qhv >> 2) & 3) << 4)) - 32;
        int q3 = (int)((ql[lane]      >> 4)   | (((qhv >> 4) & 3) << 4)) - 32;
        int q4 = (int)((ql[lane + 32] >> 4)   | (((qhv >> 6) & 3) << 4)) - 32;
        yh[lane]      = __nv_fp8_e4m3(d * (float)(sc[is + 0] * q1));
        yh[lane + 32] = __nv_fp8_e4m3(d * (float)(sc[is + 2] * q2));
        yh[lane + 64] = __nv_fp8_e4m3(d * (float)(sc[is + 4] * q3));
        yh[lane + 96] = __nv_fp8_e4m3(d * (float)(sc[is + 6] * q4));
    }
}
__global__ void dequant_iq4_xs_fp8_kernel(const block_iq4_xs* __restrict__ blocks, __nv_fp8_e4m3* __restrict__ dst, size_t n_blocks, float inv_s) {
    size_t b = (size_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    int lut_reg = init_iq4nl_warp_lut(lane);
    const auto& blk = blocks[b];
    float d = fp16_to_f32(__ldg(&blk.d)) * inv_s;
    uint16_t sh = __ldg(&blk.scales_h);
    uint32_t sl = __ldg(reinterpret_cast<const uint32_t*>(blk.scales_l));
    int j = lane & 15, hi = lane >> 4;
    __nv_fp8_e4m3* y = dst + b * 256;
    #pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        int ls = ((sl >> (4 * ib)) & 0x0F) | (((sh >> (2 * ib)) & 3) << 4);
        float dl = d * (float)(ls - 32);
        uint8_t byte = __ldg(&blk.qs[ib * 16 + j]);
        int nib = hi ? (byte >> 4) : (byte & 0x0F);
        int qval = (int)(int8_t)__shfl_sync(0xffffffff, lut_reg, nib);
        y[ib * 32 + lane] = __nv_fp8_e4m3(dl * (float)qval);
    }
}

// Gather rows from FP32 src_all -> FP8_E4M3 with dynamic scale (for MoE experts!)
__global__ void gather_rows_fp8_dynamic_kernel(const float* __restrict__ src_all, const int* __restrict__ tok_idx,
                                               __nv_fp8_e4m3* __restrict__ dst_fp8, const int* __restrict__ d_amax_bits,
                                               float* __restrict__ d_scale, int m, int m_pad, int D) {
    float amax = fmaxf(__int_as_float(*d_amax_bits), 1e-8f);
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        *d_scale = amax / 448.0f;
    }
    float inv_scale = 448.0f / amax;
    int col = blockIdx.x * 256 + threadIdx.x;
    int t   = blockIdx.y;
    if (col >= D || t >= m_pad) return;
    if (t < m) {
        int src_row = tok_idx[t];
        dst_fp8[(size_t)t * D + col] = __nv_fp8_e4m3(src_all[(size_t)src_row * D + col] * inv_scale);
    } else {
        dst_fp8[(size_t)t * D + col] = __nv_fp8_e4m3(0.0f);
    }
}

// Fast 1-byte FP8->FP8 gather (4x less BW than FP32->FP16 gather; reuses layer's d_scale_x!)
__global__ void gather_rows_fp8_from_fp8_kernel(const __nv_fp8_e4m3* __restrict__ src_all, const int* __restrict__ tok_idx,
                                                __nv_fp8_e4m3* __restrict__ dst_fp8, int m, int m_pad, int D) {
    int col = (blockIdx.x * 256 + threadIdx.x) * 4;
    int t   = blockIdx.y;
    if (col >= D || t >= m_pad) return;
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(dst_fp8 + (size_t)t * D + col);
    if (t < m) {
        int src_row = tok_idx[t];
        *dst4 = *reinterpret_cast<const uint32_t*>(src_all + (size_t)src_row * D + col);
    } else {
        *dst4 = 0u;
    }
}

// Transpose [T_pad, 256] FP16 -> [256, T_pad] FP8_E4M3 using dynamic amax (for Ada FP8 V * P attention!)
// Grid: (256/16, T_pad/16), Block: (16, 16)
__global__ void fp8_transpose_quant_f16_kernel(const __half* __restrict__ src, __nv_fp8_e4m3* __restrict__ dst,
                                               const int* __restrict__ d_amax_bits, float* __restrict__ d_scale,
                                               int T_pad, int D) {
    float amax = fmaxf(__int_as_float(*d_amax_bits), 1e-8f);
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && threadIdx.y == 0) {
        *d_scale = amax / 448.0f;
    }
    float inv_scale = 448.0f / amax;
    __shared__ __nv_fp8_e4m3 tile[16][17];
    int col = blockIdx.x * 16 + threadIdx.x;
    int row = blockIdx.y * 16 + threadIdx.y;
    if (row < T_pad && col < D) {
        tile[threadIdx.y][threadIdx.x] = __nv_fp8_e4m3(__half2float(src[(size_t)row * D + col]) * inv_scale);
    }
    __syncthreads();
    int out_col = blockIdx.y * 16 + threadIdx.x; // along T_pad
    int out_row = blockIdx.x * 16 + threadIdx.y; // along D (256)
    if (out_row < D && out_col < T_pad) {
        dst[(size_t)out_row * T_pad + out_col] = tile[threadIdx.x][threadIdx.y];
    }
}

// 1-pass fused SwiGLU on FP16 [m_pad, 2*F] -> FP8_E4M3 [m_pad, F] with fixed safe scale (eliminates 30K launches/prefill!)
__global__ void swiglu_split_f16_to_fp8_kernel(const __half* __restrict__ gu, __nv_fp8_e4m3* __restrict__ out_fp8,
                                               int m, int m_pad, int F, float inv_s) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int t   = blockIdx.y;
    if (col >= F || t >= m_pad) return;
    if (t < m) {
        const __half* row = gu + (size_t)t * (2 * F);
        float g = __half2float(row[col]);
        float u = __half2float(row[F + col]);
        float v = (g / (1.0f + __expf(-g))) * u;
        out_fp8[(size_t)t * F + col] = __nv_fp8_e4m3(v * inv_s);
    } else {
        out_fp8[(size_t)t * F + col] = __nv_fp8_e4m3(0.0f);
    }
}

// Fused SwiGLU on FP16 [m_pad, 2*F] -> FP16 [m_pad, F] + amax accumulation in 1 pass (for MoE down FP8!)
__global__ void swiglu_split_f16_and_amax_kernel(const __half* __restrict__ gu, __half* __restrict__ out_f16,
                                                 int* __restrict__ d_amax_bits, int m, int m_pad, int F) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int t   = blockIdx.y;
    float v = 0.0f;
    if (col < F && t < m_pad) {
        if (t < m) {
            const __half* row = gu + (size_t)t * (2 * F);
            float g = __half2float(row[col]);
            float u = __half2float(row[F + col]);
            v = (g / (1.0f + expf(-g))) * u;
        }
        out_f16[(size_t)t * F + col] = __float2half(v);
    }
    float av = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
        float other = __shfl_down_sync(0xffffffff, av, off);
        if (other > av) av = other;
    }
    __shared__ float smem[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = av;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            float other = __shfl_down_sync(0xffffffff, mx, off);
            if (other > mx) mx = other;
        }
        if (lane == 0) atomicMax(d_amax_bits, __float_as_int(mx));
    }
}

// --- Ada FP8 cuBLASLt Wrapper ---
struct AdaFP8Context {
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    void* d_workspace = nullptr;
    size_t workspace_bytes = 8ULL * 1024 * 1024;
    int*   d_amax_bits = nullptr;
    float* d_scale_x   = nullptr;
    float* d_scale_act = nullptr;
    float* d_scale_fixed_moe = nullptr; // fixed safe scale 1/128 for MoE weights (range [-3.5, 3.5])
    float* d_scale_fixed_act = nullptr; // fixed safe scale 1/4 for MoE SwiGLU acts (range [-112, 112])
    float* d_scale_fixed_8   = nullptr; // fixed safe scale 1/8 for RMS-normed GDN/QSA outputs (range [-56, 56])
    float* d_scale_fixed_p   = nullptr; // fixed exact scale 1/256 for softmax probs in [0, 1]
    struct CachedPlan {
        cublasLtMatmulDesc_t opDesc = nullptr;
        cublasLtMatrixLayout_t Adesc = nullptr;
        cublasLtMatrixLayout_t Bdesc = nullptr;
        cublasLtMatrixLayout_t Cdesc = nullptr;
        cublasLtMatmulAlgo_t algo{};
        bool has_algo = false;
        const float* last_scale_W = nullptr;
        const float* last_scale_X = nullptr;
    };
    std::unordered_map<uint64_t, CachedPlan> plan_cache;
    bool initialized = false;

    void init() {
        if (initialized) return;
        CUBLASLT_CHECK(cublasLtCreate(&handle));
        CUBLASLT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUDA_CHECK(cudaMalloc(&d_workspace, workspace_bytes));
        CUBLASLT_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes)));
        CUDA_CHECK(cudaMalloc(&d_amax_bits, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_scale_x, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_scale_act, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_scale_fixed_moe, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_scale_fixed_act, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_scale_fixed_8,   sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_scale_fixed_p,   sizeof(float)));
        float moe_s = 1.0f / 128.0f;
        float act_s = 1.0f / 4.0f;
        float s8    = 1.0f / 8.0f;
        float p_s   = 1.0f / 256.0f;
        CUDA_CHECK(cudaMemcpy(d_scale_fixed_moe, &moe_s, sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_scale_fixed_act, &act_s, sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_scale_fixed_8,   &s8,    sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_scale_fixed_p,   &p_s,   sizeof(float), cudaMemcpyHostToDevice));
        initialized = true;
    }

    void destroy() {
        if (!initialized) return;
        for (auto& kv : plan_cache) {
            if (kv.second.Adesc) cublasLtMatrixLayoutDestroy(kv.second.Adesc);
            if (kv.second.Bdesc) cublasLtMatrixLayoutDestroy(kv.second.Bdesc);
            if (kv.second.Cdesc) cublasLtMatrixLayoutDestroy(kv.second.Cdesc);
            if (kv.second.opDesc) cublasLtMatmulDescDestroy(kv.second.opDesc);
        }
        plan_cache.clear();
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (handle) cublasLtDestroy(handle);
        if (d_workspace) cudaFree(d_workspace);
        if (d_amax_bits) cudaFree(d_amax_bits);
        if (d_scale_x) cudaFree(d_scale_x);
        if (d_scale_act) cudaFree(d_scale_act);
        if (d_scale_fixed_moe) cudaFree(d_scale_fixed_moe);
        if (d_scale_fixed_act) cudaFree(d_scale_fixed_act);
        if (d_scale_fixed_8)   cudaFree(d_scale_fixed_8);
        if (d_scale_fixed_p)   cudaFree(d_scale_fixed_p);
        initialized = false;
    }

    // Dynamic F32 -> FP8_E4M3 quantization (ZERO CPU sync!)
    void quantize_f32(const float* d_X, __nv_fp8_e4m3* d_X_fp8, size_t n, cudaStream_t stream, float* d_scale_out = nullptr) {
        if (!d_scale_out) d_scale_out = d_scale_x;
        CUDA_CHECK(cudaMemsetAsync(d_amax_bits, 0, sizeof(int), stream));
        fp8_reduce_amax_f32_kernel<<<128, 256, 0, stream>>>(d_X, n, d_amax_bits);
        fp8_quant_f32_dynamic_kernel<<<(n + 255) / 256, 256, 0, stream>>>(d_X, d_X_fp8, d_amax_bits, d_scale_out, n);
    }

    void quantize_f16(const __half* d_X, __nv_fp8_e4m3* d_X_fp8, size_t n, cudaStream_t stream, float* d_scale_out = nullptr) {
        if (!d_scale_out) d_scale_out = d_scale_x;
        CUDA_CHECK(cudaMemsetAsync(d_amax_bits, 0, sizeof(int), stream));
        fp8_reduce_amax_f16_kernel<<<128, 256, 0, stream>>>(d_X, n, d_amax_bits);
        fp8_quant_f16_dynamic_kernel<<<(n + 255) / 256, 256, 0, stream>>>(d_X, d_X_fp8, d_amax_bits, d_scale_out, n);
    }

    void transpose_quantize_f16(const __half* d_V, __nv_fp8_e4m3* d_V_T_fp8, int T_pad, int D, cudaStream_t stream, float* d_scale_out = nullptr) {
        if (!d_scale_out) d_scale_out = d_scale_act;
        CUDA_CHECK(cudaMemsetAsync(d_amax_bits, 0, sizeof(int), stream));
        fp8_reduce_amax_f16_kernel<<<128, 256, 0, stream>>>(d_V, (size_t)T_pad * D, d_amax_bits);
        fp8_transpose_quant_f16_kernel<<<dim3(D / 16, T_pad / 16), dim3(16, 16), 0, stream>>>(d_V, d_V_T_fp8, d_amax_bits, d_scale_out, T_pad, D);
    }

    // Compute exact host amax of an FP16 weight buffer (called ONCE at model load)
    float compute_amax_f16_sync(const __half* d_W_f16, size_t n, cudaStream_t stream) {
        CUDA_CHECK(cudaMemsetAsync(d_amax_bits, 0, sizeof(int), stream));
        fp8_reduce_amax_f16_kernel<<<128, 256, 0, stream>>>(d_W_f16, n, d_amax_bits);
        int bits = 0;
        CUDA_CHECK(cudaMemcpyAsync(&bits, d_amax_bits, sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        float amax = 0.0f;
        std::memcpy(&amax, &bits, sizeof(float));
        return fmaxf(amax, 1e-6f);
    }

    // D[M, N] (FP16, col-major ld=M) = alpha * (scale_W * W_fp8^T) * (scale_X * X_fp8)
    // Requires M % 16 == 0 && N % 16 == 0 && K % 16 == 0!
    // Fully caches opDesc, Adesc, Bdesc, Cdesc, and heuristic algo per (M, N, K) -> ZERO per-call allocs!
    void gemm_tn_f16(int M, int N, int K,
                     const __nv_fp8_e4m3* W_fp8, const float* d_scale_W,
                     const __nv_fp8_e4m3* X_fp8, const float* d_scale_X,
                     __half* Y_f16, cudaStream_t stream, float alpha = 1.0f) {
        uint64_t key = ((uint64_t)(uint32_t)M << 40) | ((uint64_t)(uint32_t)N << 20) | (uint64_t)(uint32_t)K;
        auto it = plan_cache.find(key);
        CachedPlan* plan = nullptr;
        if (it != plan_cache.end()) {
            plan = &it->second;
        } else {
            CachedPlan p;
            CUBLASLT_CHECK(cublasLtMatmulDescCreate(&p.opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
            cublasOperation_t transA = CUBLAS_OP_T, transB = CUBLAS_OP_N;
            int8_t fastAccum = 1;
            CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(p.opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)));
            CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(p.opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)));
            CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(p.opDesc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fastAccum, sizeof(fastAccum)));
            CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(p.opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_W, sizeof(d_scale_W)));
            CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(p.opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_X, sizeof(d_scale_X)));
            CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&p.Adesc, CUDA_R_8F_E4M3, K, M, K));
            CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&p.Bdesc, CUDA_R_8F_E4M3, K, N, K));
            CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&p.Cdesc, CUDA_R_16F,     M, N, M));
            cublasLtMatmulHeuristicResult_t res;
            int returned = 0;
            cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(handle, p.opDesc, p.Adesc, p.Bdesc, p.Cdesc, p.Cdesc, pref, 1, &res, &returned);
            if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
                p.algo = res.algo;
                p.has_algo = true;
            }
            p.last_scale_W = d_scale_W;
            p.last_scale_X = d_scale_X;
            auto ins = plan_cache.emplace(key, p);
            plan = &ins.first->second;
        }

        if (plan->last_scale_W != d_scale_W) {
            CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(plan->opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_W, sizeof(d_scale_W)));
            plan->last_scale_W = d_scale_W;
        }
        if (plan->last_scale_X != d_scale_X) {
            CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(plan->opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_X, sizeof(d_scale_X)));
            plan->last_scale_X = d_scale_X;
        }

        float beta = 0.0f;
        CUBLASLT_CHECK(cublasLtMatmul(
            handle, plan->opDesc, &alpha,
            W_fp8, plan->Adesc, X_fp8, plan->Bdesc,
            &beta, Y_f16, plan->Cdesc, Y_f16, plan->Cdesc,
            plan->has_algo ? &plan->algo : nullptr,
            d_workspace, workspace_bytes, stream));
    }
};
