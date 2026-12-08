#pragma once

#include "gguf.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s); \
        exit(1); \
    } \
} while (0)

#pragma pack(push, 1)
struct block_q8_0   { uint16_t d; int8_t qs[32]; };
struct block_iq4_nl { uint16_t d; uint8_t qs[16]; };
struct block_q4_K   { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct block_q5_K   { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
struct block_q6_K   { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
struct block_iq4_xs { uint16_t d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; };
#pragma pack(pop)

struct alignas(16) block_q8_1 {
    int8_t qs[32];
    __half d;
    __half s;
    int pad[3];
};
static_assert(sizeof(block_q8_1) == 48);

__device__ __constant__ static const int8_t d_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};
static const int8_t h_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

inline float fp16_to_fp32_host(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t out;
    if (e == 0) {
        if (m == 0) out = s;
        else {
            e = 127 - 14;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            out = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) out = s | 0x7F800000u | (m << 13);
    else out = s | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

inline void dequant_iq4_nl_row_host(const uint8_t* src, float* dst, int n) {
    const auto* blocks = reinterpret_cast<const block_iq4_nl*>(src);
    int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        float d = fp16_to_fp32_host(blocks[b].d);
        const uint8_t* qs = blocks[b].qs;
        float* y = dst + b * 32;
        for (int j = 0; j < 16; ++j) {
            y[j]      = d * (float)h_kvalues_iq4nl[qs[j] & 0x0F];
            y[j + 16] = d * (float)h_kvalues_iq4nl[qs[j] >> 4];
        }
    }
}

__device__ __forceinline__ float fp16_to_f32(uint16_t bits) {
    __half h; memcpy(&h, &bits, 2); return __half2float(h);
}
__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float((uint32_t)bits << 16);
}
__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffff, v, offset);
    return v;
}
__device__ __forceinline__ float warp_allreduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, offset));
    return v;
}
__device__ __forceinline__ int warp_allreduce_sum_i32(int v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffff, v, offset);
    return v;
}
__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
__device__ __forceinline__ int load_i32_unaligned(const void* p) {
    int v; memcpy(&v, p, 4); return v;
}

// Register-resident IQ4_NL LUT across warp lanes 0..15 -> 1-cycle __shfl_sync lookup, ZERO __constant__ serialization!
__device__ __forceinline__ int init_iq4nl_warp_lut(int lane) {
    int idx = lane & 15;
    // Loaded once per warp per kernel!
    return (int)(uint8_t)d_kvalues_iq4nl[idx];
}
__device__ __forceinline__ int shfl_iq4nl_pack4(int lut_reg, int nib4) {
    int b0 = __shfl_sync(0xffffffff, lut_reg, (nib4      ) & 0xF);
    int b1 = __shfl_sync(0xffffffff, lut_reg, (nib4 >>  8) & 0xF);
    int b2 = __shfl_sync(0xffffffff, lut_reg, (nib4 >> 16) & 0xF);
    int b3 = __shfl_sync(0xffffffff, lut_reg, (nib4 >> 24) & 0xF);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// ============================================================================
// Fast On-Device FP32 -> Q8_1 Quantizer (1 warp per 32-element block)
// ============================================================================
__global__ void quantize_q8_1_kernel(const float* __restrict__ x, block_q8_1* __restrict__ y, int n_blocks) {
    int b = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    float v = x[(size_t)b * 32 + lane];
    float amax = warp_allreduce_max(fabsf(v));
    float d = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(v * id)));
    y[b].qs[lane] = (int8_t)q;
    int sum_q = warp_allreduce_sum_i32(q);
    if (lane == 0) {
        y[b].d = __float2half(d);
        y[b].s = __float2half(d * (float)sum_q);
    }
}

inline void launch_quantize_q8_1(const float* d_x, block_q8_1* d_y, int total_elems, cudaStream_t stream) {
    int nb = total_elems >> 5;
    quantize_q8_1_kernel<<<(nb + 3) / 4, 128, 0, stream>>>(d_x, d_y, nb);
}

// ============================================================================
// Deduplicated Multi-Token __dp4a Expert Dot Helpers (reads W ONCE for all m tokens!)
// ============================================================================

template<int M>
__device__ __forceinline__ void warp_dot_iq4_xs_q8_1_multi(
    const uint8_t* __restrict__ row_ptr,
    const block_q8_1* __restrict__ x_base,
    const int* __restrict__ tok_b,
    int K, int lane, int lut_reg, float* out)
{
    int nb = K >> 8;
    int x_stride = K >> 5;
    const auto* blocks = reinterpret_cast<const block_iq4_xs*>(row_ptr);
    int sub = lane >> 2;
    int qidx = (lane & 3) * 4;

    float sum[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) sum[t] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const auto& blk = blocks[b];
        float d = fp16_to_f32(blk.d);
        int ls = ((blk.scales_l[sub >> 1] >> (4 * (sub & 1))) & 0x0F) | (((blk.scales_h >> (2 * sub)) & 3) << 4);
        float dl = d * (float)(ls - 32);

        int q4 = __ldg(reinterpret_cast<const int*>(blk.qs + sub * 16 + qidx));
        int w_lo = shfl_iq4nl_pack4(lut_reg, q4 & 0x0F0F0F0F);
        int w_hi = shfl_iq4nl_pack4(lut_reg, (q4 >> 4) & 0x0F0F0F0F);

        int xb_idx = b * 8 + sub;
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            const auto& xb = x_base[(size_t)tok_b[t] * x_stride + xb_idx];
            int x_lo = __ldg(reinterpret_cast<const int*>(xb.qs + qidx));
            int x_hi = __ldg(reinterpret_cast<const int*>(xb.qs + qidx + 16));
            int dp = __dp4a(w_lo, x_lo, 0);
            dp = __dp4a(w_hi, x_hi, dp);
            sum[t] += dl * __half2float(__ldg(&xb.d)) * (float)dp;
        }
    }
    #pragma unroll
    for (int t = 0; t < M; ++t) out[t] = warp_reduce_sum(sum[t]);
}

template<int M>
__device__ __forceinline__ void warp_dot_q4_k_q8_1_multi(
    const uint8_t* __restrict__ row_ptr,
    const block_q8_1* __restrict__ x_base,
    const int* __restrict__ tok_b,
    int K, int lane, float* out)
{
    int nb = K >> 8;
    int x_stride = K >> 5;
    const auto* blocks = reinterpret_cast<const block_q4_K*>(row_ptr);
    int g = lane >> 3;
    int qidx = (lane & 7) * 4;
    bool is_lane0 = ((lane & 7) == 0);

    float sum[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) sum[t] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const auto& blk = blocks[b];
        float d = fp16_to_f32(blk.d), dmin = fp16_to_f32(blk.dmin);
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(2 * g,     blk.scales, sc1, m1);
        get_scale_min_k4(2 * g + 1, blk.scales, sc2, m2);

        int q4 = __ldg(reinterpret_cast<const int*>(blk.qs + g * 32 + qidx));
        int w1 = q4 & 0x0F0F0F0F;
        int w2 = (q4 >> 4) & 0x0F0F0F0F;
        float ds1 = d * (float)sc1, ds2 = d * (float)sc2;

        int xb1_idx = b * 8 + 2 * g;
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            const auto& xb1 = x_base[(size_t)tok_b[t] * x_stride + xb1_idx];
            const auto& xb2 = x_base[(size_t)tok_b[t] * x_stride + xb1_idx + 1];
            int x1 = __ldg(reinterpret_cast<const int*>(xb1.qs + qidx));
            int x2 = __ldg(reinterpret_cast<const int*>(xb2.qs + qidx));
            sum[t] += ds1 * __half2float(__ldg(&xb1.d)) * (float)__dp4a(w1, x1, 0)
                    + ds2 * __half2float(__ldg(&xb2.d)) * (float)__dp4a(w2, x2, 0);
            if (is_lane0) sum[t] -= dmin * ((float)m1 * __half2float(__ldg(&xb1.s)) + (float)m2 * __half2float(__ldg(&xb2.s)));
        }
    }
    #pragma unroll
    for (int t = 0; t < M; ++t) out[t] = warp_reduce_sum(sum[t]);
}

template<int M>
__device__ __forceinline__ void warp_dot_q5_k_q8_1_multi(
    const uint8_t* __restrict__ row_ptr,
    const block_q8_1* __restrict__ x_base,
    const int* __restrict__ tok_b,
    int K, int lane, float* out)
{
    int nb = K >> 8;
    int x_stride = K >> 5;
    const auto* blocks = reinterpret_cast<const block_q5_K*>(row_ptr);
    int g = lane >> 3;
    int qidx = (lane & 7) * 4;
    uint32_t u1 = 1u << (2 * g), u2 = 1u << (2 * g + 1);
    bool is_lane0 = ((lane & 7) == 0);

    float sum[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) sum[t] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const auto& blk = blocks[b];
        float d = fp16_to_f32(blk.d), dmin = fp16_to_f32(blk.dmin);
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(2 * g,     blk.scales, sc1, m1);
        get_scale_min_k4(2 * g + 1, blk.scales, sc2, m2);

        int q4  = __ldg(reinterpret_cast<const int*>(blk.qs + g * 32 + qidx));
        int qh4 = __ldg(reinterpret_cast<const int*>(blk.qh + qidx));
        int h1 = (((qh4 & u1) ? 16 : 0))
               | ((((qh4 >> 8)  & u1) ? 16 : 0) << 8)
               | ((((qh4 >> 16) & u1) ? 16 : 0) << 16)
               | ((((qh4 >> 24) & u1) ? 16 : 0) << 24);
        int h2 = (((qh4 & u2) ? 16 : 0))
               | ((((qh4 >> 8)  & u2) ? 16 : 0) << 8)
               | ((((qh4 >> 16) & u2) ? 16 : 0) << 16)
               | ((((qh4 >> 24) & u2) ? 16 : 0) << 24);
        int w1 = (q4 & 0x0F0F0F0F) | h1;
        int w2 = ((q4 >> 4) & 0x0F0F0F0F) | h2;
        float ds1 = d * (float)sc1, ds2 = d * (float)sc2;

        int xb1_idx = b * 8 + 2 * g;
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            const auto& xb1 = x_base[(size_t)tok_b[t] * x_stride + xb1_idx];
            const auto& xb2 = x_base[(size_t)tok_b[t] * x_stride + xb1_idx + 1];
            int x1 = *reinterpret_cast<const int*>(xb1.qs + qidx);
            int x2 = *reinterpret_cast<const int*>(xb2.qs + qidx);
            sum[t] += ds1 * __half2float(xb1.d) * (float)__dp4a(w1, x1, 0)
                    + ds2 * __half2float(xb2.d) * (float)__dp4a(w2, x2, 0);
            if (is_lane0) sum[t] -= dmin * ((float)m1 * __half2float(xb1.s) + (float)m2 * __half2float(xb2.s));
        }
    }
    #pragma unroll
    for (int t = 0; t < M; ++t) out[t] = warp_reduce_sum(sum[t]);
}

template<int M>
__device__ __forceinline__ void warp_dot_expert_multi(
    const uint8_t* row_ptr, GGMLType type, const block_q8_1* x_base,
    const int* tok_b, int K, int lane, int lut_reg, float* out)
{
    if (type == GGMLType::IQ4_XS)      warp_dot_iq4_xs_q8_1_multi<M>(row_ptr, x_base, tok_b, K, lane, lut_reg, out);
    else if (type == GGMLType::Q4_K)   warp_dot_q4_k_q8_1_multi<M>(row_ptr, x_base, tok_b, K, lane, out);
    else                               warp_dot_q5_k_q8_1_multi<M>(row_ptr, x_base, tok_b, K, lane, out);
}

// ============================================================================
// Deduplicated Fused Multi-Expert GPU Kernels (reads each unique expert ONCE!)
// ============================================================================

struct GPUUniqueExpert {
    const uint8_t* d_gate;
    const uint8_t* d_up;
    const uint8_t* d_down;
    int m;             // 1..8 tokens hitting this expert
    int act_off;       // starting slot in d_task_act_f32 [0..63]
    int tok_b[8];
    float weight[8];
};

// Zero-CPU-Sync On-Device GPU Expert Deduplication & UVA Miss Resolver (1 block, < 3 us!)
// Resolves VRAM hits via d_key_to_slot and misses directly to UVA-mapped pinned host RAM (d_host_base)!
__global__ void gpu_moe_build_unique_uva_kernel(
    const int* __restrict__ top_ids,       // [B * 8]
    const float* __restrict__ top_weights, // [B * 8]
    const int32_t* __restrict__ key_to_slot,
    const uint8_t* __restrict__ d_slab,
    const uint8_t* __restrict__ d_host_base,
    size_t slot_stride, size_t host_exp_stride,
    size_t gate_bytes, size_t up_bytes,
    int il, int n_experts, int B,
    GPUUniqueExpert* __restrict__ out_exps,
    int* __restrict__ out_n_unique)
{
    if (threadIdx.x != 0) return;
    int exp_pos_map[256];
    for (int i = 0; i < n_experts; ++i) exp_pos_map[i] = -1;
    int n_u = 0;
    int total_acts = 0;
    for (int b = 0; b < B; ++b) {
        for (int k = 0; k < 8; ++k) {
            int e = top_ids[b * 8 + k];
            float w = top_weights[b * 8 + k];
            int u = exp_pos_map[e];
            if (u < 0) {
                u = n_u++;
                exp_pos_map[e] = u;
                int slot = key_to_slot[il * n_experts + e];
                const uint8_t* base = (slot >= 0)
                    ? (d_slab + (size_t)slot * slot_stride)
                    : (d_host_base + (size_t)e * host_exp_stride);
                out_exps[u].d_gate = base;
                out_exps[u].d_up   = base + gate_bytes;
                out_exps[u].d_down = base + gate_bytes + up_bytes;
                out_exps[u].m = 0;
            }
            if (out_exps[u].m < 8) {
                int c = out_exps[u].m++;
                out_exps[u].tok_b[c]  = b;
                out_exps[u].weight[c] = w;
            }
        }
    }
    for (int u = 0; u < n_u; ++u) {
        out_exps[u].act_off = total_acts;
        total_acts += out_exps[u].m;
    }
    *out_n_unique = n_u;
}

// Device-driven indirect grid wrapper: launches up to max_u=64 blocks in y, skips u >= *d_n_unique (CUDA Graph safe!)
__global__ void moe_gpu_unique_gu_swiglu_q8_1_indirect_kernel(
    const GPUUniqueExpert* __restrict__ exps,
    const int* __restrict__ d_n_unique,
    const block_q8_1* __restrict__ x_q8_1,
    block_q8_1* __restrict__ act_q8_1,
    GGMLType gate_type, GGMLType up_type,
    size_t gate_rb, size_t up_rb, int D, int F)
{
    int u = blockIdx.y;
    if (u >= *d_n_unique) return;
    int blk_row0 = blockIdx.x * 32;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int lut_reg = init_iq4nl_warp_lut(lane);
    const auto& ex = exps[u];
    __shared__ float s_act[8][32];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int local_r = wid * 4 + j;
        int row = blk_row0 + local_r;
        float g[8], up[8];
        auto run_gu = [&](int off, int cnt) {
            if (cnt == 1)      { warp_dot_expert_multi<1>(ex.d_gate + (size_t)row * gate_rb, gate_type, x_q8_1, ex.tok_b + off, D, lane, lut_reg, g + off); warp_dot_expert_multi<1>(ex.d_up + (size_t)row * up_rb, up_type, x_q8_1, ex.tok_b + off, D, lane, lut_reg, up + off); }
            else if (cnt == 2) { warp_dot_expert_multi<2>(ex.d_gate + (size_t)row * gate_rb, gate_type, x_q8_1, ex.tok_b + off, D, lane, lut_reg, g + off); warp_dot_expert_multi<2>(ex.d_up + (size_t)row * up_rb, up_type, x_q8_1, ex.tok_b + off, D, lane, lut_reg, up + off); }
            else if (cnt == 3) { warp_dot_expert_multi<3>(ex.d_gate + (size_t)row * gate_rb, gate_type, x_q8_1, ex.tok_b + off, D, lane, lut_reg, g + off); warp_dot_expert_multi<3>(ex.d_up + (size_t)row * up_rb, up_type, x_q8_1, ex.tok_b + off, D, lane, lut_reg, up + off); }
            else               { warp_dot_expert_multi<4>(ex.d_gate + (size_t)row * gate_rb, gate_type, x_q8_1, ex.tok_b + off, D, lane, lut_reg, g + off); warp_dot_expert_multi<4>(ex.d_up + (size_t)row * up_rb, up_type, x_q8_1, ex.tok_b + off, D, lane, lut_reg, up + off); }
        };
        if (ex.m <= 4) run_gu(0, ex.m);
        else { run_gu(0, 4); run_gu(4, ex.m - 4); }
        if (lane == 0) {
            for (int r = 0; r < ex.m; ++r) s_act[r][local_r] = (g[r] / (1.0f + expf(-g[r]))) * up[r];
        }
    }
    __syncthreads();
    if (wid < ex.m) {
        float v = s_act[wid][lane];
        float amax = warp_allreduce_max(fabsf(v));
        float d = amax / 127.0f, id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(v * id)));
        int sum_q = warp_allreduce_sum_i32(q);
        block_q8_1& dst = act_q8_1[(size_t)(ex.act_off + wid) * (F >> 5) + blockIdx.x];
        dst.qs[lane] = (int8_t)q;
        if (lane == 0) { dst.d = __float2half(d); dst.s = __float2half(d * (float)sum_q); }
    }
}

__global__ void moe_gpu_unique_down_accum_indirect_kernel(
    const GPUUniqueExpert* __restrict__ exps,
    const int* __restrict__ d_n_unique,
    const block_q8_1* __restrict__ act_q8_1,
    float* __restrict__ block_out,
    GGMLType down_type, size_t down_rb, int B, int D, int F)
{
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= D) return;
    int n_unique = *d_n_unique;
    int lut_reg = init_iq4nl_warp_lut(lane);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int u = 0; u < n_unique; ++u) {
        const auto& ex = exps[u];
        int act_idx[8] = { ex.act_off, ex.act_off+1, ex.act_off+2, ex.act_off+3, ex.act_off+4, ex.act_off+5, ex.act_off+6, ex.act_off+7 };
        float v[8];
        auto run_dn = [&](int off, int cnt) {
            if (cnt == 1)      warp_dot_expert_multi<1>(ex.d_down + (size_t)row * down_rb, down_type, act_q8_1, act_idx + off, F, lane, lut_reg, v + off);
            else if (cnt == 2) warp_dot_expert_multi<2>(ex.d_down + (size_t)row * down_rb, down_type, act_q8_1, act_idx + off, F, lane, lut_reg, v + off);
            else if (cnt == 3) warp_dot_expert_multi<3>(ex.d_down + (size_t)row * down_rb, down_type, act_q8_1, act_idx + off, F, lane, lut_reg, v + off);
            else               warp_dot_expert_multi<4>(ex.d_down + (size_t)row * down_rb, down_type, act_q8_1, act_idx + off, F, lane, lut_reg, v + off);
        };
        if (ex.m <= 4) run_dn(0, ex.m);
        else { run_dn(0, 4); run_dn(4, ex.m - 4); }
        if (lane == 0) { for (int r = 0; r < ex.m; ++r) acc[ex.tok_b[r]] += ex.weight[r] * v[r]; }
    }
    if (lane == 0) { for (int b = 0; b < B; ++b) block_out[(size_t)b * D + row] = acc[b]; }
}

// Grid = (F / 32, n_unique), Block = 256 (8 warps)
// Each block computes 32 rows of F (= 1 exact Q8_1 block per token) and writes act_q8_1 DIRECTLY —
// eliminates d_task_act_f32 VRAM roundtrip and 40 quantize_q8_1 launches per step!
__global__ void moe_gpu_unique_gu_swiglu_q8_1_kernel(
    const GPUUniqueExpert* __restrict__ exps,
    const block_q8_1* __restrict__ x_q8_1,
    block_q8_1* __restrict__ act_q8_1,
    GGMLType gate_type, GGMLType up_type,
    size_t gate_rb, size_t up_rb, int D, int F)
{
    int blk_row0 = blockIdx.x * 32;
    int u    = blockIdx.y;
    int wid  = threadIdx.x >> 5; // 0..7
    int lane = threadIdx.x & 31;

    int lut_reg = init_iq4nl_warp_lut(lane);
    const auto& ex = exps[u];

    __shared__ float s_act[8][32];

    // Each of the 8 warps computes 4 rows of the 32-row Q8_1 block
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int local_r = wid * 4 + j;
        int row = blk_row0 + local_r;
        float g[8], up[8];

        auto run_gu = [&](int off, int cnt) {
            if (cnt == 1) {
                warp_dot_expert_multi<1>(ex.d_gate + (size_t)row * gate_rb, gate_type, x_q8_1, ex.tok_b + off, D, lane, lut_reg, g + off);
                warp_dot_expert_multi<1>(ex.d_up   + (size_t)row * up_rb,   up_type,   x_q8_1, ex.tok_b + off, D, lane, lut_reg, up + off);
            } else if (cnt == 2) {
                warp_dot_expert_multi<2>(ex.d_gate + (size_t)row * gate_rb, gate_type, x_q8_1, ex.tok_b + off, D, lane, lut_reg, g + off);
                warp_dot_expert_multi<2>(ex.d_up   + (size_t)row * up_rb,   up_type,   x_q8_1, ex.tok_b + off, D, lane, lut_reg, up + off);
            } else if (cnt == 3) {
                warp_dot_expert_multi<3>(ex.d_gate + (size_t)row * gate_rb, gate_type, x_q8_1, ex.tok_b + off, D, lane, lut_reg, g + off);
                warp_dot_expert_multi<3>(ex.d_up   + (size_t)row * up_rb,   up_type,   x_q8_1, ex.tok_b + off, D, lane, lut_reg, up + off);
            } else {
                warp_dot_expert_multi<4>(ex.d_gate + (size_t)row * gate_rb, gate_type, x_q8_1, ex.tok_b + off, D, lane, lut_reg, g + off);
                warp_dot_expert_multi<4>(ex.d_up   + (size_t)row * up_rb,   up_type,   x_q8_1, ex.tok_b + off, D, lane, lut_reg, up + off);
            }
        };
        if (ex.m <= 4) { run_gu(0, ex.m); }
        else           { run_gu(0, 4); run_gu(4, ex.m - 4); }

        if (lane == 0) {
            for (int r = 0; r < ex.m; ++r) {
                s_act[r][local_r] = (g[r] / (1.0f + expf(-g[r]))) * up[r];
            }
        }
    }
    __syncthreads();

    // Warp wid (0..ex.m-1) quantizes all 32 elements of token wid into 1 block_q8_1!
    if (wid < ex.m) {
        float v = s_act[wid][lane];
        float amax = warp_allreduce_max(fabsf(v));
        float d = amax / 127.0f;
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(v * id)));
        int sum_q = warp_allreduce_sum_i32(q);
        block_q8_1& dst = act_q8_1[(size_t)(ex.act_off + wid) * (F >> 5) + blockIdx.x];
        dst.qs[lane] = (int8_t)q;
        if (lane == 0) {
            dst.d = __float2half(d);
            dst.s = __float2half(d * (float)sum_q);
        }
    }
}

// Grid = (F / 8, n_unique), Block = 256 (8 warps)
__global__ void moe_gpu_unique_gu_swiglu_kernel(
    const GPUUniqueExpert* __restrict__ exps,
    const block_q8_1* __restrict__ x_q8_1,
    float* __restrict__ act_out,
    GGMLType gate_type, GGMLType up_type,
    size_t gate_rb, size_t up_rb, int D, int F)
{
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    int u   = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (row >= F) return;

    int lut_reg = init_iq4nl_warp_lut(lane);
    const auto& ex = exps[u];
    float g[8], up[8];

    auto run_gu = [&](int off, int cnt) {
        if (cnt == 1) {
            warp_dot_expert_multi<1>(ex.d_gate + (size_t)row * gate_rb, gate_type, x_q8_1, ex.tok_b + off, D, lane, lut_reg, g + off);
            warp_dot_expert_multi<1>(ex.d_up   + (size_t)row * up_rb,   up_type,   x_q8_1, ex.tok_b + off, D, lane, lut_reg, up + off);
        } else if (cnt == 2) {
            warp_dot_expert_multi<2>(ex.d_gate + (size_t)row * gate_rb, gate_type, x_q8_1, ex.tok_b + off, D, lane, lut_reg, g + off);
            warp_dot_expert_multi<2>(ex.d_up   + (size_t)row * up_rb,   up_type,   x_q8_1, ex.tok_b + off, D, lane, lut_reg, up + off);
        } else if (cnt == 3) {
            warp_dot_expert_multi<3>(ex.d_gate + (size_t)row * gate_rb, gate_type, x_q8_1, ex.tok_b + off, D, lane, lut_reg, g + off);
            warp_dot_expert_multi<3>(ex.d_up   + (size_t)row * up_rb,   up_type,   x_q8_1, ex.tok_b + off, D, lane, lut_reg, up + off);
        } else {
            warp_dot_expert_multi<4>(ex.d_gate + (size_t)row * gate_rb, gate_type, x_q8_1, ex.tok_b + off, D, lane, lut_reg, g + off);
            warp_dot_expert_multi<4>(ex.d_up   + (size_t)row * up_rb,   up_type,   x_q8_1, ex.tok_b + off, D, lane, lut_reg, up + off);
        }
    };
    if (ex.m <= 4) {
        run_gu(0, ex.m);
    } else {
        run_gu(0, 4);
        run_gu(4, ex.m - 4);
    }

    if (lane == 0) {
        for (int r = 0; r < ex.m; ++r) {
            act_out[(size_t)(ex.act_off + r) * F + row] = (g[r] / (1.0f + expf(-g[r]))) * up[r];
        }
    }
}

// Grid = (D / 8), Block = 256 (8 warps) -> reads each unique expert's down row ONCE for ALL B tokens!
__global__ void moe_gpu_unique_down_accum_kernel(
    const GPUUniqueExpert* __restrict__ exps, int n_unique,
    const block_q8_1* __restrict__ act_q8_1,
    float* __restrict__ block_out,
    GGMLType down_type, size_t down_rb, int B, int D, int F)
{
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= D) return;

    int lut_reg = init_iq4nl_warp_lut(lane);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int u = 0; u < n_unique; ++u) {
        const auto& ex = exps[u];
        int act_idx[8] = {
            ex.act_off,     ex.act_off + 1, ex.act_off + 2, ex.act_off + 3,
            ex.act_off + 4, ex.act_off + 5, ex.act_off + 6, ex.act_off + 7
        };
        float v[8];
        auto run_dn = [&](int off, int cnt) {
            if (cnt == 1)      warp_dot_expert_multi<1>(ex.d_down + (size_t)row * down_rb, down_type, act_q8_1, act_idx + off, F, lane, lut_reg, v + off);
            else if (cnt == 2) warp_dot_expert_multi<2>(ex.d_down + (size_t)row * down_rb, down_type, act_q8_1, act_idx + off, F, lane, lut_reg, v + off);
            else if (cnt == 3) warp_dot_expert_multi<3>(ex.d_down + (size_t)row * down_rb, down_type, act_q8_1, act_idx + off, F, lane, lut_reg, v + off);
            else               warp_dot_expert_multi<4>(ex.d_down + (size_t)row * down_rb, down_type, act_q8_1, act_idx + off, F, lane, lut_reg, v + off);
        };
        if (ex.m <= 4) {
            run_dn(0, ex.m);
        } else {
            run_dn(0, 4);
            run_dn(4, ex.m - 4);
        }

        if (lane == 0) {
            for (int r = 0; r < ex.m; ++r) acc[ex.tok_b[r]] += ex.weight[r] * v[r];
        }
    }
    if (lane == 0) {
        for (int b = 0; b < B; ++b) block_out[(size_t)b * D + row] = acc[b];
    }
}

// ============================================================================
// v1.1 Zero-Copy MMQ Prefill Kernels (Direct Quantized W x Q8_1 DP4A — ZERO d_W_fp16!)
// ============================================================================

// Gather m rows from src_all[tok_idx[t]] and quantize directly into contiguous Q8_1 [m, D/32]
// Grid = ((m * (D/32) + 3) / 4), Block = 128 (4 warps)
__global__ void gather_quantize_q8_1_kernel(
    const float* __restrict__ src_all,
    const int* __restrict__ tok_idx,
    block_q8_1* __restrict__ dst_q8_1,
    int m, int D)
{
    int nb_row = D >> 5;
    int gb = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (gb >= m * nb_row) return;
    int t = gb / nb_row;
    int b = gb - t * nb_row;
    int src_row = tok_idx[t];
    float v = src_all[(size_t)src_row * D + (b << 5) + lane];
    float amax = warp_allreduce_max(fabsf(v));
    float d = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(v * id)));
    dst_q8_1[gb].qs[lane] = (int8_t)q;
    int sum_q = warp_allreduce_sum_i32(q);
    if (lane == 0) {
        dst_q8_1[gb].d = __float2half(d);
        dst_q8_1[gb].s = __float2half(d * (float)sum_q);
    }
}

template<int M>
__device__ __forceinline__ void warp_dot_iq4_xs_q8_1_contig(
    const uint8_t* __restrict__ row_ptr,
    const block_q8_1* __restrict__ x_base,
    int K, int lane, int lut_reg, float* out)
{
    int nb = K >> 8;
    int x_stride = K >> 5;
    const auto* blocks = reinterpret_cast<const block_iq4_xs*>(row_ptr);
    int sub = lane >> 2;
    int qidx = (lane & 3) * 4;

    float sum[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) sum[t] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const auto& blk = blocks[b];
        float d = fp16_to_f32(blk.d);
        int ls = ((blk.scales_l[sub >> 1] >> (4 * (sub & 1))) & 0x0F) | (((blk.scales_h >> (2 * sub)) & 3) << 4);
        float dl = d * (float)(ls - 32);

        int q4 = __ldg(reinterpret_cast<const int*>(blk.qs + sub * 16 + qidx));
        int w_lo = shfl_iq4nl_pack4(lut_reg, q4 & 0x0F0F0F0F);
        int w_hi = shfl_iq4nl_pack4(lut_reg, (q4 >> 4) & 0x0F0F0F0F);

        int xb_idx = b * 8 + sub;
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            const auto& xb = x_base[(size_t)t * x_stride + xb_idx];
            int x_lo = __ldg(reinterpret_cast<const int*>(xb.qs + qidx));
            int x_hi = __ldg(reinterpret_cast<const int*>(xb.qs + qidx + 16));
            int dp = __dp4a(w_lo, x_lo, 0);
            dp = __dp4a(w_hi, x_hi, dp);
            sum[t] += dl * __half2float(__ldg(&xb.d)) * (float)dp;
        }
    }
    #pragma unroll
    for (int t = 0; t < M; ++t) out[t] = warp_reduce_sum(sum[t]);
}

template<int M>
__device__ __forceinline__ void warp_dot_q4_k_q8_1_contig(
    const uint8_t* __restrict__ row_ptr,
    const block_q8_1* __restrict__ x_base,
    int K, int lane, float* out)
{
    int nb = K >> 8;
    int x_stride = K >> 5;
    const auto* blocks = reinterpret_cast<const block_q4_K*>(row_ptr);
    int g = lane >> 3;
    int qidx = (lane & 7) * 4;
    bool is_lane0 = ((lane & 7) == 0);

    float sum[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) sum[t] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const auto& blk = blocks[b];
        float d = fp16_to_f32(blk.d), dmin = fp16_to_f32(blk.dmin);
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(2 * g,     blk.scales, sc1, m1);
        get_scale_min_k4(2 * g + 1, blk.scales, sc2, m2);

        int q4 = __ldg(reinterpret_cast<const int*>(blk.qs + g * 32 + qidx));
        int w1 = q4 & 0x0F0F0F0F;
        int w2 = (q4 >> 4) & 0x0F0F0F0F;
        float ds1 = d * (float)sc1, ds2 = d * (float)sc2;

        int xb1_idx = b * 8 + 2 * g;
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            const auto& xb1 = x_base[(size_t)t * x_stride + xb1_idx];
            const auto& xb2 = x_base[(size_t)t * x_stride + xb1_idx + 1];
            int x1 = __ldg(reinterpret_cast<const int*>(xb1.qs + qidx));
            int x2 = __ldg(reinterpret_cast<const int*>(xb2.qs + qidx));
            sum[t] += ds1 * __half2float(__ldg(&xb1.d)) * (float)__dp4a(w1, x1, 0)
                    + ds2 * __half2float(__ldg(&xb2.d)) * (float)__dp4a(w2, x2, 0);
            if (is_lane0) sum[t] -= dmin * ((float)m1 * __half2float(__ldg(&xb1.s)) + (float)m2 * __half2float(__ldg(&xb2.s)));
        }
    }
    #pragma unroll
    for (int t = 0; t < M; ++t) out[t] = warp_reduce_sum(sum[t]);
}

template<int M>
__device__ __forceinline__ void warp_dot_q5_k_q8_1_contig(
    const uint8_t* __restrict__ row_ptr,
    const block_q8_1* __restrict__ x_base,
    int K, int lane, float* out)
{
    int nb = K >> 8;
    int x_stride = K >> 5;
    const auto* blocks = reinterpret_cast<const block_q5_K*>(row_ptr);
    int g = lane >> 3;
    int qidx = (lane & 7) * 4;
    uint32_t u1 = 1u << (2 * g), u2 = 1u << (2 * g + 1);
    bool is_lane0 = ((lane & 7) == 0);

    float sum[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) sum[t] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const auto& blk = blocks[b];
        float d = fp16_to_f32(blk.d), dmin = fp16_to_f32(blk.dmin);
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(2 * g,     blk.scales, sc1, m1);
        get_scale_min_k4(2 * g + 1, blk.scales, sc2, m2);

        int q4  = __ldg(reinterpret_cast<const int*>(blk.qs + g * 32 + qidx));
        int qh4 = __ldg(reinterpret_cast<const int*>(blk.qh + qidx));
        int h1 = (((qh4 & u1) ? 16 : 0))
               | ((((qh4 >> 8)  & u1) ? 16 : 0) << 8)
               | ((((qh4 >> 16) & u1) ? 16 : 0) << 16)
               | ((((qh4 >> 24) & u1) ? 16 : 0) << 24);
        int h2 = (((qh4 & u2) ? 16 : 0))
               | ((((qh4 >> 8)  & u2) ? 16 : 0) << 8)
               | ((((qh4 >> 16) & u2) ? 16 : 0) << 16)
               | ((((qh4 >> 24) & u2) ? 16 : 0) << 24);
        int w1 = (q4 & 0x0F0F0F0F) | h1;
        int w2 = ((q4 >> 4) & 0x0F0F0F0F) | h2;
        float ds1 = d * (float)sc1, ds2 = d * (float)sc2;

        int xb1_idx = b * 8 + 2 * g;
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            const auto& xb1 = x_base[(size_t)t * x_stride + xb1_idx];
            const auto& xb2 = x_base[(size_t)t * x_stride + xb1_idx + 1];
            int x1 = __ldg(reinterpret_cast<const int*>(xb1.qs + qidx));
            int x2 = __ldg(reinterpret_cast<const int*>(xb2.qs + qidx));
            sum[t] += ds1 * __half2float(__ldg(&xb1.d)) * (float)__dp4a(w1, x1, 0)
                    + ds2 * __half2float(__ldg(&xb2.d)) * (float)__dp4a(w2, x2, 0);
            if (is_lane0) sum[t] -= dmin * ((float)m1 * __half2float(__ldg(&xb1.s)) + (float)m2 * __half2float(__ldg(&xb2.s)));
        }
    }
    #pragma unroll
    for (int t = 0; t < M; ++t) out[t] = warp_reduce_sum(sum[t]);
}

template<int M>
__device__ __forceinline__ void warp_dot_expert_contig(
    const uint8_t* row_ptr, GGMLType type, const block_q8_1* x_base,
    int K, int lane, int lut_reg, float* out)
{
    if (type == GGMLType::IQ4_XS)      warp_dot_iq4_xs_q8_1_contig<M>(row_ptr, x_base, K, lane, lut_reg, out);
    else if (type == GGMLType::Q4_K)   warp_dot_q4_k_q8_1_contig<M>(row_ptr, x_base, K, lane, out);
    else                               warp_dot_q5_k_q8_1_contig<M>(row_ptr, x_base, K, lane, out);
}

// Fused Zero-Copy MMQ Prefill: Gate + Up + SwiGLU -> Q8_1 (BM=8 tokens x BN=32 rows per block!)
// Grid = dim3(F / 32, (m + 7) / 8), Block = 256 (8 warps)
__global__ void mmq_expert_gu_swiglu_q8_1_kernel(
    const uint8_t* __restrict__ d_gate,
    const uint8_t* __restrict__ d_up,
    const block_q8_1* __restrict__ x_q8_1,
    block_q8_1* __restrict__ act_q8_1,
    GGMLType gate_type, GGMLType up_type,
    size_t gate_rb, size_t up_rb,
    int m, int D, int F)
{
    int blk_row0 = blockIdx.x * 32;
    int t0   = blockIdx.y * 8;
    int cnt  = min(8, m - t0);
    if (cnt <= 0) return;

    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int lut_reg = init_iq4nl_warp_lut(lane);
    const block_q8_1* x_tile = x_q8_1 + (size_t)t0 * (D >> 5);

    __shared__ float s_act[8][32];

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int local_r = wid * 4 + j;
        int row = blk_row0 + local_r;
        const uint8_t* gr = d_gate + (size_t)row * gate_rb;
        const uint8_t* ur = d_up   + (size_t)row * up_rb;
        float g[8], u[8];

        if (cnt == 8) {
            warp_dot_expert_contig<8>(gr, gate_type, x_tile, D, lane, lut_reg, g);
            warp_dot_expert_contig<8>(ur, up_type,   x_tile, D, lane, lut_reg, u);
        } else {
            auto run_part = [&](int off, int c) {
                const block_q8_1* xp = x_tile + (size_t)off * (D >> 5);
                if (c == 1)      { warp_dot_expert_contig<1>(gr, gate_type, xp, D, lane, lut_reg, g + off); warp_dot_expert_contig<1>(ur, up_type, xp, D, lane, lut_reg, u + off); }
                else if (c == 2) { warp_dot_expert_contig<2>(gr, gate_type, xp, D, lane, lut_reg, g + off); warp_dot_expert_contig<2>(ur, up_type, xp, D, lane, lut_reg, u + off); }
                else if (c == 3) { warp_dot_expert_contig<3>(gr, gate_type, xp, D, lane, lut_reg, g + off); warp_dot_expert_contig<3>(ur, up_type, xp, D, lane, lut_reg, u + off); }
                else             { warp_dot_expert_contig<4>(gr, gate_type, xp, D, lane, lut_reg, g + off); warp_dot_expert_contig<4>(ur, up_type, xp, D, lane, lut_reg, u + off); }
            };
            if (cnt <= 4) run_part(0, cnt);
            else { run_part(0, 4); run_part(4, cnt - 4); }
        }

        if (lane == 0) {
            for (int t = 0; t < cnt; ++t) {
                s_act[t][local_r] = (g[t] / (1.0f + expf(-g[t]))) * u[t];
            }
        }
    }
    __syncthreads();

    if (wid < cnt) {
        float v = s_act[wid][lane];
        float amax = warp_allreduce_max(fabsf(v));
        float d = amax / 127.0f;
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(v * id)));
        int sum_q = warp_allreduce_sum_i32(q);
        block_q8_1& dst = act_q8_1[(size_t)(t0 + wid) * (F >> 5) + blockIdx.x];
        dst.qs[lane] = (int8_t)q;
        if (lane == 0) {
            dst.d = __float2half(d);
            dst.s = __float2half(d * (float)sum_q);
        }
    }
}

// Fused Zero-Copy MMQ Prefill: Down + Weighted Scatter-Add directly into d_pf_bo_all!
// Grid = dim3(D / 8, (m + 7) / 8), Block = 256 (8 warps, 1 warp/row)
__global__ void mmq_expert_down_scatter_kernel(
    const uint8_t* __restrict__ d_down,
    const block_q8_1* __restrict__ act_q8_1,
    const int* __restrict__ tok_idx,
    const float* __restrict__ tok_w,
    float* __restrict__ bo_all,
    GGMLType down_type, size_t down_rb,
    int m, int D, int F)
{
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    int t0  = blockIdx.y * 8;
    int cnt = min(8, m - t0);
    if (row >= D || cnt <= 0) return;

    int lane = threadIdx.x & 31;
    int lut_reg = init_iq4nl_warp_lut(lane);
    const uint8_t* dr = d_down + (size_t)row * down_rb;
    const block_q8_1* a_tile = act_q8_1 + (size_t)t0 * (F >> 5);
    float v[8];

    if (cnt == 8) {
        warp_dot_expert_contig<8>(dr, down_type, a_tile, F, lane, lut_reg, v);
    } else {
        auto run_part = [&](int off, int c) {
            const block_q8_1* ap = a_tile + (size_t)off * (F >> 5);
            if (c == 1)      warp_dot_expert_contig<1>(dr, down_type, ap, F, lane, lut_reg, v + off);
            else if (c == 2) warp_dot_expert_contig<2>(dr, down_type, ap, F, lane, lut_reg, v + off);
            else if (c == 3) warp_dot_expert_contig<3>(dr, down_type, ap, F, lane, lut_reg, v + off);
            else             warp_dot_expert_contig<4>(dr, down_type, ap, F, lane, lut_reg, v + off);
        };
        if (cnt <= 4) run_part(0, cnt);
        else { run_part(0, 4); run_part(4, cnt - 4); }
    }

    if (lane == 0) {
        for (int t = 0; t < cnt; ++t) {
            bo_all[(size_t)tok_idx[t0 + t] * D + row] += tok_w[t0 + t] * v[t];
        }
    }
}

// ============================================================================
// FR-Spec Indexed Q6_K Draft Head + Batched Full-Vocab GPU Argmax (Zero D2H!)
// ============================================================================

__global__ void gemv_q6_k_indexed_dp4a_argmax_stage1(
    const uint8_t* __restrict__ W,
    const int32_t* __restrict__ draft_rows,
    const block_q8_1* __restrict__ xq,
    float* __restrict__ blk_max_val,
    int32_t* __restrict__ blk_max_id,
    int n_draft, int K)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int idx = blockIdx.x * 8 + wid;

    float val = -1e30f;
    int32_t orig_row = 0;

    if (idx < n_draft) {
        orig_row = draft_rows[idx];
        int nb = K >> 8;
        const auto* blocks = reinterpret_cast<const block_q6_K*>(W + (size_t)orig_row * nb * sizeof(block_q6_K));
        int is = lane >> 4;
        float sum = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const auto& blk = blocks[b];
            float d = fp16_to_f32(blk.d);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint8_t* ql = blk.ql + half * 64;
                const uint8_t* qh = blk.qh + half * 32;
                const int8_t*  sc = blk.scales + half * 8;
                uint8_t qhv = qh[lane];
                int q1 = (int)((ql[lane]      & 0x0F) | (((qhv >> 0) & 3) << 4)) - 32;
                int q2 = (int)((ql[lane + 32] & 0x0F) | (((qhv >> 2) & 3) << 4)) - 32;
                int q3 = (int)((ql[lane]      >> 4)   | (((qhv >> 4) & 3) << 4)) - 32;
                int q4 = (int)((ql[lane + 32] >> 4)   | (((qhv >> 6) & 3) << 4)) - 32;
                const auto& x0 = xq[b * 8 + half * 4 + 0];
                const auto& x1 = xq[b * 8 + half * 4 + 1];
                const auto& x2 = xq[b * 8 + half * 4 + 2];
                const auto& x3 = xq[b * 8 + half * 4 + 3];
                sum += d * (
                    (float)(sc[is + 0] * q1) * __half2float(x0.d) * (float)x0.qs[lane] +
                    (float)(sc[is + 2] * q2) * __half2float(x1.d) * (float)x1.qs[lane] +
                    (float)(sc[is + 4] * q3) * __half2float(x2.d) * (float)x2.qs[lane] +
                    (float)(sc[is + 6] * q4) * __half2float(x3.d) * (float)x3.qs[lane]
                );
            }
        }
        val = warp_reduce_sum(sum);
    }

    __shared__ float s_val[8];
    __shared__ int32_t s_id[8];
    if (lane == 0) { s_val[wid] = val; s_id[wid] = orig_row; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float best_v = s_val[0];
        int32_t best_id = s_id[0];
        for (int i = 1; i < 8; ++i) {
            if (s_val[i] > best_v) { best_v = s_val[i]; best_id = s_id[i]; }
        }
        blk_max_val[blockIdx.x] = best_v;
        blk_max_id[blockIdx.x]  = best_id;
    }
}

__global__ void argmax_reduce_stage2(const float* __restrict__ vals, const int32_t* __restrict__ ids,
                                     int n, int32_t* __restrict__ out_id) {
    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];
    int tid = threadIdx.x;
    float bv = -1e30f;
    int32_t bi = 0;
    for (int i = tid; i < n; i += 256) {
        if (vals[i] > bv) { bv = vals[i]; bi = ids[i]; }
    }
    s_val[tid] = bv;
    s_id[tid]  = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_val[tid + s] > s_val[tid]) {
            s_val[tid] = s_val[tid + s];
            s_id[tid]  = s_id[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) out_id[0] = s_id[0];
}

// Fast batched GPU argmax over d_logits[B, n_vocab] -> out_ids[B] (replaces 2-3 MB D2H + CPU scan!)
__global__ void argmax_batch_stage1(const float* __restrict__ logits, int n_vocab,
                                    float* __restrict__ blk_val, int32_t* __restrict__ blk_id) {
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int gblk = blockIdx.x;
    int n_blks = gridDim.x;
    const float* row = logits + (size_t)b * n_vocab;

    float bv = -1e30f;
    int32_t bi = 0;
    int stride = n_blks * 256;
    for (int i = gblk * 256 + tid; i < n_vocab; i += stride) {
        float v = row[i];
        if (v > bv) { bv = v; bi = i; }
    }
    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];
    s_val[tid] = bv;
    s_id[tid]  = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_val[tid + s] > s_val[tid]) {
            s_val[tid] = s_val[tid + s];
            s_id[tid]  = s_id[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        blk_val[(size_t)b * n_blks + gblk] = s_val[0];
        blk_id[(size_t)b * n_blks + gblk]  = s_id[0];
    }
}

__global__ void argmax_batch_stage2(const float* __restrict__ blk_val, const int32_t* __restrict__ blk_id,
                                    int n_blks, int32_t* __restrict__ out_ids) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const float*   vv = blk_val + (size_t)b * n_blks;
    const int32_t* vi = blk_id  + (size_t)b * n_blks;
    float bv = -1e30f;
    int32_t bi = 0;
    for (int i = tid; i < n_blks; i += 256) {
        if (vv[i] > bv) { bv = vv[i]; bi = vi[i]; }
    }
    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];
    s_val[tid] = bv;
    s_id[tid]  = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_val[tid + s] > s_val[tid]) {
            s_val[tid] = s_val[tid + s];
            s_id[tid]  = s_id[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) out_ids[b] = s_id[0];
}

// Fast GPU Logit Bitmask for Constrained / JSON Decoding (< 0.01 ms on 248K vocab!)
__global__ void apply_logit_bitmask_kernel(float* __restrict__ logits, const uint32_t* __restrict__ bitmask,
                                           int n_vocab, int B) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (i >= n_vocab || b >= B) return;
    uint32_t word = __ldg(&bitmask[i >> 5]);
    if (((word >> (i & 31)) & 1u) == 0u) {
        logits[(size_t)b * n_vocab + i] = -1e30f;
    }
}

// Fast Rank-R lm_head LoRA Step 1: z[b, r] = dot(A[r, 0..D-1], x[b, 0..D-1])
// Grid: (R, B), Block: 256 (8 warps) -> < 5 us!
__global__ void lm_head_lora_a_kernel(
    const __half* __restrict__ A, // [R, D]
    const float* __restrict__ x,  // [B, D]
    float* __restrict__ z,        // [B, R]
    int R, int D, int B)
{
    int r = blockIdx.x;
    int b = blockIdx.y;
    if (r >= R || b >= B) return;
    int tid = threadIdx.x;
    const __half* a_row = A + (size_t)r * D;
    const float*  x_row = x + (size_t)b * D;
    float sum = 0.0f;
    for (int i = tid; i < D; i += 256) {
        sum += __half2float(__ldg(&a_row[i])) * x_row[i];
    }
    __shared__ float smem[8];
    int lane = tid & 31, wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) z[b * R + r] = v;
    }
}

// Fast Rank-R lm_head LoRA Step 2: logits[b, v] += scale * dot(B_w[v, 0..R-1], z[b, 0..R-1])
// Single pass over B_w across all B <= 8 tokens -> reads 17.5 MB ONCE (~42 us for ALL 8 tokens!)
__global__ void lm_head_lora_b_add_kernel(
    const __half* __restrict__ B_w, // [V, R]
    const float* __restrict__ z,    // [B, R]
    float* __restrict__ logits,     // [B, V]
    float scale, int V, int R, int B)
{
    __shared__ float sz[8][64];
    int tid = threadIdx.x;
    int tot_z = B * R;
    for (int i = tid; i < tot_z; i += 256) {
        sz[i / R][i % R] = z[i] * scale;
    }
    __syncthreads();

    int v = blockIdx.x * 256 + tid;
    if (v >= V) return;
    const __half* b_row = B_w + (size_t)v * R;
    float acc[8];
    #pragma unroll
    for (int b = 0; b < 8; ++b) acc[b] = 0.0f;
    for (int r = 0; r < R; ++r) {
        float bv = __half2float(__ldg(&b_row[r]));
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < B) acc[b] += bv * sz[b][r];
        }
    }
    for (int b = 0; b < B; ++b) {
        logits[(size_t)b * V + v] += acc[b];
    }
}

// Fast batched GPU Top-32 over d_logits[B, n_vocab] -> out_pairs[B, 32] (eliminates 5 MB D2H + 15 ms CPU partial_sort!)
struct TopKPair {
    float val;
    int32_t id;
};
constexpr int TOPK_GRID = 64;
constexpr int TOPK_BLK_K = 16;
constexpr int TOPK_FINAL_K = 32;

__global__ void topk32_batch_stage1(const float* __restrict__ logits, int n_vocab,
                                    TopKPair* __restrict__ blk_out) {
    int b = blockIdx.y;
    int gblk = blockIdx.x;
    int tid = threadIdx.x;
    const float* row = logits + (size_t)b * n_vocab;

    // Each thread scans its strided slice and keeps its top-2 in registers
    float v0 = -1e30f, v1 = -1e30f;
    int32_t i0 = 0, i1 = 0;
    int stride = TOPK_GRID * 256;
    for (int i = gblk * 256 + tid; i < n_vocab; i += stride) {
        float v = row[i];
        if (v > v0) { v1 = v0; i1 = i0; v0 = v; i0 = i; }
        else if (v > v1) { v1 = v; i1 = i; }
    }

    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];
    __shared__ float s_red_v[256];
    __shared__ int32_t s_red_t[256];

    s_val[tid] = v0;
    s_id[tid]  = i0;
    __syncthreads();

    TopKPair* dst = blk_out + ((size_t)b * TOPK_GRID + gblk) * TOPK_BLK_K;
    for (int k = 0; k < TOPK_BLK_K; ++k) {
        s_red_v[tid] = s_val[tid];
        s_red_t[tid] = tid;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && s_red_v[tid + s] > s_red_v[tid]) {
                s_red_v[tid] = s_red_v[tid + s];
                s_red_t[tid] = s_red_t[tid + s];
            }
            __syncthreads();
        }
        int winner_t = s_red_t[0];
        if (tid == winner_t) {
            dst[k] = {s_val[tid], s_id[tid]};
            s_val[tid] = v1;
            s_id[tid]  = i1;
            v1 = -1e30f;
        }
        __syncthreads();
    }
}

__global__ void topk32_batch_stage2(const TopKPair* __restrict__ blk_in, TopKPair* __restrict__ out) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    constexpr int TOTAL = TOPK_GRID * TOPK_BLK_K; // 1024
    const TopKPair* src = blk_in + (size_t)b * TOTAL;

    __shared__ float s_val[TOTAL];
    __shared__ int32_t s_id[TOTAL];
    for (int i = tid; i < TOTAL; i += 256) {
        s_val[i] = src[i].val;
        s_id[i]  = src[i].id;
    }
    __syncthreads();

    __shared__ float s_rv[256];
    __shared__ int32_t s_ri[256];
    TopKPair* dst = out + (size_t)b * TOPK_FINAL_K;
    for (int k = 0; k < TOPK_FINAL_K; ++k) {
        float bv = -1e30f;
        int32_t bi = 0;
        for (int i = tid; i < TOTAL; i += 256) {
            if (s_val[i] > bv) { bv = s_val[i]; bi = i; }
        }
        s_rv[tid] = bv;
        s_ri[tid] = bi;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && s_rv[tid + s] > s_rv[tid]) {
                s_rv[tid] = s_rv[tid + s];
                s_ri[tid] = s_ri[tid + s];
            }
            __syncthreads();
        }
        int wi = s_ri[0];
        if (tid == 0) {
            dst[k] = {s_val[wi], s_id[wi]};
            s_val[wi] = -1e30f;
        }
        __syncthreads();
    }
}

// ============================================================================
// Templated Fused Multi-Token Warp-per-Row GEMV (B = 1..4)
// ============================================================================

template<int B>
__global__ void gemv_f32_multi(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                               int N, int K, float scale, int accum) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    const float* w = W + (size_t)row * K;
    float sum[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) sum[t] = 0.0f;
    for (int i = lane; i < K; i += 32) {
        float wv = w[i];
        #pragma unroll
        for (int t = 0; t < B; ++t) sum[t] += wv * x[(size_t)t * K + i];
    }
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        sum[t] = warp_reduce_sum(sum[t]);
        if (lane == 0) { size_t idx = (size_t)t * N + row; y[idx] = accum ? (y[idx] + sum[t] * scale) : (sum[t] * scale); }
    }
}

template<int B, int WPB = 4>
__global__ void gemv_f16_multi(const uint16_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                               int N, int K, float scale, int accum) {
    int row = blockIdx.x * WPB + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    const __half2* w2 = reinterpret_cast<const __half2*>(W + (size_t)row * K);
    int K2 = K >> 1;
    float sum[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) sum[t] = 0.0f;
    for (int i = lane; i < K2; i += 32) {
        float2 wv = __half22float2(w2[i]);
        int col = i << 1;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float2 xv = *reinterpret_cast<const float2*>(x + (size_t)t * K + col);
            sum[t] += wv.x * xv.x + wv.y * xv.y;
        }
    }
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        sum[t] = warp_reduce_sum(sum[t]);
        if (lane == 0) { size_t idx = (size_t)t * N + row; y[idx] = accum ? (y[idx] + sum[t] * scale) : (sum[t] * scale); }
    }
}

template<int B>
__global__ void gemv_bf16_multi(const uint16_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                int N, int K, float scale, int accum) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    const uint16_t* w = W + (size_t)row * K;
    float sum[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) sum[t] = 0.0f;
    for (int i = lane; i < K; i += 32) {
        float wv = bf16_to_f32(w[i]);
        #pragma unroll
        for (int t = 0; t < B; ++t) sum[t] += wv * x[(size_t)t * K + i];
    }
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        sum[t] = warp_reduce_sum(sum[t]);
        if (lane == 0) { size_t idx = (size_t)t * N + row; y[idx] = accum ? (y[idx] + sum[t] * scale) : (sum[t] * scale); }
    }
}

// SoA Q8_0 128-bit coalesced int4 GEMV (Wq = N*K int8_t contiguous, Ws = N*(K/32) __half right after -> ZERO extra VRAM!)
template<int B, int WPB = 8>
__global__ void gemv_q8_0_soa_int4_multi(const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
                                         const block_q8_1* __restrict__ xq, float* __restrict__ y,
                                         int N, int K, float scale, int accum) {
    int row = blockIdx.x * WPB + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    int nb = K >> 5;
    const int4* w_row = reinterpret_cast<const int4*>(Wq + (size_t)row * K);
    const __half* s_row = Ws + (size_t)row * nb;
    float sum[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) sum[t] = 0.0f;

    int half_idx = lane & 1;
    int n_int4 = K >> 4;
    for (int i4 = lane; i4 < n_int4; i4 += 32) {
        int blk = i4 >> 1;
        int4 wv = w_row[i4];
        float dw = __half2float(s_row[blk]);
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const auto& xb = xq[(size_t)t * nb + blk];
            int4 xv = reinterpret_cast<const int4*>(xb.qs)[half_idx];
            int dp = __dp4a(wv.x, xv.x, 0);
            dp = __dp4a(wv.y, xv.y, dp);
            dp = __dp4a(wv.z, xv.z, dp);
            dp = __dp4a(wv.w, xv.w, dp);
            sum[t] += dw * __half2float(xb.d) * (float)dp;
        }
    }
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        sum[t] = warp_reduce_sum(sum[t]);
        if (lane == 0) { size_t idx = (size_t)t * N + row; y[idx] = accum ? (y[idx] + sum[t] * scale) : (sum[t] * scale); }
    }
}

// Fused Shared Expert Gate + Up + SwiGLU on SoA Q8_0 (128-bit int4 coalesced loads, 2 warps/block -> 256 blocks!)
template<int B>
__global__ void shexp_gu_swiglu_q8_0_soa_multi(const int8_t* __restrict__ Wgq, const __half* __restrict__ Wgs,
                                               const int8_t* __restrict__ Wuq, const __half* __restrict__ Wus,
                                               const block_q8_1* __restrict__ xq, float* __restrict__ act_out,
                                               int F, int K) {
    int row = blockIdx.x * 2 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= F) return;
    int nb = K >> 5;
    const int4* wg_row = reinterpret_cast<const int4*>(Wgq + (size_t)row * K);
    const __half* sg_row = Wgs + (size_t)row * nb;
    const int4* wu_row = reinterpret_cast<const int4*>(Wuq + (size_t)row * K);
    const __half* su_row = Wus + (size_t)row * nb;

    float sg[B], su[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) { sg[t] = 0.0f; su[t] = 0.0f; }

    int half_idx = lane & 1;
    int n_int4 = K >> 4;
    for (int i4 = lane; i4 < n_int4; i4 += 32) {
        int blk = i4 >> 1;
        int4 wgv = wg_row[i4];
        float dg = __half2float(sg_row[blk]);
        int4 wuv = wu_row[i4];
        float du = __half2float(su_row[blk]);
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const auto& xb = xq[(size_t)t * nb + blk];
            float dx = __half2float(xb.d);
            int4 xv = reinterpret_cast<const int4*>(xb.qs)[half_idx];
            int dpg = __dp4a(wgv.x, xv.x, 0); dpg = __dp4a(wgv.y, xv.y, dpg); dpg = __dp4a(wgv.z, xv.z, dpg); dpg = __dp4a(wgv.w, xv.w, dpg);
            int dpu = __dp4a(wuv.x, xv.x, 0); dpu = __dp4a(wuv.y, xv.y, dpu); dpu = __dp4a(wuv.z, xv.z, dpu); dpu = __dp4a(wuv.w, xv.w, dpu);
            sg[t] += dg * dx * (float)dpg;
            su[t] += du * dx * (float)dpu;
        }
    }
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        float gv = warp_reduce_sum(sg[t]);
        float uv = warp_reduce_sum(su[t]);
        if (lane == 0) act_out[(size_t)t * F + row] = (gv / (1.0f + expf(-gv))) * uv;
    }
}

inline void launch_shexp_gu_swiglu_q8_0_soa(const void* d_Wg, const void* d_Wu, const block_q8_1* d_xq,
                                            float* d_act, int B, int F, int K, cudaStream_t stream) {
    const int8_t* Wgq = (const int8_t*)d_Wg;
    const __half* Wgs = (const __half*)(Wgq + (size_t)F * K);
    const int8_t* Wuq = (const int8_t*)d_Wu;
    const __half* Wus = (const __half*)(Wuq + (size_t)F * K);
    int blks = (F + 1) / 2;
    if (B == 1)      shexp_gu_swiglu_q8_0_soa_multi<1><<<blks, 64, 0, stream>>>(Wgq, Wgs, Wuq, Wus, d_xq, d_act, F, K);
    else if (B == 2) shexp_gu_swiglu_q8_0_soa_multi<2><<<blks, 64, 0, stream>>>(Wgq, Wgs, Wuq, Wus, d_xq, d_act, F, K);
    else if (B == 3) shexp_gu_swiglu_q8_0_soa_multi<3><<<blks, 64, 0, stream>>>(Wgq, Wgs, Wuq, Wus, d_xq, d_act, F, K);
    else if (B == 4) shexp_gu_swiglu_q8_0_soa_multi<4><<<blks, 64, 0, stream>>>(Wgq, Wgs, Wuq, Wus, d_xq, d_act, F, K);
    else if (B == 5) shexp_gu_swiglu_q8_0_soa_multi<5><<<blks, 64, 0, stream>>>(Wgq, Wgs, Wuq, Wus, d_xq, d_act, F, K);
    else if (B == 6) shexp_gu_swiglu_q8_0_soa_multi<6><<<blks, 64, 0, stream>>>(Wgq, Wgs, Wuq, Wus, d_xq, d_act, F, K);
    else if (B == 7) shexp_gu_swiglu_q8_0_soa_multi<7><<<blks, 64, 0, stream>>>(Wgq, Wgs, Wuq, Wus, d_xq, d_act, F, K);
    else             shexp_gu_swiglu_q8_0_soa_multi<8><<<blks, 64, 0, stream>>>(Wgq, Wgs, Wuq, Wus, d_xq, d_act, F, K);
}

template<int B, int WPB = 8>
__global__ void gemv_q8_0_dp4a_multi(const uint8_t* __restrict__ W, const block_q8_1* __restrict__ xq,
                                     float* __restrict__ y, int N, int K, float scale, int accum) {
    int row = blockIdx.x * WPB + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    int nb = K >> 5;
    const auto* blocks = reinterpret_cast<const block_q8_0*>(W + (size_t)row * nb * sizeof(block_q8_0));
    float sum[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) sum[t] = 0.0f;

    int sub_blk = lane >> 3;
    int sub_off = (lane & 7) * 4;

    for (int b = sub_blk; b < nb; b += 4) {
        const auto& blk = blocks[b];
        float dw = fp16_to_f32(blk.d);
        int w4 = load_i32_unaligned(blk.qs + sub_off);
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const auto& xb = xq[(size_t)t * nb + b];
            int x4 = *reinterpret_cast<const int*>(xb.qs + sub_off);
            sum[t] += dw * __half2float(xb.d) * (float)__dp4a(w4, x4, 0);
        }
    }
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        sum[t] = warp_reduce_sum(sum[t]);
        if (lane == 0) { size_t idx = (size_t)t * N + row; y[idx] = accum ? (y[idx] + sum[t] * scale) : (sum[t] * scale); }
    }
}

// Fused Shared Expert Gate + Up + SwiGLU Q8_0 dp4a kernel (2 warps/block -> 256 blocks on F=512 -> 100% SM occupancy!)
template<int B>
__global__ void shexp_gu_swiglu_q8_0_multi(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                           const block_q8_1* __restrict__ xq, float* __restrict__ act_out,
                                           int F, int K) {
    int row = blockIdx.x * 2 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= F) return;
    int nb = K >> 5;
    const auto* bg = reinterpret_cast<const block_q8_0*>(Wg + (size_t)row * nb * sizeof(block_q8_0));
    const auto* bu = reinterpret_cast<const block_q8_0*>(Wu + (size_t)row * nb * sizeof(block_q8_0));
    float sg[B], su[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) { sg[t] = 0.0f; su[t] = 0.0f; }

    int sub_blk = lane >> 3;
    int sub_off = (lane & 7) * 4;
    for (int b = sub_blk; b < nb; b += 4) {
        float dg = fp16_to_f32(bg[b].d);
        int wg4 = load_i32_unaligned(bg[b].qs + sub_off);
        float du = fp16_to_f32(bu[b].d);
        int wu4 = load_i32_unaligned(bu[b].qs + sub_off);
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const auto& xb = xq[(size_t)t * nb + b];
            float dx = __half2float(xb.d);
            int x4 = *reinterpret_cast<const int*>(xb.qs + sub_off);
            sg[t] += dg * dx * (float)__dp4a(wg4, x4, 0);
            su[t] += du * dx * (float)__dp4a(wu4, x4, 0);
        }
    }
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        float gv = warp_reduce_sum(sg[t]);
        float uv = warp_reduce_sum(su[t]);
        if (lane == 0) {
            act_out[(size_t)t * F + row] = (gv / (1.0f + expf(-gv))) * uv;
        }
    }
}

inline void launch_shexp_gu_swiglu_q8_0(const void* d_Wg, const void* d_Wu, const block_q8_1* d_xq,
                                        float* d_act, int B, int F, int K, cudaStream_t stream) {
    int blks = (F + 1) / 2;
    if (B == 1)      shexp_gu_swiglu_q8_0_multi<1><<<blks, 64, 0, stream>>>((const uint8_t*)d_Wg, (const uint8_t*)d_Wu, d_xq, d_act, F, K);
    else if (B == 2) shexp_gu_swiglu_q8_0_multi<2><<<blks, 64, 0, stream>>>((const uint8_t*)d_Wg, (const uint8_t*)d_Wu, d_xq, d_act, F, K);
    else if (B == 3) shexp_gu_swiglu_q8_0_multi<3><<<blks, 64, 0, stream>>>((const uint8_t*)d_Wg, (const uint8_t*)d_Wu, d_xq, d_act, F, K);
    else             shexp_gu_swiglu_q8_0_multi<4><<<blks, 64, 0, stream>>>((const uint8_t*)d_Wg, (const uint8_t*)d_Wu, d_xq, d_act, F, K);
}

template<int B>
__global__ void gemv_q8_0_multi(const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                int N, int K, float scale, int accum) {
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    int nb = K >> 5;
    const auto* blocks = reinterpret_cast<const block_q8_0*>(W + (size_t)row * nb * sizeof(block_q8_0));
    float sum[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) sum[t] = 0.0f;
    int sub_blk = lane >> 3;
    int sub_off = (lane & 7) * 4;
    for (int b = sub_blk; b < nb; b += 4) {
        const auto& blk = blocks[b];
        float d = fp16_to_f32(blk.d);
        int w4 = load_i32_unaligned(blk.qs + sub_off);
        float w0 = (float)(int8_t)(w4 & 0xFF);
        float w1 = (float)(int8_t)((w4 >> 8) & 0xFF);
        float w2 = (float)(int8_t)((w4 >> 16) & 0xFF);
        float w3 = (float)(int8_t)((w4 >> 24) & 0xFF);
        int col = (b << 5) + sub_off;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float4 xv = *reinterpret_cast<const float4*>(x + (size_t)t * K + col);
            sum[t] += d * (w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w);
        }
    }
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        sum[t] = warp_reduce_sum(sum[t]);
        if (lane == 0) { size_t idx = (size_t)t * N + row; y[idx] = accum ? (y[idx] + sum[t] * scale) : (sum[t] * scale); }
    }
}

template<int B>
__global__ void gemv_iq4_nl_multi(const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                  int N, int K, float scale, int accum) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    int nb = K >> 5;
    const auto* blocks = reinterpret_cast<const block_iq4_nl*>(W + (size_t)row * nb * sizeof(block_iq4_nl));
    float sum[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) sum[t] = 0.0f;
    int j = lane & 15, hi = lane >> 4;
    for (int b = 0; b < nb; ++b) {
        float d = fp16_to_f32(blocks[b].d);
        uint8_t byte = blocks[b].qs[j];
        float wv = d * (float)d_kvalues_iq4nl[hi ? (byte >> 4) : (byte & 0x0F)];
        int col = (b << 5) + lane;
        #pragma unroll
        for (int t = 0; t < B; ++t) sum[t] += wv * x[(size_t)t * K + col];
    }
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        sum[t] = warp_reduce_sum(sum[t]);
        if (lane == 0) { size_t idx = (size_t)t * N + row; y[idx] = accum ? (y[idx] + sum[t] * scale) : (sum[t] * scale); }
    }
}

template<int B>
__global__ void gemv_q4_k_multi(const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                int N, int K, float scale, int accum) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    int nb = K >> 8;
    const auto* blocks = reinterpret_cast<const block_q4_K*>(W + (size_t)row * nb * sizeof(block_q4_K));
    float sum[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) sum[t] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const auto& blk = blocks[b];
        float d = fp16_to_f32(blk.d), dmin = fp16_to_f32(blk.dmin);
        int base = b << 8;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(2 * g,     blk.scales, sc1, m1);
            get_scale_min_k4(2 * g + 1, blk.scales, sc2, m2);
            uint8_t q = blk.qs[g * 32 + lane];
            float v1 = d * sc1 * (float)(q & 0x0F) - dmin * m1;
            float v2 = d * sc2 * (float)(q >> 4)   - dmin * m2;
            int c1 = base + g * 64 + lane, c2 = c1 + 32;
            #pragma unroll
            for (int t = 0; t < B; ++t) sum[t] += v1 * x[(size_t)t * K + c1] + v2 * x[(size_t)t * K + c2];
        }
    }
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        sum[t] = warp_reduce_sum(sum[t]);
        if (lane == 0) { size_t idx = (size_t)t * N + row; y[idx] = accum ? (y[idx] + sum[t] * scale) : (sum[t] * scale); }
    }
}

template<int B>
__global__ void gemv_q5_k_multi(const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                int N, int K, float scale, int accum) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    int nb = K >> 8;
    const auto* blocks = reinterpret_cast<const block_q5_K*>(W + (size_t)row * nb * sizeof(block_q5_K));
    float sum[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) sum[t] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const auto& blk = blocks[b];
        float d = fp16_to_f32(blk.d), dmin = fp16_to_f32(blk.dmin);
        uint8_t qh_byte = blk.qh[lane];
        int base = b << 8;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(2 * g,     blk.scales, sc1, m1);
            get_scale_min_k4(2 * g + 1, blk.scales, sc2, m2);
            uint8_t q = blk.qs[g * 32 + lane];
            int h1 = (qh_byte & (1 << (2 * g)))     ? 16 : 0;
            int h2 = (qh_byte & (1 << (2 * g + 1))) ? 16 : 0;
            float v1 = d * sc1 * (float)((q & 0x0F) + h1) - dmin * m1;
            float v2 = d * sc2 * (float)((q >> 4)   + h2) - dmin * m2;
            int c1 = base + g * 64 + lane, c2 = c1 + 32;
            #pragma unroll
            for (int t = 0; t < B; ++t) sum[t] += v1 * x[(size_t)t * K + c1] + v2 * x[(size_t)t * K + c2];
        }
    }
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        sum[t] = warp_reduce_sum(sum[t]);
        if (lane == 0) { size_t idx = (size_t)t * N + row; y[idx] = accum ? (y[idx] + sum[t] * scale) : (sum[t] * scale); }
    }
}

template<int B>
__global__ void gemv_q6_k_multi(const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                int N, int K, float scale, int accum) {
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    int nb = K >> 8;
    const auto* blocks = reinterpret_cast<const block_q6_K*>(W + (size_t)row * nb * sizeof(block_q6_K));
    float sum[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) sum[t] = 0.0f;
    int is = lane >> 4;
    for (int b = 0; b < nb; ++b) {
        const auto& blk = blocks[b];
        float d = fp16_to_f32(blk.d);
        int base = b << 8;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql = blk.ql + half * 64;
            const uint8_t* qh = blk.qh + half * 32;
            const int8_t*  sc = blk.scales + half * 8;
            uint8_t qhv = qh[lane];
            float w1 = d * (float)(sc[is + 0] * ((int)((ql[lane]      & 0x0F) | (((qhv >> 0) & 3) << 4)) - 32));
            float w2 = d * (float)(sc[is + 2] * ((int)((ql[lane + 32] & 0x0F) | (((qhv >> 2) & 3) << 4)) - 32));
            float w3 = d * (float)(sc[is + 4] * ((int)((ql[lane]      >> 4)   | (((qhv >> 4) & 3) << 4)) - 32));
            float w4 = d * (float)(sc[is + 6] * ((int)((ql[lane + 32] >> 4)   | (((qhv >> 6) & 3) << 4)) - 32));
            int c0 = base + half * 128 + lane;
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const float* xt = x + (size_t)t * K + c0;
                sum[t] += w1 * xt[0] + w2 * xt[32] + w3 * xt[64] + w4 * xt[96];
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        sum[t] = warp_reduce_sum(sum[t]);
        if (lane == 0) { size_t idx = (size_t)t * N + row; y[idx] = accum ? (y[idx] + sum[t] * scale) : (sum[t] * scale); }
    }
}

template<int B>
__global__ void gemv_iq4_xs_multi(const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                  int N, int K, float scale, int accum) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    int nb = K >> 8;
    const auto* blocks = reinterpret_cast<const block_iq4_xs*>(W + (size_t)row * nb * sizeof(block_iq4_xs));
    float sum[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) sum[t] = 0.0f;
    int j = lane & 15, hi = lane >> 4;
    for (int b = 0; b < nb; ++b) {
        const auto& blk = blocks[b];
        float d = fp16_to_f32(blk.d);
        int base = b << 8;
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            int ls = ((blk.scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F) | (((blk.scales_h >> (2 * ib)) & 3) << 4);
            float dl = d * (float)(ls - 32);
            uint8_t byte = blk.qs[ib * 16 + j];
            float wv = dl * (float)d_kvalues_iq4nl[hi ? (byte >> 4) : (byte & 0x0F)];
            int col = base + ib * 32 + lane;
            #pragma unroll
            for (int t = 0; t < B; ++t) sum[t] += wv * x[(size_t)t * K + col];
        }
    }
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        sum[t] = warp_reduce_sum(sum[t]);
        if (lane == 0) { size_t idx = (size_t)t * N + row; y[idx] = accum ? (y[idx] + sum[t] * scale) : (sum[t] * scale); }
    }
}

template<int B>
inline void launch_gemv_b(const void* d_W, GGMLType type, const float* d_x, float* d_y,
                          int N, int K, float scale, bool accum, cudaStream_t stream,
                          block_q8_1* d_xq_scratch = nullptr, bool xq_already_ready = false, bool is_soa = false) {
    int blocks4 = (N + 3) / 4;
    int blocks8 = (N + 7) / 8;
    int acc = accum ? 1 : 0;
    switch (type) {
        case GGMLType::F32:    gemv_f32_multi<B><<<blocks4, 128, 0, stream>>>((const float*)d_W, d_x, d_y, N, K, scale, acc); break;
        case GGMLType::F16:
            if (N <= 512) gemv_f16_multi<B, 2><<<(N + 1) / 2, 64, 0, stream>>>((const uint16_t*)d_W, d_x, d_y, N, K, scale, acc);
            else          gemv_f16_multi<B, 4><<<blocks4, 128, 0, stream>>>((const uint16_t*)d_W, d_x, d_y, N, K, scale, acc);
            break;
        case GGMLType::BF16:   gemv_bf16_multi<B><<<blocks4, 128, 0, stream>>>((const uint16_t*)d_W, d_x, d_y, N, K, scale, acc); break;
        case GGMLType::Q8_0:
            if (d_xq_scratch && (K & 31) == 0) {
                if (!xq_already_ready) launch_quantize_q8_1(d_x, d_xq_scratch, B * K, stream);
                if (is_soa) {
                    const int8_t* Wq = (const int8_t*)d_W;
                    const __half* Ws = (const __half*)(Wq + (size_t)N * K);
                    if (N <= 512) gemv_q8_0_soa_int4_multi<B, 2><<<(N + 1) / 2, 64, 0, stream>>>(Wq, Ws, d_xq_scratch, d_y, N, K, scale, acc);
                    else          gemv_q8_0_soa_int4_multi<B, 8><<<blocks8, 256, 0, stream>>>(Wq, Ws, d_xq_scratch, d_y, N, K, scale, acc);
                } else {
                    if (N <= 512) gemv_q8_0_dp4a_multi<B, 2><<<(N + 1) / 2, 64, 0, stream>>>((const uint8_t*)d_W, d_xq_scratch, d_y, N, K, scale, acc);
                    else          gemv_q8_0_dp4a_multi<B, 8><<<blocks8, 256, 0, stream>>>((const uint8_t*)d_W, d_xq_scratch, d_y, N, K, scale, acc);
                }
            } else {
                gemv_q8_0_multi<B><<<blocks8, 256, 0, stream>>>((const uint8_t*)d_W, d_x, d_y, N, K, scale, acc);
            }
            break;
        case GGMLType::IQ4_NL: gemv_iq4_nl_multi<B><<<blocks4, 128, 0, stream>>>((const uint8_t*)d_W, d_x, d_y, N, K, scale, acc); break;
        case GGMLType::Q4_K:   gemv_q4_k_multi<B><<<blocks4, 128, 0, stream>>>((const uint8_t*)d_W, d_x, d_y, N, K, scale, acc); break;
        case GGMLType::Q5_K:   gemv_q5_k_multi<B><<<blocks4, 128, 0, stream>>>((const uint8_t*)d_W, d_x, d_y, N, K, scale, acc); break;
        case GGMLType::Q6_K:   gemv_q6_k_multi<B><<<blocks8, 256, 0, stream>>>((const uint8_t*)d_W, d_x, d_y, N, K, scale, acc); break;
        case GGMLType::IQ4_XS: gemv_iq4_xs_multi<B><<<blocks4, 128, 0, stream>>>((const uint8_t*)d_W, d_x, d_y, N, K, scale, acc); break;
        default: throw std::runtime_error("Unsupported quant type in launch_gemv_b");
    }
}

inline void launch_gemv(const void* d_W, GGMLType type, const float* d_x, float* d_y,
                        int N, int K, float scale = 1.0f, bool accum = false, cudaStream_t stream = 0,
                        block_q8_1* d_xq_scratch = nullptr, bool xq_ready = false, bool is_soa = false) {
    launch_gemv_b<1>(d_W, type, d_x, d_y, N, K, scale, accum, stream, d_xq_scratch, xq_ready, is_soa);
}

// ============================================================================
// Fast Dequantize-to-FP16 Kernels for Batched Prefill cuBLAS Tensor Core GEMM
// ============================================================================

__global__ void f32_to_fp16_kernel(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}
__global__ void bf16_to_fp16_kernel(const uint16_t* __restrict__ src, __half* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(bf16_to_f32(src[i]));
}
__global__ void dequant_q8_0_fp16_kernel(const block_q8_0* __restrict__ blocks, __half* __restrict__ dst, size_t n_blocks) {
    size_t b = (size_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    float d = fp16_to_f32(blocks[b].d);
    dst[b * 32 + lane] = __float2half(d * (float)blocks[b].qs[lane]);
}
__global__ void dequant_q8_0_soa_fp16_kernel(const int8_t* __restrict__ Wq, const __half* __restrict__ Ws, __half* __restrict__ dst, size_t n_blocks) {
    // Vectorized 128-bit int4 load + 8x __half2 store: 2 threads per 32-elem block (16 int8s/thread -> 4x faster!)
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t b = tid >> 1;
    if (b >= n_blocks) return;
    int half_i = tid & 1;
    float d = __half2float(__ldg(&Ws[b]));
    int4 wv = __ldg(reinterpret_cast<const int4*>(Wq + (b << 5) + (half_i << 4)));
    __half2* out2 = reinterpret_cast<__half2*>(dst + (b << 5) + (half_i << 4));
    auto pack4 = [&](int word, int idx) {
        float f0 = d * (float)(int8_t)(word & 0xFF);
        float f1 = d * (float)(int8_t)((word >> 8) & 0xFF);
        float f2 = d * (float)(int8_t)((word >> 16) & 0xFF);
        float f3 = d * (float)(int8_t)((word >> 24) & 0xFF);
        out2[idx]     = __floats2half2_rn(f0, f1);
        out2[idx + 1] = __floats2half2_rn(f2, f3);
    };
    pack4(wv.x, 0);
    pack4(wv.y, 2);
    pack4(wv.z, 4);
    pack4(wv.w, 6);
}
__global__ void dequant_iq4_nl_fp16_kernel(const block_iq4_nl* __restrict__ blocks, __half* __restrict__ dst, size_t n_blocks) {
    size_t b = (size_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    float d = fp16_to_f32(blocks[b].d);
    int j = lane & 15, hi = lane >> 4;
    uint8_t byte = blocks[b].qs[j];
    dst[b * 32 + lane] = __float2half(d * (float)d_kvalues_iq4nl[hi ? (byte >> 4) : (byte & 0x0F)]);
}
__global__ void dequant_q4_k_fp16_kernel(const block_q4_K* __restrict__ blocks, __half* __restrict__ dst, size_t n_blocks) {
    size_t b = (size_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const auto& blk = blocks[b];
    float d = fp16_to_f32(blk.d), dmin = fp16_to_f32(blk.dmin);
    __half* y = dst + b * 256;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(2 * g,     blk.scales, sc1, m1);
        get_scale_min_k4(2 * g + 1, blk.scales, sc2, m2);
        uint8_t q = blk.qs[g * 32 + lane];
        y[g * 64 + lane]      = __float2half(d * sc1 * (float)(q & 0x0F) - dmin * m1);
        y[g * 64 + 32 + lane] = __float2half(d * sc2 * (float)(q >> 4)   - dmin * m2);
    }
}
__global__ void dequant_q5_k_fp16_kernel(const block_q5_K* __restrict__ blocks, __half* __restrict__ dst, size_t n_blocks) {
    size_t b = (size_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const auto& blk = blocks[b];
    float d = fp16_to_f32(blk.d), dmin = fp16_to_f32(blk.dmin);
    uint8_t qh_byte = blk.qh[lane];
    __half* y = dst + b * 256;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(2 * g,     blk.scales, sc1, m1);
        get_scale_min_k4(2 * g + 1, blk.scales, sc2, m2);
        uint8_t q = blk.qs[g * 32 + lane];
        int h1 = (qh_byte & (1 << (2 * g)))     ? 16 : 0;
        int h2 = (qh_byte & (1 << (2 * g + 1))) ? 16 : 0;
        y[g * 64 + lane]      = __float2half(d * sc1 * (float)((q & 0x0F) + h1) - dmin * m1);
        y[g * 64 + 32 + lane] = __float2half(d * sc2 * (float)((q >> 4)   + h2) - dmin * m2);
    }
}
__global__ void dequant_q6_k_fp16_kernel(const block_q6_K* __restrict__ blocks, __half* __restrict__ dst, size_t n_blocks) {
    size_t b = (size_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const auto& blk = blocks[b];
    float d = fp16_to_f32(blk.d);
    int is = lane >> 4;
    __half* y = dst + b * 256;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint8_t* ql = blk.ql + half * 64;
        const uint8_t* qh = blk.qh + half * 32;
        const int8_t*  sc = blk.scales + half * 8;
        __half* yh = y + half * 128;
        uint8_t qhv = qh[lane];
        int q1 = (int)((ql[lane]      & 0x0F) | (((qhv >> 0) & 3) << 4)) - 32;
        int q2 = (int)((ql[lane + 32] & 0x0F) | (((qhv >> 2) & 3) << 4)) - 32;
        int q3 = (int)((ql[lane]      >> 4)   | (((qhv >> 4) & 3) << 4)) - 32;
        int q4 = (int)((ql[lane + 32] >> 4)   | (((qhv >> 6) & 3) << 4)) - 32;
        yh[lane]      = __float2half(d * (float)(sc[is + 0] * q1));
        yh[lane + 32] = __float2half(d * (float)(sc[is + 2] * q2));
        yh[lane + 64] = __float2half(d * (float)(sc[is + 4] * q3));
        yh[lane + 96] = __float2half(d * (float)(sc[is + 6] * q4));
    }
}
__global__ void dequant_iq4_xs_fp16_kernel(const block_iq4_xs* __restrict__ blocks, __half* __restrict__ dst, size_t n_blocks) {
    size_t b = (size_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    int lut_reg = init_iq4nl_warp_lut(lane);
    const auto& blk = blocks[b];
    float d = fp16_to_f32(__ldg(&blk.d));
    uint16_t sh = __ldg(&blk.scales_h);
    uint32_t sl = __ldg(reinterpret_cast<const uint32_t*>(blk.scales_l));
    int j = lane & 15, hi = lane >> 4;
    __half* y = dst + b * 256;
    #pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        int ls = ((sl >> (4 * ib)) & 0x0F) | (((sh >> (2 * ib)) & 3) << 4);
        float dl = d * (float)(ls - 32);
        uint8_t byte = __ldg(&blk.qs[ib * 16 + j]);
        int nib = hi ? (byte >> 4) : (byte & 0x0F);
        int qval = (int)(int8_t)__shfl_sync(0xffffffff, lut_reg, nib);
        y[ib * 32 + lane] = __float2half(dl * (float)qval);
    }
}

__global__ void gather_rows_f16_kernel(const float* __restrict__ src_all, const int* __restrict__ tok_idx,
                                       __half* __restrict__ dst_f16, int m, int D) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int t   = blockIdx.y;
    if (col >= D || t >= m) return;
    int src_row = tok_idx[t];
    dst_f16[(size_t)t * D + col] = __float2half(src_all[(size_t)src_row * D + col]);
}

// Fused SwiGLU on interleaved [m, 2*F] (row = [gate(0..F-1), up(F..2F-1)]) -> FP16 [m, F]
__global__ void swiglu_split_to_fp16_kernel(const float* __restrict__ gu, __half* __restrict__ out_f16, int m, int F) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int t   = blockIdx.y;
    if (col >= F || t >= m) return;
    const float* row = gu + (size_t)t * (2 * F);
    float g = row[col];
    float u = row[F + col];
    out_f16[(size_t)t * F + col] = __float2half((g / (1.0f + expf(-g))) * u);
}

// FP16-input Fused SwiGLU for Ada 2x-rate CUBLAS_COMPUTE_16F Tensor Cores!
__global__ void swiglu_split_f16_to_f16_kernel(const __half* __restrict__ gu, __half* __restrict__ out_f16, int m, int F) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int t   = blockIdx.y;
    if (col >= F || t >= m) return;
    const __half* row = gu + (size_t)t * (2 * F);
    float g = __half2float(row[col]);
    float u = __half2float(row[F + col]);
    out_f16[(size_t)t * F + col] = __float2half((g / (1.0f + expf(-g))) * u);
}

inline void launch_gemm(cublasHandle_t cublas, const void* d_W, GGMLType type,
                        const float* d_X, float* d_Y, __half* d_W_fp16, __half* d_X_fp16,
                        int B, int N, int K, float scale = 1.0f, bool accum = false, cudaStream_t stream = 0,
                        block_q8_1* d_xq_scratch = nullptr, bool xq_ready = false, bool is_soa = false) {
    if (B == 1) { launch_gemv_b<1>(d_W, type, d_X, d_Y, N, K, scale, accum, stream, d_xq_scratch, xq_ready, is_soa); return; }
    if (B == 2) { launch_gemv_b<2>(d_W, type, d_X, d_Y, N, K, scale, accum, stream, d_xq_scratch, xq_ready, is_soa); return; }
    if (B == 3) { launch_gemv_b<3>(d_W, type, d_X, d_Y, N, K, scale, accum, stream, d_xq_scratch, xq_ready, is_soa); return; }
    if (B == 4) { launch_gemv_b<4>(d_W, type, d_X, d_Y, N, K, scale, accum, stream, d_xq_scratch, xq_ready, is_soa); return; }
    if (B == 5) { launch_gemv_b<5>(d_W, type, d_X, d_Y, N, K, scale, accum, stream, d_xq_scratch, xq_ready, is_soa); return; }
    if (B == 6) { launch_gemv_b<6>(d_W, type, d_X, d_Y, N, K, scale, accum, stream, d_xq_scratch, xq_ready, is_soa); return; }
    if (B == 7) { launch_gemv_b<7>(d_W, type, d_X, d_Y, N, K, scale, accum, stream, d_xq_scratch, xq_ready, is_soa); return; }
    if (B == 8) { launch_gemv_b<8>(d_W, type, d_X, d_Y, N, K, scale, accum, stream, d_xq_scratch, xq_ready, is_soa); return; }

    size_t total_W = (size_t)N * (size_t)K;
    const __half* W_ptr = d_W_fp16;
    switch (type) {
        case GGMLType::F16:    W_ptr = (const __half*)d_W; break;
        case GGMLType::F32:    f32_to_fp16_kernel<<<(total_W + 255) / 256, 256, 0, stream>>>((const float*)d_W, d_W_fp16, total_W); break;
        case GGMLType::BF16:   bf16_to_fp16_kernel<<<(total_W + 255) / 256, 256, 0, stream>>>((const uint16_t*)d_W, d_W_fp16, total_W); break;
        case GGMLType::Q8_0:
            if (is_soa) {
                const int8_t* Wq = (const int8_t*)d_W;
                const __half* Ws = (const __half*)(Wq + total_W);
                size_t n_th = (total_W >> 4); // 2 threads per 32-elem block
                dequant_q8_0_soa_fp16_kernel<<<(n_th + 255) / 256, 256, 0, stream>>>(Wq, Ws, d_W_fp16, total_W >> 5);
            } else {
                dequant_q8_0_fp16_kernel<<<((total_W >> 5) + 3) / 4, 128, 0, stream>>>((const block_q8_0*)d_W, d_W_fp16, total_W >> 5);
            }
            break;
        case GGMLType::IQ4_NL: dequant_iq4_nl_fp16_kernel<<<((total_W >> 5) + 3) / 4, 128, 0, stream>>>((const block_iq4_nl*)d_W, d_W_fp16, total_W >> 5); break;
        case GGMLType::Q4_K:   dequant_q4_k_fp16_kernel<<<((total_W >> 8) + 3) / 4, 128, 0, stream>>>((const block_q4_K*)d_W, d_W_fp16, total_W >> 8); break;
        case GGMLType::Q5_K:   dequant_q5_k_fp16_kernel<<<((total_W >> 8) + 3) / 4, 128, 0, stream>>>((const block_q5_K*)d_W, d_W_fp16, total_W >> 8); break;
        case GGMLType::Q6_K:   dequant_q6_k_fp16_kernel<<<((total_W >> 8) + 3) / 4, 128, 0, stream>>>((const block_q6_K*)d_W, d_W_fp16, total_W >> 8); break;
        case GGMLType::IQ4_XS: dequant_iq4_xs_fp16_kernel<<<((total_W >> 8) + 3) / 4, 128, 0, stream>>>((const block_iq4_xs*)d_W, d_W_fp16, total_W >> 8); break;
        default: throw std::runtime_error("Unsupported quant type in launch_gemm");
    }

    size_t total_X = (size_t)B * (size_t)K;
    f32_to_fp16_kernel<<<(total_X + 255) / 256, 256, 0, stream>>>(d_X, d_X_fp16, total_X);

    float alpha = scale, beta = accum ? 1.0f : 0.0f;
    CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, B, K,
        &alpha, W_ptr, CUDA_R_16F, K, d_X_fp16, CUDA_R_16F, K,
        &beta, d_Y, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
