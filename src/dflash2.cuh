#pragma once
// dflash2.cuh — Native C++20 / CUDA (sm_89) DFlash2 Block-Diffusion Speculative Drafter
// Supports RadixArk/Qwen4-35B-A3B-Dflash2 (5-layer causal GQA, 2048 sliding window,
// 2-tap grouped dynamic conv, rank-256 top-16 pairwise candidate selector).

#include "kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace dflash2 {

constexpr int DF_NUM_LAYERS      = 5;
constexpr int DF_HIDDEN          = 2048;
constexpr int DF_INTER           = 6144;
constexpr int DF_N_HEAD          = 16;
constexpr int DF_N_KV_HEAD       = 2;
constexpr int DF_HEAD_DIM        = 128;
constexpr int DF_KV_DIM          = DF_N_KV_HEAD * DF_HEAD_DIM; // 256
constexpr int DF_WINDOW          = 2048;
constexpr int DF_MAX_BLOCK       = 8;
constexpr int DF_CONV_TAPS       = 2;
constexpr int DF_CONV_GROUP_SIZE = 16;
constexpr int DF_CONV_GROUPS     = DF_HIDDEN / DF_CONV_GROUP_SIZE; // 128
constexpr int DF_CONV_PROJ_DIM   = 2 * DF_CONV_TAPS * DF_CONV_GROUPS; // 512
constexpr int DF_SEL_RANK        = 256;
constexpr int DF_SEL_TOPK        = 16;
constexpr int DF_MASK_TOKEN_ID   = 248077;
constexpr int DF_VOCAB_SIZE      = 248320;
constexpr float DF_RMS_EPS       = 1e-6f;
constexpr float DF_ROPE_THETA    = 10000000.0f;

// Target layer indices (0-based in Qwen4's 40 layers) whose hidden states feed DFlash2.
// HF/config target_layer_ids = [19, 23, 27, 31, 35].
// SGLang PR #55681 captures post-hc_attn_mix ("before layer i") at target_layer_ids + 1 = [20, 24, 28, 32, 36].
static constexpr int DF_TARGET_LAYERS_BASE[DF_NUM_LAYERS] = {19, 23, 27, 31, 35};

// ============================================================================
// Minimal zero-dependency Safetensors mmap reader
// ============================================================================
struct STTensorInfo {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t offset_begin = 0;
    uint64_t offset_end   = 0;
};

struct SafetensorsFile {
    int fd = -1;
    size_t file_size = 0;
    const uint8_t* base = nullptr;
    const uint8_t* data_base = nullptr;
    std::unordered_map<std::string, STTensorInfo> tensors;

    bool open(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            std::fprintf(stderr, "[dflash2] Failed to open %s\n", path.c_str());
            return false;
        }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 16) {
            ::close(fd); fd = -1;
            return false;
        }
        file_size = (size_t)st.st_size;
        void* p = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            ::close(fd); fd = -1;
            return false;
        }
        base = static_cast<const uint8_t*>(p);
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, base, 8);
        if (8 + hdr_len > file_size) {
            close();
            return false;
        }
        data_base = base + 8 + hdr_len;
        std::string hdr(reinterpret_cast<const char*>(base + 8), (size_t)hdr_len);
        return parse_header(hdr);
    }

    void close() {
        if (base && file_size) munmap(const_cast<uint8_t*>(base), file_size);
        if (fd >= 0) ::close(fd);
        base = nullptr; data_base = nullptr; fd = -1; file_size = 0;
    }

    ~SafetensorsFile() { close(); }

    const uint8_t* ptr(const std::string& name, size_t* nbytes = nullptr) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            std::fprintf(stderr, "[dflash2] Missing tensor: %s\n", name.c_str());
            return nullptr;
        }
        if (nbytes) *nbytes = (size_t)(it->second.offset_end - it->second.offset_begin);
        return data_base + it->second.offset_begin;
    }

private:
    static void skip_ws(const std::string& s, size_t& i) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    }
    static bool parse_str(const std::string& s, size_t& i, std::string& out) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '"') return false;
        ++i; out.clear();
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) { ++i; out.push_back(s[i++]); }
            else out.push_back(s[i++]);
        }
        if (i >= s.size()) return false;
        ++i;
        return true;
    }
    static bool parse_u64(const std::string& s, size_t& i, uint64_t& out) {
        skip_ws(s, i);
        if (i >= s.size() || (s[i] < '0' || s[i] > '9')) return false;
        out = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            out = out * 10 + (uint64_t)(s[i++] - '0');
        }
        return true;
    }
    static void skip_value(const std::string& s, size_t& i) {
        skip_ws(s, i);
        if (i >= s.size()) return;
        if (s[i] == '"') { std::string tmp; parse_str(s, i, tmp); return; }
        if (s[i] == '{') {
            int depth = 1; ++i;
            while (i < s.size() && depth > 0) {
                if (s[i] == '"') { std::string tmp; parse_str(s, i, tmp); continue; }
                if (s[i] == '{') ++depth;
                else if (s[i] == '}') --depth;
                ++i;
            }
            return;
        }
        if (s[i] == '[') {
            int depth = 1; ++i;
            while (i < s.size() && depth > 0) {
                if (s[i] == '"') { std::string tmp; parse_str(s, i, tmp); continue; }
                if (s[i] == '[') ++depth;
                else if (s[i] == ']') --depth;
                ++i;
            }
            return;
        }
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
    }
    bool parse_header(const std::string& s) {
        size_t i = 0;
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '{') return false;
        ++i;
        while (i < s.size()) {
            skip_ws(s, i);
            if (i < s.size() && s[i] == '}') break;
            std::string key;
            if (!parse_str(s, i, key)) return false;
            skip_ws(s, i);
            if (i >= s.size() || s[i] != ':') return false;
            ++i;
            if (key == "__metadata__") {
                skip_value(s, i);
            } else {
                skip_ws(s, i);
                if (i >= s.size() || s[i] != '{') return false;
                ++i;
                STTensorInfo info;
                while (i < s.size()) {
                    skip_ws(s, i);
                    if (s[i] == '}') { ++i; break; }
                    std::string fkey;
                    if (!parse_str(s, i, fkey)) return false;
                    skip_ws(s, i);
                    if (i >= s.size() || s[i] != ':') return false;
                    ++i;
                    if (fkey == "dtype") {
                        parse_str(s, i, info.dtype);
                    } else if (fkey == "shape") {
                        skip_ws(s, i);
                        if (s[i] == '[') {
                            ++i;
                            while (i < s.size()) {
                                skip_ws(s, i);
                                if (s[i] == ']') { ++i; break; }
                                uint64_t v = 0; parse_u64(s, i, v);
                                info.shape.push_back((int64_t)v);
                                skip_ws(s, i);
                                if (i < s.size() && s[i] == ',') ++i;
                            }
                        }
                    } else if (fkey == "data_offsets") {
                        skip_ws(s, i);
                        if (s[i] == '[') {
                            ++i;
                            parse_u64(s, i, info.offset_begin);
                            skip_ws(s, i); if (s[i] == ',') ++i;
                            parse_u64(s, i, info.offset_end);
                            skip_ws(s, i); if (s[i] == ']') ++i;
                        }
                    } else {
                        skip_value(s, i);
                    }
                    skip_ws(s, i);
                    if (i < s.size() && s[i] == ',') ++i;
                }
                tensors[key] = std::move(info);
            }
            skip_ws(s, i);
            if (i < s.size() && s[i] == ',') ++i;
        }
        return !tensors.empty();
    }
};

// ============================================================================
// CUDA Kernels for DFlash2
// ============================================================================

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

__global__ void dflash_fill_mask_rows_kernel(
    float* __restrict__ d_x,           // [B, DF_HIDDEN] (row 0 = anchor, rows 1..B-1 filled with mask)
    const float* __restrict__ d_mask,  // [DF_HIDDEN]
    int B
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y + 1; // 1..B-1
    if (b < B && c < DF_HIDDEN) {
        d_x[(size_t)b * DF_HIDDEN + c] = d_mask[c];
    }
}

__global__ void dflash_pack_aux_kernel(
    const float* __restrict__ src, // [B, DF_HIDDEN]
    float* __restrict__ dst,       // [B, DF_NUM_LAYERS * DF_HIDDEN]
    int B, int cap_idx
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (b >= B || c >= DF_HIDDEN) return;
    dst[(size_t)b * (DF_NUM_LAYERS * DF_HIDDEN) + (size_t)cap_idx * DF_HIDDEN + c] = src[(size_t)b * DF_HIDDEN + c];
}

__global__ void dflash_grouped_conv_kernel(
    const float* __restrict__ x,          // [B, D]
    const float* __restrict__ delta_raw,  // [B, 512] = [B, side=2, tap=2, group=128]
    const float* __restrict__ base_side,  // [2, D] = base_kernel[side]
    float* __restrict__ out,              // [B, D]
    int B, int side
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (b >= B || c >= DF_HIDDEN) return;
    int g = c / DF_CONV_GROUP_SIZE;
    int delta_base = b * DF_CONV_PROJ_DIM + side * (DF_CONV_TAPS * DF_CONV_GROUPS);
    float c0 = base_side[c] + delta_raw[delta_base + g];
    float v = c0 * x[b * DF_HIDDEN + c];
    if (b >= 1) {
        float c1 = base_side[DF_HIDDEN + c] + delta_raw[delta_base + DF_CONV_GROUPS + g];
        v += c1 * x[(b - 1) * DF_HIDDEN + c];
    }
    out[b * DF_HIDDEN + c] = v;
}

__global__ void dflash_add_rms_norm_kernel(
    float* __restrict__ res,          // [B, D] in/out: res += x
    const float* __restrict__ x,      // [B, D]
    const float* __restrict__ weight, // [D]
    float* __restrict__ out,          // [B, D]
    int D, float eps
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    float* r_row = res + b * D;
    const float* x_row = x + b * D;
    float* o_row = out + b * D;

    float sum_sq = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = r_row[i] + x_row[i];
        r_row[i] = v;
        sum_sq += v * v;
    }
    __shared__ float smem[32];
    int lane = tid & 31, warp = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (tid < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = tid; i < D; i += blockDim.x) {
        o_row[i] = r_row[i] * inv * weight[i];
    }
}

__global__ void dflash_rms_norm_kernel(
    const float* x,      // [N, D] (may alias out)
    const float* __restrict__ weight, // [D]
    float* out,          // [N, D]
    int D, float eps
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const float* x_row = x + b * D;
    float* o_row = out + b * D;

    float sum_sq = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = x_row[i];
        sum_sq += v * v;
    }
    __shared__ float smem[32];
    int lane = tid & 31, warp = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (tid < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = tid; i < D; i += blockDim.x) {
        o_row[i] = x_row[i] * inv * weight[i];
    }
}

// Full 128-dim NeoX RoPE (partial_rotary_factor = 1.0, theta = 1e7)
__global__ void dflash_rope_neox_full_kernel(
    float* __restrict__ x, // [B, n_heads, 128]
    int B, int n_heads, int pos0
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int i = threadIdx.x; // 0..63
    if (h >= n_heads || b >= B || i >= DF_HEAD_DIM / 2) return;
    float pos = (float)(pos0 + b);
    float freq = 1.0f / powf(DF_ROPE_THETA, (float)(2 * i) / (float)DF_HEAD_DIM);
    float theta = pos * freq;
    float c, s;
    __sincosf(theta, &s, &c);
    float* vec = x + (b * n_heads + h) * DF_HEAD_DIM;
    float x0 = vec[i];
    float x1 = vec[i + DF_HEAD_DIM / 2];
    vec[i]                    = x0 * c - x1 * s;
    vec[i + DF_HEAD_DIM / 2]  = x0 * s + x1 * c;
}

// Store N context K/V tokens into 2048-slot ring buffer (BF16)
__global__ void dflash_store_ctx_kv_kernel(
    const float* __restrict__ k_in, // [N, 256]
    const float* __restrict__ v_in, // [N, 256]
    __nv_bfloat16* __restrict__ k_ring, // [2048, 256]
    __nv_bfloat16* __restrict__ v_ring, // [2048, 256]
    int pos0, int N
) {
    int c = threadIdx.x; // 0..255
    int b = blockIdx.x;
    if (b >= N || c >= DF_KV_DIM) return;
    int slot = (pos0 + b) & (DF_WINDOW - 1);
    k_ring[slot * DF_KV_DIM + c] = __float2bfloat16(k_in[b * DF_KV_DIM + c]);
    v_ring[slot * DF_KV_DIM + c] = __float2bfloat16(v_in[b * DF_KV_DIM + c]);
}

// Causal Sliding-Window GQA Attention for DFlash2 Draft Block (16Q / 2KV, head_dim=128)
// Query b in [0..B-1] at pos = pos_anchor + b attends to:
//   - context KV positions [ctx_start .. pos_anchor - 1] (where ctx_start = max(0, pos_anchor + b - (DF_WINDOW - 1)))
//   - draft block KV positions [0 .. b]
// Grid: dim3(DF_N_HEAD, B), Block: 128 threads (1 thread per head_dim element!)
__global__ void dflash_block_attn_kernel(
    const float* __restrict__ q,             // [B, 16, 128]
    const float* __restrict__ k_blk,         // [B, 2, 128]
    const float* __restrict__ v_blk,         // [B, 2, 128]
    const __nv_bfloat16* __restrict__ k_ctx, // [2048, 2, 128]
    const __nv_bfloat16* __restrict__ v_ctx, // [2048, 2, 128]
    float* __restrict__ out,                 // [B, 16, 128]
    int pos_anchor, int B
) {
    int h = blockIdx.x;      // 0..15
    int b = blockIdx.y;      // 0..B-1
    int d = threadIdx.x;     // 0..127
    if (h >= DF_N_HEAD || b >= B || d >= DF_HEAD_DIM) return;
    int kvh = h / (DF_N_HEAD / DF_N_KV_HEAD); // 0..1
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)

    float qd = q[(b * DF_N_HEAD + h) * DF_HEAD_DIM + d];
    float m = -1e30f;
    float l = 0.0f;
    float o = 0.0f;

    __shared__ float s_dot[4]; // 4 warps = 128 threads
    int lane = d & 31;
    int warp = d >> 5;

    auto attend_kv = [&](float kd, float vd) {
        float prod = qd * kd;
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xffffffff, prod, off);
        if (lane == 0) s_dot[warp] = prod;
        __syncthreads();
        float dot = (s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]) * scale;
        __syncthreads();

        float m_new = fmaxf(m, dot);
        float alpha = expf(m - m_new);
        float p     = expf(dot - m_new);
        l = l * alpha + p;
        o = o * alpha + p * vd;
        m = m_new;
    };

    // Sliding window: pos_q = pos_anchor + b, window = 2048 => earliest valid pos = max(0, pos_q - 2047)
    int ctx_start = pos_anchor + b - (DF_WINDOW - 1);
    if (ctx_start < 0) ctx_start = 0;
    for (int p = ctx_start; p < pos_anchor; ++p) {
        int slot = p & (DF_WINDOW - 1);
        int idx = slot * DF_KV_DIM + kvh * DF_HEAD_DIM + d;
        float kd = __bfloat162float(k_ctx[idx]);
        float vd = __bfloat162float(v_ctx[idx]);
        attend_kv(kd, vd);
    }
    // Draft block causal K/V [0..b]
    for (int j = 0; j <= b; ++j) {
        int idx = (j * DF_N_KV_HEAD + kvh) * DF_HEAD_DIM + d;
        attend_kv(k_blk[idx], v_blk[idx]);
    }

    out[(b * DF_N_HEAD + h) * DF_HEAD_DIM + d] = (l > 0.0f) ? (o / l) : 0.0f;
}

__global__ void dflash_silu_mul_kernel(
    const float* gate,
    const float* __restrict__ up,
    float* out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

// ============================================================================
// Multi-Slot Top-16 Q6_K Indexed LM Head (reads output.weight ONCE for all S<=7 slots!)
// ============================================================================
struct CandPair {
    float val;
    int32_t id;
};

// Stage 1: Grid = (GRID_X, 1), Block = 256 (8 warps).
// Each block processes rows in [row_start, row_end) across the indexed draft vocab,
// computes S dot products per row in registers, and maintains per-slot top-16 in shared memory!
constexpr int DF_TOPK_GRID = 256;

__global__ void dflash_top16_q6_k_stage1_kernel(
    const uint8_t* __restrict__ W,          // Q6_K output.weight [vocab, 2048]
    const int32_t* __restrict__ draft_rows, // [n_vocab] (or nullptr for identity 0..n_vocab-1)
    const block_q8_1* __restrict__ Xq,      // [S, 2048/32 = 64]
    CandPair* __restrict__ blk_out,         // [S, DF_TOPK_GRID, 16]
    int n_vocab, int S,
    const __half* __restrict__ d_lora_b = nullptr, // [V, R] optional lm_head LoRA B
    const float* __restrict__ d_lora_z = nullptr,  // [S, R] optional A @ h
    int lora_rank = 0, float lora_scale = 0.0f
) {
    // Shared memory: per-warp top-16 per slot would be too big; instead, each warp computes
    // 1 row at a time and updates a block-level per-slot top-16? Better: 8 warps compute 8 rows,
    // write their 8 values per slot to smem[S][8], then thread s (0..S-1) inserts all 8 into its
    // register top-16! Zero atomics, ultra-fast!
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int N_BLOCKS = DF_HIDDEN / 256; // 8 Q6_K blocks per row
    constexpr size_t ROW_BYTES = N_BLOCKS * sizeof(block_q6_K);

    __shared__ float s_vals[DF_MAX_BLOCK][8];
    __shared__ int32_t s_ids[DF_MAX_BLOCK][8];
    __shared__ float s_lora_z[DF_MAX_BLOCK][64];
    if (d_lora_b && d_lora_z && lora_rank > 0 && lora_rank <= 64) {
        int tot_z = S * lora_rank;
        for (int i = tid; i < tot_z; i += 256) {
            s_lora_z[i / lora_rank][i % lora_rank] = d_lora_z[i] * lora_scale;
        }
    }
    __syncthreads();

    // Threads 0..S-1 maintain exact top-16 in registers for slot = tid
    float top_v[DF_SEL_TOPK];
    int32_t top_id[DF_SEL_TOPK];
    if (tid < S) {
        #pragma unroll
        for (int k = 0; k < DF_SEL_TOPK; ++k) { top_v[k] = -1e30f; top_id[k] = 0; }
    }

    int rows_per_blk = (n_vocab + DF_TOPK_GRID - 1) / DF_TOPK_GRID;
    int r0 = blockIdx.x * rows_per_blk;
    int r1 = min(n_vocab, r0 + rows_per_blk);

    for (int rbase = r0; rbase < r1; rbase += 8) {
        int r = rbase + warp;
        int32_t real_row = (r < r1) ? (draft_rows ? draft_rows[r] : r) : -1;

        if (real_row >= 0) {
            const uint8_t* row_ptr = W + (size_t)real_row * ROW_BYTES;
            float acc[DF_MAX_BLOCK];
            #pragma unroll
            for (int s = 0; s < DF_MAX_BLOCK; ++s) acc[s] = 0.0f;

            for (int b = 0; b < N_BLOCKS; ++b) {
                const block_q6_K* blk = reinterpret_cast<const block_q6_K*>(row_ptr + b * sizeof(block_q6_K));
                const float d = fp16_to_f32(blk->d);
                // 32 lanes: chunk = lane >> 3 (0..3), off = (lane & 7) * 4 (0,4..28) -> 4 consecutive weights per lane for __dp4a!
                int chunk = lane >> 3;
                int off   = (lane & 7) * 4;
                int sc_i  = chunk * 2 + (off >> 4);
                int ql_off = ((chunk & 1) << 5) + off;
                int ql_shift = (chunk >> 1) * 4;
                int qh_shift = chunk * 2;
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint8_t* ql = blk->ql + half * 64 + ql_off;
                    const uint8_t* qh = blk->qh + half * 32 + off;
                    float ds = d * (float)blk->scales[half * 8 + sc_i];

                    int8_t q0 = (int8_t)(((ql[0] >> ql_shift) & 0xF) | (((qh[0] >> qh_shift) & 3) << 4)) - 32;
                    int8_t q1 = (int8_t)(((ql[1] >> ql_shift) & 0xF) | (((qh[1] >> qh_shift) & 3) << 4)) - 32;
                    int8_t q2 = (int8_t)(((ql[2] >> ql_shift) & 0xF) | (((qh[2] >> qh_shift) & 3) << 4)) - 32;
                    int8_t q3 = (int8_t)(((ql[3] >> ql_shift) & 0xF) | (((qh[3] >> qh_shift) & 3) << 4)) - 32;
                    int w4 = ((int)(uint8_t)q0) | (((int)(uint8_t)q1) << 8) | (((int)(uint8_t)q2) << 16) | (((int)(uint8_t)q3) << 24);

                    int q8_idx = b * 8 + half * 4 + chunk;
                    #pragma unroll
                    for (int s = 0; s < DF_MAX_BLOCK; ++s) {
                        if (s < S) {
                            const block_q8_1& xq = Xq[s * (DF_HIDDEN / 32) + q8_idx];
                            int x4 = __ldg(reinterpret_cast<const int*>(xq.qs + off));
                            acc[s] += ds * __half2float(__ldg(&xq.d)) * (float)__dp4a(w4, x4, 0);
                        }
                    }
                }
            }
            if (d_lora_b && lora_rank > 0 && lora_rank <= 64) {
                const __half* brow = d_lora_b + (size_t)real_row * lora_rank;
                for (int rr = lane; rr < lora_rank; rr += 32) {
                    float bv = __half2float(__ldg(&brow[rr]));
                    #pragma unroll
                    for (int s = 0; s < DF_MAX_BLOCK; ++s) {
                        if (s < S) acc[s] += bv * s_lora_z[s][rr];
                    }
                }
            }
            #pragma unroll
            for (int s = 0; s < DF_MAX_BLOCK; ++s) {
                if (s < S) {
                    float v = acc[s];
                    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
                    if (lane == 0) {
                        s_vals[s][warp] = v;
                        s_ids[s][warp]  = real_row;
                    }
                }
            }
        } else if (lane == 0) {
            #pragma unroll
            for (int s = 0; s < DF_MAX_BLOCK; ++s) {
                s_vals[s][warp] = -1e30f;
                s_ids[s][warp]  = 0;
            }
        }
        __syncthreads();

        if (tid < S) {
            for (int w = 0; w < 8; ++w) {
                float v = s_vals[tid][w];
                if (v > top_v[DF_SEL_TOPK - 1]) {
                    int32_t id = s_ids[tid][w];
                    int k = DF_SEL_TOPK - 1;
                    while (k > 0 && v > top_v[k - 1]) {
                        top_v[k]  = top_v[k - 1];
                        top_id[k] = top_id[k - 1];
                        --k;
                    }
                    top_v[k]  = v;
                    top_id[k] = id;
                }
            }
        }
        __syncthreads();
    }

    if (tid < S) {
        CandPair* dst = blk_out + (tid * DF_TOPK_GRID + blockIdx.x) * DF_SEL_TOPK;
        for (int k = 0; k < DF_SEL_TOPK; ++k) {
            dst[k] = {top_v[k], top_id[k]};
        }
    }
}

// Stage 2: S blocks, 1 thread per block (or 32 threads) merges DF_TOPK_GRID * 16 = 2048 candidates -> top-16
__global__ void dflash_top16_stage2_kernel(
    const CandPair* __restrict__ blk_in, // [S, DF_TOPK_GRID * 16]
    CandPair* __restrict__ out,          // [S, 16]
    int S
) {
    int s = blockIdx.x;
    if (s >= S || threadIdx.x != 0) return;
    const CandPair* src = blk_in + s * (DF_TOPK_GRID * DF_SEL_TOPK);
    CandPair top[DF_SEL_TOPK];
    for (int k = 0; k < DF_SEL_TOPK; ++k) top[k] = {-1e30f, 0};
    int total = DF_TOPK_GRID * DF_SEL_TOPK;
    for (int i = 0; i < total; ++i) {
        float v = src[i].val;
        if (v > top[DF_SEL_TOPK - 1].val) {
            int k = DF_SEL_TOPK - 1;
            while (k > 0 && v > top[k - 1].val) {
                top[k] = top[k - 1];
                --k;
            }
            top[k] = src[i];
        }
    }
    for (int k = 0; k < DF_SEL_TOPK; ++k) out[s * DF_SEL_TOPK + k] = top[k];
}

// ============================================================================
// DFlash2 KV Checkpoint (10.5 MB in Host RAM for instant prefix restore)
// ============================================================================
struct DFlash2KVCheckpoint {
    int n_tokens = 0;
    std::vector<uint16_t> kv_data; // [DF_NUM_LAYERS * 2 * DF_WINDOW * DF_KV_DIM]
};

// ============================================================================
// DFlash2LayerGPU & DFlash2Model
// ============================================================================
struct DFlash2LayerGPU {
    float* input_layernorm = nullptr;          // [2048]
    float* post_attention_layernorm = nullptr; // [2048]
    float* q_norm = nullptr;                   // [128]
    float* k_norm = nullptr;                   // [128]
    float* attn_conv_base = nullptr;           // [2, 2, 2048]
    float* mlp_conv_base  = nullptr;           // [2, 2, 2048]

    // Q8_0 SoA weights (int8_t[N*K] + __half[N*K/32] -> 47% less VRAM & ~1.9x faster dp4a GEMV!)
    uint8_t* q_proj = nullptr;           // [2048, 2048]
    uint8_t* k_proj = nullptr;           // [256, 2048]
    uint8_t* v_proj = nullptr;           // [256, 2048]
    uint8_t* o_proj = nullptr;           // [2048, 2048]
    uint8_t* gate_proj = nullptr;        // [6144, 2048]
    uint8_t* up_proj   = nullptr;        // [6144, 2048]
    uint8_t* down_proj = nullptr;        // [2048, 6144]
    uint8_t* attn_conv_kproj = nullptr;  // [512, 2048]
    uint8_t* mlp_conv_kproj  = nullptr;  // [512, 2048]
};

struct DFlash2Model {
    bool loaded = false;
    int block_size = DF_MAX_BLOCK; // 2..8 (1 anchor + block_size-1 proposals)
    int layer_offset = 1;          // SGLang captures post-hc_attn_mix at target_layer_ids + 1
    int target_capture_layers[DF_NUM_LAYERS] = {20, 24, 28, 32, 36};

    SafetensorsFile st;
    // Host-resident BF16 codebooks (0 MB VRAM!)
    const uint16_t* h_pred_cb = nullptr; // [248320, 256]
    const uint16_t* h_succ_cb = nullptr; // [248320, 256]

    // GPU weights (single contiguous slabs for fast load & clean free)
    uint8_t* d_q8_slab = nullptr;
    float*   d_f32_slab = nullptr;

    uint8_t* fc_w = nullptr;               // [2048, 10240] Q8_0 SoA
    float* hidden_norm_w = nullptr;        // [2048]
    float* final_norm_w  = nullptr;        // [2048]
    uint8_t* sel_hproj_w = nullptr;        // [256, 2048] Q8_0 SoA
    DFlash2LayerGPU layers[DF_NUM_LAYERS];

    // 2048-slot sliding window KV cache (10.5 MB VRAM total)
    __nv_bfloat16* d_kv_ring = nullptr; // [DF_NUM_LAYERS, 2 (K/V), DF_WINDOW, DF_KV_DIM]
    int kv_len = 0;

    // Scratch buffers
    float* d_aux_concat = nullptr;   // [CTX_CHUNK, 10240]
    static constexpr int CTX_CHUNK = 256;
    float* d_ctx_h   = nullptr;      // [CTX_CHUNK, 2048]
    float* d_ctx_k   = nullptr;      // [CTX_CHUNK, 256]
    float* d_ctx_v   = nullptr;      // [CTX_CHUNK, 256]

    // Draft block scratch (B <= 8)
    float* d_x       = nullptr;      // [8, 2048]
    float* d_res     = nullptr;      // [8, 2048]
    float* d_tmp     = nullptr;      // [8, 2048]
    float* d_q       = nullptr;      // [8, 2048]
    float* d_k_blk   = nullptr;      // [8, 256]
    float* d_v_blk   = nullptr;      // [8, 256]
    float* d_attn_o  = nullptr;      // [8, 2048]
    float* d_gate    = nullptr;      // [8, 6144]
    float* d_up      = nullptr;      // [8, 6144]
    float* d_delta_a = nullptr;      // [8, 512]
    float* d_delta_m = nullptr;      // [8, 512]
    float* d_hproj   = nullptr;      // [8, 256]
    block_q8_1* d_xq_slots = nullptr;// [8, 10240/32 = 320] (large enough for fc K=10240!)
    CandPair* d_top16_s1   = nullptr;// [8, DF_TOPK_GRID, 16]
    CandPair* d_top16_out  = nullptr;// [8, 16]

    // Shared external FP16 scratch from Qwen4Engine (for prefill M > 8 cuBLAS calls, 0 extra VRAM!)
    __half* ext_W_fp16 = nullptr;
    __half* ext_X_fp16 = nullptr;

    // Pinned host buffers for fast D2H/H2D
    float* h_emb_pinned   = nullptr; // [8, 2048]
    float* h_hproj_pinned = nullptr; // [8, 256]
    CandPair* h_top16_pinned = nullptr; // [8, 16]
    std::vector<float> h_mask_emb;   // cached dequantized embedding of token 248077
    float* d_mask_emb     = nullptr; // [2048] VRAM-resident mask embedding (eliminates 56 KB H2D/step!)

    // Per-layer CUDA Graphs (Port of Basalt-Ada #1488: replaces ~85 kernel launches/draft with 10 graph replays!)
    bool graphs_ready = false;
    cudaGraphExec_t g_pre_attn[DF_NUM_LAYERS]  = {};
    cudaGraphExec_t g_post_attn[DF_NUM_LAYERS] = {};

    void upload_mask_emb(const float* host_emb) {
        h_mask_emb.assign(host_emb, host_emb + DF_HIDDEN);
        if (!d_mask_emb) CUDA_CHECK(cudaMalloc(&d_mask_emb, DF_HIDDEN * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_mask_emb, host_emb, DF_HIDDEN * sizeof(float), cudaMemcpyHostToDevice));
    }

    static inline float bf16_to_f32(uint16_t u) {
        uint32_t v = (uint32_t)u << 16;
        float f;
        std::memcpy(&f, &v, 4);
        return f;
    }

    bool load(const std::string& dir, int block_sz, int offset = 1) {
        block_size = std::max(2, std::min(DF_MAX_BLOCK, block_sz));
        layer_offset = offset;
        for (int i = 0; i < DF_NUM_LAYERS; ++i) {
            target_capture_layers[i] = DF_TARGET_LAYERS_BASE[i] + layer_offset;
        }

        std::string st_path = dir + "/model.safetensors";
        if (!st.open(st_path)) return false;

        // Host codebooks (zero-copy mmap!)
        size_t nb_p = 0, nb_s = 0;
        h_pred_cb = reinterpret_cast<const uint16_t*>(st.ptr("candidate_selector.predecessor_codebook", &nb_p));
        h_succ_cb = reinterpret_cast<const uint16_t*>(st.ptr("candidate_selector.successor_codebook", &nb_s));
        if (!h_pred_cb || !h_succ_cb) return false;

        // Calculate GPU slab sizes (Q8_0 SoA: 34 bytes per 32 elements, padded to 64B per tensor for 16B alignment)
        auto q8_soa_bytes = [](size_t elems) -> size_t {
            size_t raw = elems + (elems / 32) * 2;
            return (raw + 63) & ~(size_t)63;
        };
        size_t q8_total = 0;
        q8_total += q8_soa_bytes((size_t)DF_HIDDEN * (DF_NUM_LAYERS * DF_HIDDEN)); // fc [2048, 10240]
        q8_total += q8_soa_bytes((size_t)DF_SEL_RANK * DF_HIDDEN);                 // hidden_projection [256, 2048]
        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            q8_total += q8_soa_bytes((size_t)DF_HIDDEN * DF_HIDDEN); // q
            q8_total += q8_soa_bytes((size_t)DF_KV_DIM * DF_HIDDEN); // k
            q8_total += q8_soa_bytes((size_t)DF_KV_DIM * DF_HIDDEN); // v
            q8_total += q8_soa_bytes((size_t)DF_HIDDEN * DF_HIDDEN); // o
            q8_total += q8_soa_bytes((size_t)DF_INTER  * DF_HIDDEN); // gate
            q8_total += q8_soa_bytes((size_t)DF_INTER  * DF_HIDDEN); // up
            q8_total += q8_soa_bytes((size_t)DF_HIDDEN * DF_INTER);  // down
            q8_total += q8_soa_bytes((size_t)DF_CONV_PROJ_DIM * DF_HIDDEN); // attn_conv kproj
            q8_total += q8_soa_bytes((size_t)DF_CONV_PROJ_DIM * DF_HIDDEN); // mlp_conv kproj
        }

        size_t n_f32 = 0;
        n_f32 += DF_HIDDEN * 2; // hidden_norm + final_norm
        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            n_f32 += DF_HIDDEN * 2 + DF_HEAD_DIM * 2 + 2 * (2 * DF_CONV_TAPS * DF_HIDDEN);
        }

        CUDA_CHECK(cudaMalloc(&d_q8_slab,  q8_total));
        CUDA_CHECK(cudaMalloc(&d_f32_slab, n_f32 * sizeof(float)));

        uint8_t* p_q8 = d_q8_slab;
        float* p_f32 = d_f32_slab;

        auto upload_q8_soa = [&](const std::string& name, size_t elems) -> uint8_t* {
            size_t nb = 0;
            const uint16_t* src = reinterpret_cast<const uint16_t*>(st.ptr(name, &nb));
            if (!src || nb != elems * 2) {
                std::fprintf(stderr, "[dflash2] Size mismatch for %s: got %zu expected %zu\n", name.c_str(), nb, elems * 2);
                std::exit(1);
            }
            size_t n_blks = elems / 32;
            size_t out_bytes = q8_soa_bytes(elems);
            std::vector<uint8_t> soa(out_bytes, 0);
            int8_t* dst_q = reinterpret_cast<int8_t*>(soa.data());
            __half* dst_s = reinterpret_cast<__half*>(soa.data() + elems);

            #pragma omp parallel for schedule(static)
            for (size_t b = 0; b < n_blks; ++b) {
                float vals[32];
                float amax = 0.0f;
                const uint16_t* sb = src + b * 32;
                for (int j = 0; j < 32; ++j) {
                    float v = bf16_to_f32(sb[j]);
                    vals[j] = v;
                    float av = fabsf(v);
                    if (av > amax) amax = av;
                }
                float d = amax / 127.0f;
                float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int8_t* qb = dst_q + b * 32;
                for (int j = 0; j < 32; ++j) {
                    int q = (int)lrintf(vals[j] * id);
                    if (q > 127) q = 127;
                    if (q < -127) q = -127;
                    qb[j] = (int8_t)q;
                }
                dst_s[b] = __float2half(d);
            }
            uint8_t* dst = p_q8;
            CUDA_CHECK(cudaMemcpy(dst, soa.data(), out_bytes, cudaMemcpyHostToDevice));
            p_q8 += out_bytes;
            return dst;
        };

        auto upload_f32 = [&](const std::string& name, size_t elems) -> float* {
            size_t nb = 0;
            const uint16_t* src = reinterpret_cast<const uint16_t*>(st.ptr(name, &nb));
            if (!src || nb != elems * 2) {
                std::fprintf(stderr, "[dflash2] Size mismatch for %s: got %zu expected %zu\n", name.c_str(), nb, elems * 2);
                std::exit(1);
            }
            std::vector<float> tmp(elems);
            for (size_t i = 0; i < elems; ++i) tmp[i] = bf16_to_f32(src[i]);
            float* dst = p_f32;
            CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
            p_f32 += elems;
            return dst;
        };

        fc_w          = upload_q8_soa("fc.weight", (size_t)DF_HIDDEN * DF_NUM_LAYERS * DF_HIDDEN);
        hidden_norm_w = upload_f32   ("hidden_norm.weight", DF_HIDDEN);
        final_norm_w  = upload_f32   ("norm.weight", DF_HIDDEN);
        sel_hproj_w   = upload_q8_soa("candidate_selector.hidden_projection.weight", (size_t)DF_SEL_RANK * DF_HIDDEN);

        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            std::string pre = "layers." + std::to_string(l) + ".";
            auto& L = layers[l];
            L.input_layernorm          = upload_f32 (pre + "input_layernorm.weight", DF_HIDDEN);
            L.post_attention_layernorm = upload_f32 (pre + "post_attention_layernorm.weight", DF_HIDDEN);
            L.q_norm                   = upload_f32 (pre + "self_attn.q_norm.weight", DF_HEAD_DIM);
            L.k_norm                   = upload_f32 (pre + "self_attn.k_norm.weight", DF_HEAD_DIM);
            L.attn_conv_base           = upload_f32 (pre + "attention_conv.base_kernel", 2 * DF_CONV_TAPS * DF_HIDDEN);
            L.mlp_conv_base            = upload_f32 (pre + "mlp_conv.base_kernel",       2 * DF_CONV_TAPS * DF_HIDDEN);

            L.q_proj          = upload_q8_soa(pre + "self_attn.q_proj.weight", (size_t)DF_HIDDEN * DF_HIDDEN);
            L.k_proj          = upload_q8_soa(pre + "self_attn.k_proj.weight", (size_t)DF_KV_DIM  * DF_HIDDEN);
            L.v_proj          = upload_q8_soa(pre + "self_attn.v_proj.weight", (size_t)DF_KV_DIM  * DF_HIDDEN);
            L.o_proj          = upload_q8_soa(pre + "self_attn.o_proj.weight", (size_t)DF_HIDDEN * DF_HIDDEN);
            L.gate_proj       = upload_q8_soa(pre + "mlp.gate_proj.weight",    (size_t)DF_INTER  * DF_HIDDEN);
            L.up_proj         = upload_q8_soa(pre + "mlp.up_proj.weight",      (size_t)DF_INTER  * DF_HIDDEN);
            L.down_proj       = upload_q8_soa(pre + "mlp.down_proj.weight",    (size_t)DF_HIDDEN * DF_INTER);
            L.attn_conv_kproj = upload_q8_soa(pre + "attention_conv.kernel_projection.weight", (size_t)DF_CONV_PROJ_DIM * DF_HIDDEN);
            L.mlp_conv_kproj  = upload_q8_soa(pre + "mlp_conv.kernel_projection.weight",       (size_t)DF_CONV_PROJ_DIM * DF_HIDDEN);
        }

        // Allocate 2048-slot sliding window KV ring buffer (10.5 MB)
        size_t kv_elems = (size_t)DF_NUM_LAYERS * 2 * DF_WINDOW * DF_KV_DIM;
        CUDA_CHECK(cudaMalloc(&d_kv_ring, kv_elems * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(d_kv_ring, 0, kv_elems * sizeof(__nv_bfloat16)));

        // Allocate scratch buffers
        CUDA_CHECK(cudaMalloc(&d_aux_concat, (size_t)CTX_CHUNK * DF_NUM_LAYERS * DF_HIDDEN * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ctx_h,      (size_t)CTX_CHUNK * DF_HIDDEN * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ctx_k,      (size_t)CTX_CHUNK * DF_KV_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ctx_v,      (size_t)CTX_CHUNK * DF_KV_DIM * sizeof(float)));

        CUDA_CHECK(cudaMalloc(&d_x,          DF_MAX_BLOCK * DF_HIDDEN * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_res,        DF_MAX_BLOCK * DF_HIDDEN * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tmp,        DF_MAX_BLOCK * DF_HIDDEN * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_q,          DF_MAX_BLOCK * DF_HIDDEN * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_k_blk,      DF_MAX_BLOCK * DF_KV_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_v_blk,      DF_MAX_BLOCK * DF_KV_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_attn_o,     DF_MAX_BLOCK * DF_HIDDEN * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gate,       DF_MAX_BLOCK * DF_INTER  * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_up,         DF_MAX_BLOCK * DF_INTER  * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_delta_a,    DF_MAX_BLOCK * DF_CONV_PROJ_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_delta_m,    DF_MAX_BLOCK * DF_CONV_PROJ_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_hproj,      DF_MAX_BLOCK * DF_SEL_RANK * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_xq_slots,   DF_MAX_BLOCK * ((DF_NUM_LAYERS * DF_HIDDEN) / 32) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_top16_s1,   DF_MAX_BLOCK * DF_TOPK_GRID * DF_SEL_TOPK * sizeof(CandPair)));
        CUDA_CHECK(cudaMalloc(&d_top16_out,  DF_MAX_BLOCK * DF_SEL_TOPK * sizeof(CandPair)));

        CUDA_CHECK(cudaHostAlloc(&h_emb_pinned,   DF_MAX_BLOCK * DF_HIDDEN * sizeof(float), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_hproj_pinned, DF_MAX_BLOCK * DF_SEL_RANK * sizeof(float), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_top16_pinned, DF_MAX_BLOCK * DF_SEL_TOPK * sizeof(CandPair), cudaHostAllocDefault));

        loaded = true;
        std::printf("  [dflash2] Loaded %s (%.1f MB Q8_0 SoA GPU + 10.5 MB KV ring + 254 MB host codebooks, block=%d, taps=[%d,%d,%d,%d,%d])\n",
                    dir.c_str(), (q8_total + n_f32 * 4.0) / 1e6, block_size,
                    target_capture_layers[0], target_capture_layers[1], target_capture_layers[2],
                    target_capture_layers[3], target_capture_layers[4]);
        return true;
    }

    inline __nv_bfloat16* k_ring(int l) const {
        return d_kv_ring + ((size_t)l * 2 + 0) * DF_WINDOW * DF_KV_DIM;
    }
    inline __nv_bfloat16* v_ring(int l) const {
        return d_kv_ring + ((size_t)l * 2 + 1) * DF_WINDOW * DF_KV_DIM;
    }

    void reset() { kv_len = 0; }

    void save_checkpoint(DFlash2KVCheckpoint& ckpt, cudaStream_t stream) const {
        if (!loaded) return;
        ckpt.n_tokens = kv_len;
        size_t kv_elems = (size_t)DF_NUM_LAYERS * 2 * DF_WINDOW * DF_KV_DIM;
        ckpt.kv_data.resize(kv_elems);
        CUDA_CHECK(cudaMemcpyAsync(ckpt.kv_data.data(), d_kv_ring, kv_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    }

    void restore_checkpoint(const DFlash2KVCheckpoint& ckpt, cudaStream_t stream) {
        if (!loaded || ckpt.kv_data.empty()) return;
        kv_len = ckpt.n_tokens;
        size_t kv_elems = (size_t)DF_NUM_LAYERS * 2 * DF_WINDOW * DF_KV_DIM;
        CUDA_CHECK(cudaMemcpyAsync(d_kv_ring, ckpt.kv_data.data(), kv_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
    }

    // Q8_0 SoA GEMM/GEMV helper: uses native int4 dp4a GEMV for M <= 8, FP16 cuBLAS for M > 8 (prefill)!
    void bf16_mm(cublasHandle_t cublas, cudaStream_t stream,
                 const uint8_t* W, const float* X, float* Y,
                 int M, int N, int K, bool xq_ready = false) {
        launch_gemm(cublas, W, GGMLType::Q8_0, X, Y, ext_W_fp16, ext_X_fp16,
                    M, N, K, 1.0f, false, stream,
                    (M <= 8) ? d_xq_slots : nullptr, xq_ready, true);
    }

    // Ingest N <= CTX_CHUNK target aux hidden states already packed in d_aux_concat [N, 10240]
    // for positions [pos0 .. pos0 + N - 1] into the 5-layer sliding-window KV cache.
    void ingest_context_chunk(cublasHandle_t cublas, cudaStream_t stream, int pos0, int N) {
        if (!loaded || N <= 0) return;
        // 1. Project [N, 10240] -> [N, 2048] + RMSNorm(hidden_norm)
        bf16_mm(cublas, stream, fc_w, d_aux_concat, d_ctx_h, N, DF_HIDDEN, DF_NUM_LAYERS * DF_HIDDEN);
        dflash_rms_norm_kernel<<<N, 256, 0, stream>>>(d_ctx_h, hidden_norm_w, d_ctx_h, DF_HIDDEN, DF_RMS_EPS);

        // 2. For each of the 5 DFlash layers, compute K, V, k_norm, full-128 NeoX RoPE, write to ring buffer
        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            const auto& L = layers[l];
            bf16_mm(cublas, stream, L.k_proj, d_ctx_h, d_ctx_k, N, DF_KV_DIM, DF_HIDDEN);
            bf16_mm(cublas, stream, L.v_proj, d_ctx_h, d_ctx_v, N, DF_KV_DIM, DF_HIDDEN);
            dflash_rms_norm_kernel<<<N * DF_N_KV_HEAD, 128, 0, stream>>>(d_ctx_k, L.k_norm, d_ctx_k, DF_HEAD_DIM, DF_RMS_EPS);
            dflash_rope_neox_full_kernel<<<dim3(DF_N_KV_HEAD, N), DF_HEAD_DIM / 2, 0, stream>>>(d_ctx_k, N, DF_N_KV_HEAD, pos0);
            dflash_store_ctx_kv_kernel<<<N, DF_KV_DIM, 0, stream>>>(d_ctx_k, d_ctx_v, k_ring(l), v_ring(l), pos0, N);
        }
        kv_len = pos0 + N;
    }

    // Run 1 parallel DFlash2 block forward pass and select block_size tokens:
    // out_tokens[0] = anchor_tok, out_tokens[1..block_size-1] = proposed tokens.
    // When temp > 0, samples from the selector's top-16 distribution q(x) and writes q_probs/q_ids for exact rejection sampling!
    void draft_block(
        cublasHandle_t cublas,
        cudaStream_t stream,
        int32_t anchor_tok,
        int pos_anchor,
        const float* anchor_emb_host, // [2048] dequantized anchor embedding
        const uint8_t* d_output_w_q6k,
        const int32_t* d_draft_rows,
        int n_draft_vocab,
        int32_t* out_tokens,          // [block_size]
        float temp = 0.0f,
        float top_p = 0.95f,
        std::mt19937* rng = nullptr,
        float* out_q_prob = nullptr,  // [block_size-1] q(chosen_tok)
        int32_t (*out_q_ids)[DF_SEL_TOPK] = nullptr,
        float   (*out_q_dist)[DF_SEL_TOPK] = nullptr,
        float* out_conf = nullptr,    // [block_size-1] calibrated confidence p(chosen_tok) for adaptive verify width
        const __half* d_lora_a = nullptr,
        const __half* d_lora_b = nullptr,
        float* d_lora_z = nullptr,
        int lora_rank = 0,
        float lora_scale = 0.0f
    ) {
        const int B = block_size;
        const int S = B - 1; // number of proposal slots (1..B-1)
        out_tokens[0] = anchor_tok;

        // 1. Copy ONLY the single anchor row [2048] H2D (8 KB instead of 64 KB!); rows 1..B-1 come from VRAM d_mask_emb!
        std::memcpy(h_emb_pinned, anchor_emb_host, DF_HIDDEN * sizeof(float));
        CUDA_CHECK(cudaMemcpyAsync(d_x, h_emb_pinned, DF_HIDDEN * sizeof(float), cudaMemcpyHostToDevice, stream));

        // 2. Capture per-layer CUDA graphs once (eliminates ~85 kernel launches per draft step!)
        auto emit_pre_attn = [&](int l) {
            const auto& L = layers[l];
            if (l == 0) {
                dflash_fill_mask_rows_kernel<<<dim3(DF_HIDDEN / 256, B - 1), 256, 0, stream>>>(d_x, d_mask_emb, B);
                CUDA_CHECK(cudaMemcpyAsync(d_res, d_x, B * DF_HIDDEN * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                dflash_rms_norm_kernel<<<B, 256, 0, stream>>>(d_x, L.input_layernorm, d_x, DF_HIDDEN, DF_RMS_EPS);
            } else {
                dflash_grouped_conv_kernel<<<dim3(DF_HIDDEN / 256, B), 256, 0, stream>>>(
                    d_x, d_delta_m, layers[l - 1].mlp_conv_base + DF_CONV_TAPS * DF_HIDDEN, d_tmp, B, 1);
                dflash_add_rms_norm_kernel<<<B, 256, 0, stream>>>(d_res, d_tmp, L.input_layernorm, d_x, DF_HIDDEN, DF_RMS_EPS);
            }
            bf16_mm(cublas, stream, L.attn_conv_kproj, d_x, d_delta_a, B, DF_CONV_PROJ_DIM, DF_HIDDEN);
            dflash_grouped_conv_kernel<<<dim3(DF_HIDDEN / 256, B), 256, 0, stream>>>(
                d_x, d_delta_a, L.attn_conv_base, d_tmp, B, 0);
            bf16_mm(cublas, stream, L.q_proj, d_tmp, d_q,     B, DF_HIDDEN, DF_HIDDEN, false);
            bf16_mm(cublas, stream, L.k_proj, d_tmp, d_k_blk, B, DF_KV_DIM, DF_HIDDEN, true);
            bf16_mm(cublas, stream, L.v_proj, d_tmp, d_v_blk, B, DF_KV_DIM, DF_HIDDEN, true);
            dflash_rms_norm_kernel<<<B * DF_N_HEAD,    128, 0, stream>>>(d_q,     L.q_norm, d_q,     DF_HEAD_DIM, DF_RMS_EPS);
            dflash_rms_norm_kernel<<<B * DF_N_KV_HEAD, 128, 0, stream>>>(d_k_blk, L.k_norm, d_k_blk, DF_HEAD_DIM, DF_RMS_EPS);
        };

        auto emit_post_attn = [&](int l) {
            const auto& L = layers[l];
            bf16_mm(cublas, stream, L.o_proj, d_attn_o, d_x, B, DF_HIDDEN, DF_HIDDEN);
            dflash_grouped_conv_kernel<<<dim3(DF_HIDDEN / 256, B), 256, 0, stream>>>(
                d_x, d_delta_a, L.attn_conv_base + DF_CONV_TAPS * DF_HIDDEN, d_tmp, B, 1);
            dflash_add_rms_norm_kernel<<<B, 256, 0, stream>>>(d_res, d_tmp, L.post_attention_layernorm, d_x, DF_HIDDEN, DF_RMS_EPS);
            bf16_mm(cublas, stream, L.mlp_conv_kproj, d_x, d_delta_m, B, DF_CONV_PROJ_DIM, DF_HIDDEN);
            dflash_grouped_conv_kernel<<<dim3(DF_HIDDEN / 256, B), 256, 0, stream>>>(
                d_x, d_delta_m, L.mlp_conv_base, d_tmp, B, 0);
            bf16_mm(cublas, stream, L.gate_proj, d_tmp, d_gate, B, DF_INTER, DF_HIDDEN, false);
            bf16_mm(cublas, stream, L.up_proj,   d_tmp, d_up,   B, DF_INTER, DF_HIDDEN, true);
            dflash_silu_mul_kernel<<<(B * DF_INTER + 255) / 256, 256, 0, stream>>>(d_gate, d_up, d_gate, B * DF_INTER);
            bf16_mm(cublas, stream, L.down_proj, d_gate, d_x, B, DF_HIDDEN, DF_INTER);
            if (l == DF_NUM_LAYERS - 1) {
                dflash_grouped_conv_kernel<<<dim3(DF_HIDDEN / 256, B), 256, 0, stream>>>(
                    d_x, d_delta_m, L.mlp_conv_base + DF_CONV_TAPS * DF_HIDDEN, d_tmp, B, 1);
                dflash_add_rms_norm_kernel<<<B, 256, 0, stream>>>(d_res, d_tmp, final_norm_w, d_x, DF_HIDDEN, DF_RMS_EPS);
                // sel_hproj_w also quantizes d_prop_h (S rows) into d_xq_slots for the Q6_K LM head!
                const float* d_prop_h = d_x + DF_HIDDEN;
                bf16_mm(cublas, stream, sel_hproj_w, d_prop_h, d_hproj, S, DF_SEL_RANK, DF_HIDDEN, false);
            }
        };

        if (!graphs_ready) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                cudaGraph_t g1 = nullptr, g2 = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                emit_pre_attn(l);
                CUDA_CHECK(cudaStreamEndCapture(stream, &g1));
                CUDA_CHECK(cudaGraphInstantiate(&g_pre_attn[l], g1, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphDestroy(g1));

                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                emit_post_attn(l);
                CUDA_CHECK(cudaStreamEndCapture(stream, &g2));
                CUDA_CHECK(cudaGraphInstantiate(&g_post_attn[l], g2, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphDestroy(g2));
            }
            graphs_ready = true;
        }

        // 3. Execute 5 layers via 10 CUDA Graph replays + 3 dynamic pos_anchor kernels per layer!
        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            CUDA_CHECK(cudaGraphLaunch(g_pre_attn[l], stream));
            dflash_rope_neox_full_kernel<<<dim3(DF_N_HEAD,    B), DF_HEAD_DIM / 2, 0, stream>>>(d_q,     B, DF_N_HEAD,    pos_anchor);
            dflash_rope_neox_full_kernel<<<dim3(DF_N_KV_HEAD, B), DF_HEAD_DIM / 2, 0, stream>>>(d_k_blk, B, DF_N_KV_HEAD, pos_anchor);
            dflash_block_attn_kernel<<<dim3(DF_N_HEAD, B), DF_HEAD_DIM, 0, stream>>>(
                d_q, d_k_blk, d_v_blk, k_ring(l), v_ring(l), d_attn_o, pos_anchor, B);
            CUDA_CHECK(cudaGraphLaunch(g_post_attn[l], stream));
        }

        // 4. Single-pass multi-slot Top-16 Q6_K LM Head (d_xq_slots already holds Q8_1(d_prop_h) from g_post_attn[4]!)
        if (d_lora_a && d_lora_b && d_lora_z && lora_rank > 0) {
            lm_head_lora_a_kernel<<<dim3(lora_rank, S), 256, 0, stream>>>(d_lora_a, d_x + DF_HIDDEN, d_lora_z, lora_rank, DF_HIDDEN, S);
        }
        dflash_top16_q6_k_stage1_kernel<<<DF_TOPK_GRID, 256, 0, stream>>>(
            d_output_w_q6k, d_draft_rows, d_xq_slots, d_top16_s1, n_draft_vocab, S,
            d_lora_b, d_lora_z, lora_rank, lora_scale);
        dflash_top16_stage2_kernel<<<S, 1, 0, stream>>>(d_top16_s1, d_top16_out, S);

        CUDA_CHECK(cudaMemcpyAsync(h_top16_pinned, d_top16_out, S * DF_SEL_TOPK * sizeof(CandPair), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_hproj_pinned, d_hproj,     S * DF_SEL_RANK * sizeof(float),    cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // 5. Pairwise Candidate Selector path walk on CPU (~15 us!)
        int32_t pred = anchor_tok;
        float a_vec[DF_SEL_RANK];
        for (int s = 0; s < S; ++s) {
            const uint16_t* pred_row = h_pred_cb + (size_t)pred * DF_SEL_RANK;
            const float* hp = h_hproj_pinned + s * DF_SEL_RANK;
            for (int d = 0; d < DF_SEL_RANK; ++d) {
                a_vec[d] = bf16_to_f32(pred_row[d]) * hp[d];
            }
            const CandPair* cands = h_top16_pinned + s * DF_SEL_TOPK;
            float scores[DF_SEL_TOPK];
            int32_t ids[DF_SEL_TOPK];
            float max_s = -1e30f;
            int best_c = 0;
            for (int c = 0; c < DF_SEL_TOPK; ++c) {
                int32_t cid = cands[c].id;
                ids[c] = cid;
                if (cid < 0 || cid >= DF_VOCAB_SIZE) { scores[c] = -1e30f; continue; }
                const uint16_t* succ_row = h_succ_cb + (size_t)cid * DF_SEL_RANK;
                float trans = 0.0f;
                for (int d = 0; d < DF_SEL_RANK; ++d) {
                    trans += a_vec[d] * bf16_to_f32(succ_row[d]);
                }
                scores[c] = cands[c].val + trans;
                if (scores[c] > max_s) { max_s = scores[c]; best_c = c; }
            }
            if (temp <= 0.0f || !rng) {
                out_tokens[s + 1] = ids[best_c];
                if (out_conf) {
                    // Greedy argmax matches target much more often than T=1.0 softmax; sharpen at T=0.5 for accurate calibration
                    float sum_e = 0.0f;
                    for (int c = 0; c < DF_SEL_TOPK; ++c) {
                        if (scores[c] > -1e20f) sum_e += expf((scores[c] - max_s) * 2.0f);
                    }
                    out_conf[s] = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.6f;
                }
                pred = ids[best_c];
            } else {
                // Softmax over top-16 candidates at temp (+ top_p truncation) for exact speculative rejection sampling!
                int order[DF_SEL_TOPK];
                for (int c = 0; c < DF_SEL_TOPK; ++c) order[c] = c;
                std::sort(order, order + DF_SEL_TOPK, [&](int a, int b) { return scores[a] > scores[b]; });
                float probs[DF_SEL_TOPK];
                float sum = 0.0f;
                float inv_t = 1.0f / temp;
                for (int i = 0; i < DF_SEL_TOPK; ++i) {
                    float sc = scores[order[i]];
                    probs[i] = (sc > -1e20f) ? expf((sc - max_s) * inv_t) : 0.0f;
                    sum += probs[i];
                }
                if (sum <= 0.0f) {
                    out_tokens[s + 1] = ids[best_c];
                    if (out_q_prob) out_q_prob[s] = 1.0f;
                    pred = ids[best_c];
                } else {
                    for (int i = 0; i < DF_SEL_TOPK; ++i) probs[i] /= sum;
                    float cum = 0.0f;
                    int keep = DF_SEL_TOPK;
                    for (int i = 0; i < DF_SEL_TOPK; ++i) {
                        cum += probs[i];
                        if (cum >= top_p) { keep = i + 1; break; }
                    }
                    float ksum = 0.0f;
                    for (int i = 0; i < keep; ++i) ksum += probs[i];
                    for (int i = 0; i < keep; ++i) probs[i] /= ksum;
                    for (int i = keep; i < DF_SEL_TOPK; ++i) probs[i] = 0.0f;

                    std::uniform_real_distribution<float> udist(0.0f, 1.0f);
                    float r = udist(*rng);
                    float acc = 0.0f;
                    int pick = keep - 1;
                    for (int i = 0; i < keep; ++i) {
                        acc += probs[i];
                        if (acc >= r) { pick = i; break; }
                    }
                    int32_t chosen = ids[order[pick]];
                    out_tokens[s + 1] = chosen;
                    if (out_q_prob) out_q_prob[s] = probs[pick];
                    if (out_conf)   out_conf[s]   = probs[pick];
                    if (out_q_ids && out_q_dist) {
                        for (int i = 0; i < DF_SEL_TOPK; ++i) {
                            out_q_ids[s][i]  = ids[order[i]];
                            out_q_dist[s][i] = probs[i];
                        }
                    }
                    pred = chosen;
                }
            }
        }
    }
};

} // namespace dflash2
