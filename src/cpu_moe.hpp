#pragma once

#include "gguf.hpp"
#include "quants.cuh"
#include <immintrin.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

// ============================================================================
// High-Performance AVX2 + AVX-VNNI + F16C Persistent Spin-Wait CPU MoE Pool
// ============================================================================
// Quantizes activations x[B, K] into Q8_K (256 int8s + float d + 16 int16 bsums)
// ONCE per token, then decodes each weight block ONCE and multiplies across ALL
// m tokens hitting that expert using AVX2/VNNI integer dot products!
// Target on i9-13980HX DDR5 (~70 GB/s): ~35-55 us per expert (3-4x faster than PCIe 4.0 x8!).

namespace cpu_moe {

struct alignas(32) block_q8_K {
    float d;
    int8_t qs[256];
    int16_t bsums[16]; // sums of 16 consecutive qs values
};

static inline float fp16_to_f32_fast(uint16_t h) {
    return _cvtsh_ss(h);
}

static inline float silu_cpu(float x) {
    return x / (1.0f + expf(-x));
}

static inline void get_scale_min_k4_cpu(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// Fast AVX2 quantize_row_q8_K (K must be multiple of 256)
static inline void quantize_row_q8_K(const float* __restrict__ x, block_q8_K* __restrict__ y, int K) {
    int nb = K >> 8;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (int i = 0; i < nb; ++i) {
        const float* xb = x + (i << 8);
        __m256 vmax = _mm256_setzero_ps();
        for (int j = 0; j < 256; j += 8) {
            __m256 v = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + j));
            vmax = _mm256_max_ps(vmax, v);
        }
        // Horizontal max
        __m128 hi = _mm256_extractf128_ps(vmax, 1);
        __m128 lo = _mm256_castps256_ps128(vmax);
        __m128 m4 = _mm_max_ps(lo, hi);
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        float amax = _mm_cvtss_f32(m4);

        if (amax == 0.0f) {
            y[i].d = 0.0f;
            std::memset(y[i].qs, 0, 256);
            std::memset(y[i].bsums, 0, 32);
            continue;
        }
        float iscale = 127.0f / amax;
        y[i].d = amax / 127.0f;
        __m256 vscale = _mm256_set1_ps(iscale);

        for (int j = 0; j < 256; j += 16) {
            __m256 v0 = _mm256_mul_ps(_mm256_loadu_ps(xb + j),     vscale);
            __m256 v1 = _mm256_mul_ps(_mm256_loadu_ps(xb + j + 8), vscale);
            __m256i i0 = _mm256_cvtps_epi32(v0);
            __m256i i1 = _mm256_cvtps_epi32(v1);
            // Pack 16 int32 -> 16 int16 -> 16 int8
            __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
            __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
            __m128i b16 = _mm_packs_epi16(p0, p1);
            _mm_storeu_si128((__m128i*)(y[i].qs + j), b16);

            // Sum the 16 int16 values in p0 + p1
            __m128i s8 = _mm_add_epi16(p0, p1);
            s8 = _mm_add_epi16(s8, _mm_srli_si128(s8, 8));
            s8 = _mm_add_epi16(s8, _mm_srli_si128(s8, 4));
            s8 = _mm_add_epi16(s8, _mm_srli_si128(s8, 2));
            y[i].bsums[j >> 4] = (int16_t)_mm_extract_epi16(s8, 0);
        }
    }
}

static inline int32_t hsum_epi32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

// Signed int8 x signed int8 -> int32 dot product of 32 bytes using AVX2 + AVX-VNNI!
// Computes sum_{k=0..31} (int32)a[k] * (int32)b[k] into acc32.
static inline __m256i dp_s8_s8_32(__m256i a, __m256i b) {
    __m256i abs_a = _mm256_abs_epi8(a);
    __m256i sgn_b = _mm256_sign_epi8(b, a);
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), abs_a, sgn_b);
}

// Unsigned int8 (0..31) x signed int8 (-127..127) -> int32 dot product of 32 bytes using AVX-VNNI!
static inline __m256i dp_u8_s8_32(__m256i u, __m256i s) {
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, s);
}

// ============================================================================
// Multi-token (M = 1..4) AVX2/VNNI row dot products against Q8_K activations
// Decodes weight row ONCE and multiplies against all M tokens simultaneously!
// ============================================================================

template<int M>
static inline void dot_iq4_xs_q8k_multi(const uint8_t* __restrict__ row_ptr,
                                        const block_q8_K* const* __restrict__ xq,
                                        int K, float* __restrict__ out) {
    const auto* blocks = reinterpret_cast<const block_iq4_xs*>(row_ptr);
    int nb = K >> 8;
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)h_kvalues_iq4nl));
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    float acc[M];
    for (int t = 0; t < M; ++t) acc[t] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(&blocks[b + 1]), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(&blocks[b + 1]) + 64, _MM_HINT_T0);
        }
        const auto& blk = blocks[b];
        float d_w = fp16_to_f32_fast(blk.d);
        float d_prod[M];
        for (int t = 0; t < M; ++t) d_prod[t] = d_w * xq[t][b].d;

        __m256i sum_t[M];
        for (int t = 0; t < M; ++t) sum_t[t] = _mm256_setzero_si256();

        for (int ib = 0; ib < 8; ++ib) {
            int ls = ((blk.scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F) | (((blk.scales_h >> (2 * ib)) & 3) << 4);
            int32_t dl = ls - 32;
            __m256i vdl = _mm256_set1_epi32(dl);

            // Decode 32 IQ4_XS weights into ONE YMM register (low 16 bytes = low nibbles, high 16 bytes = high nibbles)
            __m128i qbytes = _mm_loadu_si128((const __m128i*)(blk.qs + ib * 16));
            __m128i lo_nib = _mm_and_si128(qbytes, mask_lo);
            __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(qbytes, 4), mask_lo);
            __m256i nibs   = _mm256_set_m128i(hi_nib, lo_nib);
            __m256i w32    = _mm256_shuffle_epi8(lut, nibs); // 32 signed int8 weights!

            __m256i abs_w  = _mm256_abs_epi8(w32);
            for (int t = 0; t < M; ++t) {
                __m256i x32 = _mm256_loadu_si256((const __m256i*)(xq[t][b].qs + ib * 32));
                __m256i sx  = _mm256_sign_epi8(x32, w32);
                __m256i dp  = _mm256_dpbusd_epi32(_mm256_setzero_si256(), abs_w, sx);
                sum_t[t] = _mm256_add_epi32(sum_t[t], _mm256_mullo_epi32(dp, vdl));
            }
        }
        for (int t = 0; t < M; ++t) {
            acc[t] += d_prod[t] * (float)hsum_epi32_avx2(sum_t[t]);
        }
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

template<int M>
static inline void dot_q4_k_q8k_multi(const uint8_t* __restrict__ row_ptr,
                                      const block_q8_K* const* __restrict__ xq,
                                      int K, float* __restrict__ out) {
    const auto* blocks = reinterpret_cast<const block_q4_K*>(row_ptr);
    int nb = K >> 8;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);

    float acc[M];
    for (int t = 0; t < M; ++t) acc[t] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(&blocks[b + 1]), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(&blocks[b + 1]) + 64, _MM_HINT_T0);
        }
        const auto& blk = blocks[b];
        float d_w = fp16_to_f32_fast(blk.d);
        float dmin_w = fp16_to_f32_fast(blk.dmin);

        uint8_t sc[8], mn[8];
        for (int j = 0; j < 8; ++j) get_scale_min_k4_cpu(j, blk.scales, sc[j], mn[j]);

        __m256i sum_pos[M];
        int32_t sum_min[M];
        for (int t = 0; t < M; ++t) {
            sum_pos[t] = _mm256_setzero_si256();
            int32_t ms = 0;
            const int16_t* bs = xq[t][b].bsums;
            for (int j = 0; j < 8; ++j) ms += (int32_t)mn[j] * ((int32_t)bs[2 * j] + (int32_t)bs[2 * j + 1]);
            sum_min[t] = ms;
        }

        for (int g = 0; g < 4; ++g) {
            __m256i qbytes = _mm256_loadu_si256((const __m256i*)(blk.qs + g * 32));
            __m256i q1 = _mm256_and_si256(qbytes, mask_lo);
            __m256i q2 = _mm256_and_si256(_mm256_srli_epi16(qbytes, 4), mask_lo);
            __m256i vsc1 = _mm256_set1_epi32(sc[2 * g]);
            __m256i vsc2 = _mm256_set1_epi32(sc[2 * g + 1]);

            for (int t = 0; t < M; ++t) {
                const int8_t* xg = xq[t][b].qs + g * 64;
                __m256i dp1 = dp_u8_s8_32(q1, _mm256_loadu_si256((const __m256i*)(xg)));
                __m256i dp2 = dp_u8_s8_32(q2, _mm256_loadu_si256((const __m256i*)(xg + 32)));
                sum_pos[t] = _mm256_add_epi32(sum_pos[t], _mm256_mullo_epi32(dp1, vsc1));
                sum_pos[t] = _mm256_add_epi32(sum_pos[t], _mm256_mullo_epi32(dp2, vsc2));
            }
        }

        for (int t = 0; t < M; ++t) {
            float dx = xq[t][b].d;
            acc[t] += dx * (d_w * (float)hsum_epi32_avx2(sum_pos[t]) - dmin_w * (float)sum_min[t]);
        }
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

template<int M>
static inline void dot_q5_k_q8k_multi(const uint8_t* __restrict__ row_ptr,
                                      const block_q8_K* const* __restrict__ xq,
                                      int K, float* __restrict__ out) {
    const auto* blocks = reinterpret_cast<const block_q5_K*>(row_ptr);
    int nb = K >> 8;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i sixteen = _mm256_set1_epi8(16);

    float acc[M];
    for (int t = 0; t < M; ++t) acc[t] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(&blocks[b + 1]), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(&blocks[b + 1]) + 64, _MM_HINT_T0);
        }
        const auto& blk = blocks[b];
        float d_w = fp16_to_f32_fast(blk.d);
        float dmin_w = fp16_to_f32_fast(blk.dmin);

        uint8_t sc[8], mn[8];
        for (int j = 0; j < 8; ++j) get_scale_min_k4_cpu(j, blk.scales, sc[j], mn[j]);

        __m256i sum_pos[M];
        int32_t sum_min[M];
        for (int t = 0; t < M; ++t) {
            sum_pos[t] = _mm256_setzero_si256();
            int32_t ms = 0;
            const int16_t* bs = xq[t][b].bsums;
            for (int j = 0; j < 8; ++j) ms += (int32_t)mn[j] * ((int32_t)bs[2 * j] + (int32_t)bs[2 * j + 1]);
            sum_min[t] = ms;
        }

        __m256i qh = _mm256_loadu_si256((const __m256i*)blk.qh);
        for (int g = 0; g < 4; ++g) {
            __m256i qbytes = _mm256_loadu_si256((const __m256i*)(blk.qs + g * 32));
            __m256i bit1 = _mm256_set1_epi8((char)(1u << (2 * g)));
            __m256i bit2 = _mm256_set1_epi8((char)(1u << (2 * g + 1)));
            __m256i h1 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, bit1), zero), sixteen);
            __m256i h2 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, bit2), zero), sixteen);

            __m256i q1 = _mm256_or_si256(_mm256_and_si256(qbytes, mask_lo), h1);
            __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qbytes, 4), mask_lo), h2);
            __m256i vsc1 = _mm256_set1_epi32(sc[2 * g]);
            __m256i vsc2 = _mm256_set1_epi32(sc[2 * g + 1]);

            for (int t = 0; t < M; ++t) {
                const int8_t* xg = xq[t][b].qs + g * 64;
                __m256i dp1 = dp_u8_s8_32(q1, _mm256_loadu_si256((const __m256i*)(xg)));
                __m256i dp2 = dp_u8_s8_32(q2, _mm256_loadu_si256((const __m256i*)(xg + 32)));
                sum_pos[t] = _mm256_add_epi32(sum_pos[t], _mm256_mullo_epi32(dp1, vsc1));
                sum_pos[t] = _mm256_add_epi32(sum_pos[t], _mm256_mullo_epi32(dp2, vsc2));
            }
        }

        for (int t = 0; t < M; ++t) {
            float dx = xq[t][b].d;
            acc[t] += dx * (d_w * (float)hsum_epi32_avx2(sum_pos[t]) - dmin_w * (float)sum_min[t]);
        }
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

template<int M>
static inline void dot_dispatch_multi(const uint8_t* row_ptr, GGMLType type,
                                      const block_q8_K* const* xq, int K, float* out) {
    switch (type) {
        case GGMLType::IQ4_XS: dot_iq4_xs_q8k_multi<M>(row_ptr, xq, K, out); break;
        case GGMLType::Q4_K:   dot_q4_k_q8k_multi<M>(row_ptr, xq, K, out); break;
        case GGMLType::Q5_K:   dot_q5_k_q8k_multi<M>(row_ptr, xq, K, out); break;
        default: for (int t = 0; t < M; ++t) out[t] = 0.0f; break;
    }
}

// ============================================================================
// Persistent Spin-Wait Worker Pool (16 workers, <1 us wakeup latency!)
// ============================================================================

struct MissJob {
    const uint8_t* h_gate;
    const uint8_t* h_up;
    const uint8_t* h_down;
    GGMLType gate_type, up_type, down_type;
    int m;              // 1..8 tokens hitting this expert
    int tok_ids[8];     // which slot in [0..B-1]
    float weights[8];
};

class CPUMoEPool {
public:
    int n_workers = 16;
    std::vector<std::thread> threads;
    std::atomic<bool> stop_flag{false};

    // Barrierless generation-counter dispatch + dynamic work-stealing cursor (balances P-cores vs E-cores!)
    std::atomic<uint64_t> job_gen{0};
    std::atomic<int> done_count{0};
    std::atomic<int> work_cursor{0};

    // Shared batch parameters
    const MissJob* cur_jobs = nullptr;
    int cur_n_jobs = 0;
    int cur_B = 1;
    int cur_D = 2048;
    int cur_F = 512;
    int cur_phase = 0; // 0 = gate+up+swiglu, 1 = down

    // Pre-quantized activations (max B=8, D=2048 -> 8 Q8_K blocks each)
    block_q8_K x_q8k[8][8];
    // Intermediate activations per job (up to 64 miss jobs x 8 tokens x 512 floats)
    float job_act[64][8][512];
    block_q8_K job_act_q8k[64][8][2]; // 512 / 256 = 2 blocks
    // Per-worker private output accumulator (eliminates false sharing / atomics!)
    float* worker_out = nullptr; // [n_workers, 8, 2048]

    void init(int workers = 16) {
        n_workers = workers;
        worker_out = (float*)aligned_alloc(64, (size_t)n_workers * 8 * 2048 * sizeof(float));
        std::memset(worker_out, 0, (size_t)n_workers * 8 * 2048 * sizeof(float));
        threads.reserve(n_workers - 1);
        for (int w = 1; w < n_workers; ++w) {
            threads.emplace_back([this, w]() { worker_loop(w); });
        }
    }

    ~CPUMoEPool() {
        stop_flag.store(true, std::memory_order_release);
        job_gen.fetch_add(1, std::memory_order_acq_rel);
        for (auto& t : threads) if (t.joinable()) t.join();
        if (worker_out) free(worker_out);
    }

    // Run ALL miss experts in `jobs[0..n_jobs-1]` across persistent spin-wait workers and write to y_out[B, D]
    void run_misses(const MissJob* jobs, int n_jobs, const float* x_in, float* y_out, int B, int D, int F) {
        if (n_jobs <= 0) return;
        cur_jobs = jobs;
        cur_n_jobs = n_jobs;
        cur_B = B;
        cur_D = D;
        cur_F = F;

        // Quantize B input vectors to Q8_K once (~1 us!)
        for (int b = 0; b < B; ++b) {
            quantize_row_q8_K(x_in + (size_t)b * D, x_q8k[b], D);
        }

        // Phase 0: Gate + Up + SwiGLU (parallel across all n_jobs * F rows!)
        dispatch_phase(0);

        // Quantize job_act -> Q8_K
        for (int j = 0; j < n_jobs; ++j) {
            for (int r = 0; r < jobs[j].m; ++r) {
                quantize_row_q8_K(job_act[j][r], job_act_q8k[j][r], F);
            }
        }

        // Phase 1: Down projection (parallel across D rows -> each worker owns disjoint rows [d0, d1) -> ZERO contention!)
        std::memset(y_out, 0, (size_t)B * D * sizeof(float));
        cur_y_out = y_out;
        dispatch_phase(1);
    }

private:
    float* cur_y_out = nullptr;

    void dispatch_phase(int phase) {
        cur_phase = phase;
        work_cursor.store(0, std::memory_order_relaxed);
        done_count.store(0, std::memory_order_relaxed);
        job_gen.fetch_add(1, std::memory_order_release);

        // Main thread acts as worker 0!
        execute_worker(0);

        // Spin-wait until all workers finish
        while (done_count.load(std::memory_order_acquire) < n_workers - 1) {
            _mm_pause();
        }
    }

    void worker_loop(int wid) {
        uint64_t seen = 0;
        while (true) {
            uint64_t g = job_gen.load(std::memory_order_acquire);
            int spins = 0;
            while (g == seen) {
                if (spins < 4000000) { _mm_pause(); spins++; }
                else if (spins < 4020000) { std::this_thread::yield(); spins++; }
                else { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
                g = job_gen.load(std::memory_order_acquire);
            }
            if (stop_flag.load(std::memory_order_acquire)) return;
            seen = g;
            execute_worker(wid);
            done_count.fetch_add(1, std::memory_order_release);
        }
    }

    void execute_worker(int /*wid*/) {
        int D = cur_D;
        int F = cur_F;
        if (cur_phase == 0) {
            // Dynamic work-stealing across (n_jobs * F) rows in 16-row chunks (P-cores pull ~2x more than E-cores!)
            int total_rows = cur_n_jobs * F;
            while (true) {
                int r0 = work_cursor.fetch_add(16, std::memory_order_relaxed);
                if (r0 >= total_rows) break;
                int r1 = (r0 + 16 < total_rows) ? (r0 + 16) : total_rows;
                for (int idx = r0; idx < r1; ++idx) {
                    int j = idx / F;
                    int row = idx % F;
                    const auto& job = cur_jobs[j];
                    size_t g_rb = ggml_row_bytes(job.gate_type, D);
                    size_t u_rb = ggml_row_bytes(job.up_type, D);

                    const block_q8_K* xptrs[8];
                    for (int r = 0; r < job.m; ++r) xptrs[r] = x_q8k[job.tok_ids[r]];

                    float g_out[8], u_out[8];
                    auto run_gu = [&](int off, int cnt) {
                        if (cnt == 1) {
                            dot_dispatch_multi<1>(job.h_gate + (size_t)row * g_rb, job.gate_type, xptrs + off, D, g_out + off);
                            dot_dispatch_multi<1>(job.h_up   + (size_t)row * u_rb, job.up_type,   xptrs + off, D, u_out + off);
                        } else if (cnt == 2) {
                            dot_dispatch_multi<2>(job.h_gate + (size_t)row * g_rb, job.gate_type, xptrs + off, D, g_out + off);
                            dot_dispatch_multi<2>(job.h_up   + (size_t)row * u_rb, job.up_type,   xptrs + off, D, u_out + off);
                        } else if (cnt == 3) {
                            dot_dispatch_multi<3>(job.h_gate + (size_t)row * g_rb, job.gate_type, xptrs + off, D, g_out + off);
                            dot_dispatch_multi<3>(job.h_up   + (size_t)row * u_rb, job.up_type,   xptrs + off, D, u_out + off);
                        } else {
                            dot_dispatch_multi<4>(job.h_gate + (size_t)row * g_rb, job.gate_type, xptrs + off, D, g_out + off);
                            dot_dispatch_multi<4>(job.h_up   + (size_t)row * u_rb, job.up_type,   xptrs + off, D, u_out + off);
                        }
                    };
                    if (job.m <= 4) { run_gu(0, job.m); }
                    else            { run_gu(0, 4); run_gu(4, job.m - 4); }
                    for (int r = 0; r < job.m; ++r) {
                        job_act[j][r][row] = silu_cpu(g_out[r]) * u_out[r];
                    }
                }
            }
        } else {
            // Dynamic work-stealing across output dim D in 32-column chunks (128B aligned -> ZERO false sharing!)
            while (true) {
                int d0 = work_cursor.fetch_add(32, std::memory_order_relaxed);
                if (d0 >= D) break;
                int d1 = (d0 + 32 < D) ? (d0 + 32) : D;
                for (int j = 0; j < cur_n_jobs; ++j) {
                    const auto& job = cur_jobs[j];
                    size_t d_rb = ggml_row_bytes(job.down_type, F);
                    const block_q8_K* aptrs[8];
                    for (int r = 0; r < job.m; ++r) aptrs[r] = job_act_q8k[j][r];

                    for (int d = d0; d < d1; ++d) {
                        float v[8];
                        auto run_dn = [&](int off, int cnt) {
                            if (cnt == 1)      dot_dispatch_multi<1>(job.h_down + (size_t)d * d_rb, job.down_type, aptrs + off, F, v + off);
                            else if (cnt == 2) dot_dispatch_multi<2>(job.h_down + (size_t)d * d_rb, job.down_type, aptrs + off, F, v + off);
                            else if (cnt == 3) dot_dispatch_multi<3>(job.h_down + (size_t)d * d_rb, job.down_type, aptrs + off, F, v + off);
                            else               dot_dispatch_multi<4>(job.h_down + (size_t)d * d_rb, job.down_type, aptrs + off, F, v + off);
                        };
                        if (job.m <= 4) { run_dn(0, job.m); }
                        else            { run_dn(0, 4); run_dn(4, job.m - 4); }

                        for (int r = 0; r < job.m; ++r) {
                            cur_y_out[(size_t)job.tok_ids[r] * D + d] += job.weights[r] * v[r];
                        }
                    }
                }
            }
        }
    }
};

struct PrefillColdJob {
    const uint8_t* h_gate;
    const uint8_t* h_up;
    const uint8_t* h_down;
    GGMLType gate_type, up_type, down_type;
    const int* tok_ids;
    const float* weights;
    int m;
};

// Reusable scratch for zero-allocation, zero-page-fault Hybrid CPU/GPU prefill!
struct PrefillCPUScratch {
    std::vector<uint8_t>    touched;
    std::vector<int>        touched_list;
    std::vector<int>        job_m_off;
    std::vector<block_q8_K> x_q8k;
    std::vector<float>      act_f32;
    std::vector<block_q8_K> act_q8k;
    std::vector<float>      y_f32;
};

// Parallel 24-core AVX-VNNI + F16C CPU offload for cold small-m experts during Prefill!
// Uses reusable scratch (ZERO per-layer mmap/page-faults!) and zeros only touched tokens!
static inline void run_prefill_cold_experts(
    const PrefillColdJob* jobs, int n_jobs,
    const uint16_t* h_x_f16, // [N, D] FP16
    uint16_t* h_y_f16,       // [N, D] FP16 output
    int N, int D, int F,
    PrefillCPUScratch& sc)
{
    if (n_jobs <= 0) return;
    if ((int)sc.touched.size() < N) sc.touched.resize(N, 0);
    else std::memset(sc.touched.data(), 0, N);
    sc.touched_list.clear();
    sc.job_m_off.resize(n_jobs + 1);

    int total_m_all = 0;
    for (int j = 0; j < n_jobs; ++j) {
        sc.job_m_off[j] = total_m_all;
        total_m_all += jobs[j].m;
        for (int r = 0; r < jobs[j].m; ++r) {
            int t = jobs[j].tok_ids[r];
            if (!sc.touched[t]) { sc.touched[t] = 1; sc.touched_list.push_back(t); }
        }
    }
    sc.job_m_off[n_jobs] = total_m_all;

    int nb_d = D >> 8;
    int nb_f = F >> 8;
    if (sc.x_q8k.size()   < (size_t)N * nb_d)           sc.x_q8k.resize((size_t)N * nb_d);
    if (sc.act_f32.size() < (size_t)total_m_all * F)    sc.act_f32.resize((size_t)total_m_all * F);
    if (sc.act_q8k.size() < (size_t)total_m_all * nb_f) sc.act_q8k.resize((size_t)total_m_all * nb_f);
    if (sc.y_f32.size()   < (size_t)N * D)              sc.y_f32.resize((size_t)N * D);

    // Phase 0a: F16C -> F32 -> Q8_K for touched tokens + zero only touched y_f32 rows (ZERO full-array memset!)
    int n_touched = (int)sc.touched_list.size();
    #pragma omp parallel for schedule(static)
    for (int ti = 0; ti < n_touched; ++ti) {
        int t = sc.touched_list[ti];
        alignas(32) float tmp[2048];
        const uint16_t* src = h_x_f16 + (size_t)t * D;
        for (int i = 0; i < D; i += 8) {
            __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            _mm256_store_ps(tmp + i, _mm256_cvtph_ps(h8));
        }
        quantize_row_q8_K(tmp, sc.x_q8k.data() + (size_t)t * nb_d, D);
        std::memset(sc.y_f32.data() + (size_t)t * D, 0, (size_t)D * sizeof(float));
    }

    // Phase 0b: Gate + Up + SwiGLU across all (n_jobs * F) rows
    int total_gu_rows = n_jobs * F;
    #pragma omp parallel for schedule(dynamic, 16)
    for (int idx = 0; idx < total_gu_rows; ++idx) {
        int j = idx / F;
        int row = idx % F;
        const auto& job = jobs[j];
        size_t g_rb = ggml_row_bytes(job.gate_type, D);
        size_t u_rb = ggml_row_bytes(job.up_type, D);
        const uint8_t* gp = job.h_gate + (size_t)row * g_rb;
        const uint8_t* up = job.h_up   + (size_t)row * u_rb;
        int moff = sc.job_m_off[j];
        for (int r0 = 0; r0 < job.m; r0 += 4) {
            int cnt = (r0 + 4 <= job.m) ? 4 : (job.m - r0);
            const block_q8_K* xptrs[4];
            for (int c = 0; c < cnt; ++c) xptrs[c] = sc.x_q8k.data() + (size_t)job.tok_ids[r0 + c] * nb_d;
            float gv[4], uv[4];
            if (cnt == 1)      { dot_dispatch_multi<1>(gp, job.gate_type, xptrs, D, gv); dot_dispatch_multi<1>(up, job.up_type, xptrs, D, uv); }
            else if (cnt == 2) { dot_dispatch_multi<2>(gp, job.gate_type, xptrs, D, gv); dot_dispatch_multi<2>(up, job.up_type, xptrs, D, uv); }
            else if (cnt == 3) { dot_dispatch_multi<3>(gp, job.gate_type, xptrs, D, gv); dot_dispatch_multi<3>(up, job.up_type, xptrs, D, uv); }
            else               { dot_dispatch_multi<4>(gp, job.gate_type, xptrs, D, gv); dot_dispatch_multi<4>(up, job.up_type, xptrs, D, uv); }
            for (int c = 0; c < cnt; ++c) {
                sc.act_f32[(size_t)(moff + r0 + c) * F + row] = silu_cpu(gv[c]) * uv[c];
            }
        }
    }

    // Phase 0c: Quantize activations -> Q8_K
    #pragma omp parallel for schedule(static)
    for (int a = 0; a < total_m_all; ++a) {
        quantize_row_q8_K(sc.act_f32.data() + (size_t)a * F, sc.act_q8k.data() + (size_t)a * nb_f, F);
    }

    // Phase 1: Down projection parallelized over disjoint 32-col chunks of D (ZERO atomics/contention!)
    // Zero untouched rows in h_y_f16 in parallel
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < N; ++t) {
        if (!sc.touched[t]) std::memset(h_y_f16 + (size_t)t * D, 0, (size_t)D * sizeof(uint16_t));
    }
    #pragma omp parallel for schedule(dynamic, 1)
    for (int d0 = 0; d0 < D; d0 += 32) {
        int d1 = (d0 + 32 < D) ? (d0 + 32) : D;
        for (int j = 0; j < n_jobs; ++j) {
            const auto& job = jobs[j];
            size_t d_rb = ggml_row_bytes(job.down_type, F);
            int moff = sc.job_m_off[j];
            for (int d = d0; d < d1; ++d) {
                const uint8_t* dp = job.h_down + (size_t)d * d_rb;
                for (int r0 = 0; r0 < job.m; r0 += 4) {
                    int cnt = (r0 + 4 <= job.m) ? 4 : (job.m - r0);
                    const block_q8_K* aptrs[4];
                    for (int c = 0; c < cnt; ++c) aptrs[c] = sc.act_q8k.data() + (size_t)(moff + r0 + c) * nb_f;
                    float v[4];
                    if (cnt == 1)      dot_dispatch_multi<1>(dp, job.down_type, aptrs, F, v);
                    else if (cnt == 2) dot_dispatch_multi<2>(dp, job.down_type, aptrs, F, v);
                    else if (cnt == 3) dot_dispatch_multi<3>(dp, job.down_type, aptrs, F, v);
                    else               dot_dispatch_multi<4>(dp, job.down_type, aptrs, F, v);
                    for (int c = 0; c < cnt; ++c) {
                        sc.y_f32[(size_t)job.tok_ids[r0 + c] * D + d] += job.weights[r0 + c] * v[c];
                    }
                }
            }
        }
        // Convert [d0..d1) of touched tokens to FP16 via F16C
        for (int ti = 0; ti < n_touched; ++ti) {
            int t = sc.touched_list[ti];
            const float* src = sc.y_f32.data() + (size_t)t * D + d0;
            uint16_t* dst    = h_y_f16 + (size_t)t * D + d0;
            for (int d = 0; d < d1 - d0; d += 8) {
                __m256 vf = _mm256_loadu_ps(src + d);
                __m128i vh = _mm256_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + d), vh);
            }
        }
    }
}

} // namespace cpu_moe
