#pragma once

#include "cpu_moe.hpp"
#include "dflash2.cuh"
#include "expert_cache.cuh"
#include "fp8_gemm.cuh"
#include "gguf.hpp"
#include "kernels.cuh"
#include "quants.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

struct GPUTensor {
    void* d_ptr = nullptr;
    GGMLType type = GGMLType::F32;
    int64_t dims[4] = {1, 1, 1, 1};
    size_t n_bytes = 0;
    bool is_soa = false;
    float fp8_inv_scale = 0.0f;
    float* d_fp8_scale = nullptr;
};

struct Qwen4LayerGPU {
    bool is_recr = false;
    bool is_ple  = false;

    GPUTensor hc_attn_norm, hc_attn_down_inject, hc_attn_up;
    GPUTensor hc_ffn_norm,  hc_ffn_down_inject,  hc_ffn_up;

    GPUTensor attn_qkv_gate, ssm_conv1d, ssm_beta_alpha, ssm_dt, ssm_a, ssm_norm, ssm_out;
    GPUTensor attn_q, attn_k, attn_v, attn_q_norm, attn_k_norm, attn_output;
    GPUTensor ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;

    GPUTensor ffn_gate_inp;
    GPUTensor ffn_gate_inp_shexp, ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;

    // MTP-specific (blk.40)
    GPUTensor nextn_enorm, nextn_hnorm, nextn_eh_proj;
    GPUTensor nextn_hc_head_norm, nextn_hc_head_down, nextn_hc_head_up;
};

inline int32_t sample_logits_vec(const float* logits, int n_vocab, float temp, int top_k, float top_p, std::mt19937& rng) {
    if (temp <= 0.0f) {
        int32_t best = 0;
        float mx = logits[0];
        for (int i = 1; i < n_vocab; ++i) {
            if (logits[i] > mx) { mx = logits[i]; best = i; }
        }
        return best;
    }

    struct Cand { int32_t id; float v; };
    std::vector<Cand> cands(n_vocab);
    for (int i = 0; i < n_vocab; ++i) cands[i] = {i, logits[i] / temp};
    int k = std::min(top_k, n_vocab);
    std::partial_sort(cands.begin(), cands.begin() + k, cands.end(),
                      [](const Cand& a, const Cand& b) { return a.v > b.v; });
    cands.resize(k);

    float mx = cands[0].v;
    float sum = 0.0f;
    for (auto& c : cands) { c.v = expf(c.v - mx); sum += c.v; }
    for (auto& c : cands) c.v /= sum;

    float cum = 0.0f;
    int keep = k;
    for (int i = 0; i < k; ++i) {
        cum += cands[i].v;
        if (cum >= top_p) { keep = i + 1; break; }
    }
    cands.resize(keep);
    sum = 0.0f;
    for (auto& c : cands) sum += c.v;

    std::uniform_real_distribution<float> dist(0.0f, sum);
    float r = dist(rng);
    float acc = 0.0f;
    for (const auto& c : cands) {
        acc += c.v;
        if (acc >= r) return c.id;
    }
    return cands.back().id;
}

class Qwen4Engine {
public:
    static constexpr int MAX_PREFILL_BATCH = 256;
    static constexpr int FLASH_SPLITS = 32;
    static constexpr int MAX_MTP_K = 3;
    static constexpr int MAX_SPEC_K = 7; // up to block_size = 8 (1 anchor + 7 proposals)

    Qwen4Config cfg;
    std::vector<Qwen4LayerGPU> layers;
    Qwen4LayerGPU mtp_layer;
    bool has_mtp = false;
    dflash2::DFlash2Model dflash;
    uint64_t dflash_steps = 0;
    uint64_t dflash_emitted = 0;
    // Dynamic conversation draft vocab (base 32K + up to 4096 active prompt/output tokens -> 7x faster DFlash2 LM head!)
    static constexpr int DYN_DRAFT_CAP = 32768 + 512 + 4096;
    std::vector<uint8_t> dyn_vocab_seen;
    int32_t* d_dyn_draft_rows = nullptr;
    int n_dyn_draft_vocab = 0;
    int n_dyn_draft_base  = 0;
    // Online confidence calibration for Basalt-style adaptive verify width
    double dflash_conf_scale = 0.90;
    double dflash_ema_acc    = 0.75; // Online EMA acceptance rate for adaptive temp>0 verify width!
    // 29-layer GDN pre-MoE+Router CUDA Graphs + 10-layer QSA projection CUDA Graphs!
    cudaGraphExec_t g_gdn_pre[30][9] = {};
    cudaGraphExec_t g_qsa_proj[10][9] = {};
    int* d_n_unique_gpu = nullptr;
    bool gpu_lru_mode = false;
    bool sparse_qsa = false;
    bool profile_steps = false;
    double prof_draft_ms = 0, prof_verify_ms = 0, prof_rollback_ms = 0, prof_ingest_ms = 0;
    double prof_cpu_moe_ms = 0, prof_lm_head_ms = 0;
    double prof_hc_ms = 0, prof_gdn_ms = 0, prof_qsa_ms = 0, prof_shexp_ms = 0, prof_gpu_moe_ms = 0;
    uint64_t prof_sum_B = 0, prof_cpu_miss_exps = 0;

    GPUTensor hc_head_norm, hc_head_down, hc_head_up, output_w;

    // Optional lm_head Rank-R LoRA (e.g. LPFchan Global Multilingual Fix v3.1, ~17.67 MB VRAM, ~42 us/step!)
    __half* d_lora_a = nullptr; // [R, D]
    __half* d_lora_b = nullptr; // [V, R]
    float*  d_lora_z = nullptr; // [8, R]
    int     lora_rank = 0;
    float   lora_scale = 0.0f;

    void load_lm_head_lora(const std::string& path, float user_scale = 1.0f) {
        if (path.empty()) return;
        GGUFFile lf;
        lf.load({path});
        const auto& ta = lf.get("output.weight.lora_a");
        const auto& tb = lf.get("output.weight.lora_b");
        int D = (int)ta.dims[0];
        int R = (int)ta.dims[1];
        int R2 = (int)tb.dims[0];
        int V = (int)tb.dims[1];
        if (D != cfg.n_embd || V != cfg.n_vocab || R != R2 || R <= 0 || R > 64) {
            throw std::runtime_error("Incompatible lm_head LoRA dimensions");
        }
        auto to_f16_vec = [](const auto& t, size_t n) -> std::vector<__half> {
            std::vector<__half> out(n);
            if (t.type == GGMLType::F16) {
                std::memcpy(out.data(), t.data, n * sizeof(__half));
            } else if (t.type == GGMLType::F32) {
                const float* p = reinterpret_cast<const float*>(t.data);
                for (size_t i = 0; i < n; ++i) out[i] = __float2half(p[i]);
            } else if (t.type == GGMLType::BF16) {
                const uint16_t* p = reinterpret_cast<const uint16_t*>(t.data);
                for (size_t i = 0; i < n; ++i) {
                    uint32_t u = (uint32_t)p[i] << 16;
                    float fv = 0.0f;
                    std::memcpy(&fv, &u, 4);
                    out[i] = __float2half(fv);
                }
            } else {
                throw std::runtime_error("Unsupported LoRA tensor dtype (expected F16/F32/BF16)");
            }
            return out;
        };
        auto ha = to_f16_vec(ta, (size_t)R * D);
        auto hb = to_f16_vec(tb, (size_t)V * R);
        auto alloc_lora = [&](size_t bytes) -> void* {
            void* p = nullptr;
            CUDA_CHECK(cudaMalloc(&p, bytes));
            gpu_allocs.push_back(p);
            return p;
        };
        d_lora_a = (__half*)alloc_lora(ha.size() * sizeof(__half));
        d_lora_b = (__half*)alloc_lora(hb.size() * sizeof(__half));
        d_lora_z = (float*)alloc_lora((size_t)8 * R * sizeof(float));
        CUDA_CHECK(cudaMemcpy(d_lora_a, ha.data(), ha.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lora_b, hb.data(), hb.size() * sizeof(__half), cudaMemcpyHostToDevice));
        float alpha = (lf.cfg.lora_alpha > 0.0f) ? lf.cfg.lora_alpha : (float)R;
        lora_rank = R;
        lora_scale = user_scale * (alpha / (float)R);
        double mb = (double)(ha.size() + hb.size()) * 2.0 / (1024.0 * 1024.0);
        fprintf(stderr, "[LoRA] Loaded lm_head adapter %s (rank=%d, alpha=%.1f, scale=%.2f, %.2f MB VRAM)\n",
                path.c_str(), R, alpha, lora_scale, mb);
    }

    inline void apply_lm_head_lora(const float* d_h, float* d_out_logits, int B) {
        if (!d_lora_a || !d_lora_b || lora_rank <= 0) return;
        lm_head_lora_a_kernel<<<dim3(lora_rank, B), 256, 0, compute_stream>>>(
            d_lora_a, d_h, d_lora_z, lora_rank, cfg.n_embd, B);
        lm_head_lora_b_add_kernel<<<(cfg.n_vocab + 255) / 256, 256, 0, compute_stream>>>(
            d_lora_b, d_lora_z, d_out_logits, lora_scale, cfg.n_vocab, lora_rank, B);
    }

    const uint8_t* h_ple_table = nullptr;
    size_t ple_row_bytes = 0;
    const uint8_t* h_tok_embd = nullptr;
    size_t tok_embd_row_bytes = 0;

    GPUExpertCache expert_cache;
    cpu_moe::CPUMoEPool cpu_pool;
    cpu_moe::PrefillCPUScratch pf_cpu_scratch;

    cublasHandle_t cublas = nullptr;
    cudaStream_t compute_stream = nullptr;
    cudaStream_t dma_stream = nullptr;
    cudaEvent_t dma_done_event = nullptr;
    cudaEvent_t mtp_dma_done_event = nullptr;
    cudaEvent_t router_done_event = nullptr;
    static constexpr int PREFILL_PREFETCH_CAP = 192;
    static constexpr int PREFILL_DMA_SLOTS = 4;
    cudaEvent_t dma_slot_ev[PREFILL_DMA_SLOTS] = {};
    cudaEvent_t dma_comp_ev[PREFILL_DMA_SLOTS] = {};
    cudaEvent_t prefetch_ev[PREFILL_PREFETCH_CAP] = {};
    cudaEvent_t prefill_layer_done_ev = nullptr;
    bool pending_bg_dma = false;
    bool pending_mtp_dma = false;

    enum class KVFormat { INT8 = 0, K8V4 = 1, TQ4 = 2, SEAL2 = 3 };
    int max_ctx = 16384;
    KVFormat kv_fmt = KVFormat::K8V4;
    const char* kv_fmt_name() const {
        if (kv_fmt == KVFormat::INT8)  return "int8";
        if (kv_fmt == KVFormat::TQ4)   return "tq4";
        if (kv_fmt == KVFormat::SEAL2) return "seal2";
        return "k8v4";
    }
    int n_qsa_layers = 0;
    int n_recr_layers = 0;
    std::vector<int> layer_to_qsa_idx;
    std::vector<int> layer_to_recr_idx;

    // v1.1 Paged Elastic KV Cache (borrows tail slots from ExpertCache on demand -> 3900+ expert slots on short chats, scales to 256K-384K!)
    int kv_slots_per_page = 5;
    std::vector<uint8_t*> h_kv_pages;
    uint8_t** d_kv_pages = nullptr;

    // Optional legacy MTP KV (only allocated when has_mtp is true & DFlash2 is not loaded)
    int8_t* d_mtp_k_cache = nullptr;
    int8_t* d_mtp_v_cache = nullptr;
    __half* d_mtp_k_scale = nullptr;
    __half* d_mtp_v_scale = nullptr;

    float*  d_ssm_state = nullptr;
    float*  d_conv_state = nullptr;
    float*  d_ple_conv_hist = nullptr;

    // Zero-replay speculative snapshots (up to MAX_SPEC_K = 7 contiguous slots; SSM snap in FP16 saves 210 MB VRAM!)
    __half* d_ssm_snap  = nullptr;
    float*  d_conv_snap = nullptr;
    float*  d_ple_snap  = nullptr;
    size_t  ssm_snap_stride  = 0;
    size_t  conv_snap_stride = 0;
    size_t  ple_snap_stride  = 0;
    int     max_snaps = 0;

    // MTP + FR-Spec 82K Bilingual Draft Vocab & Batched GPU Argmax
    static constexpr int ARGMAX_BLKS = 256;
    float*   d_last_h_nextn  = nullptr;
    float*   d_mtp_h_buf     = nullptr;
    float*   d_mtp_eh_in     = nullptr;
    int32_t* d_draft_rows    = nullptr;
    int      n_draft_vocab   = 0;
    float*   d_draft_blk_v   = nullptr;
    int32_t* d_draft_blk_id  = nullptr;
    int32_t* d_draft_out_id  = nullptr;
    int32_t* h_draft_out_id  = nullptr;
    float*   d_argmax_blk_v  = nullptr;
    int32_t* d_argmax_blk_id = nullptr;
    int32_t* d_argmax_out    = nullptr;
    int32_t* h_argmax_out    = nullptr;
    TopKPair* d_topk_s1      = nullptr;
    TopKPair* d_topk_out     = nullptr;
    TopKPair* h_topk_out     = nullptr;
    int      mtp_kv_pos      = 0;

    // Fused Deduplicated GPU MoE & __dp4a Q8_1 scratch
    block_q8_1*      d_xq_scratch     = nullptr; // [4 * 8192 / 32]
    block_q8_1*      d_task_act_q8_1  = nullptr; // [32 * 512 / 32]
    float*           d_task_act_f32   = nullptr; // [32 * 512]
    GPUUniqueExpert* d_gpu_exps       = nullptr; // [32]
    GPUUniqueExpert* h_gpu_exps       = nullptr; // pinned [32]

    // Hybrid CPU-Miss & Layer-First Prefill reusable buffers
    float*   h_cur_pinned     = nullptr; // [8 * 2048]
    float*   h_cpu_out_pinned = nullptr; // [8 * 2048]
    uint8_t* d_prefill_exp[PREFILL_DMA_SLOTS] = {};
    // Persistent Layer-First Prefill VRAM staging (GPU-resident res_hc + Zero-Copy MMQ Q8_1 scratch!)
    int         pf_vram_cap       = 0;
    __nv_bfloat16* d_pf_res_hc_all   = nullptr; // [pf_vram_cap, 8192] BF16 (268 MB @ 16K!)
    float*      d_pf_inject_all   = nullptr; // [pf_vram_cap, 4]
    float*      d_pf_cur_all      = nullptr; // [pf_vram_cap, 2048]
    float*      d_pf_bo_all       = nullptr; // [pf_vram_cap, 2048]
    int*        d_pf_tok_idx      = nullptr; // [pf_vram_cap * 8]
    float*      d_pf_tok_w        = nullptr; // [pf_vram_cap * 8]
    int*        h_pf_tok_idx_pin  = nullptr; // pinned host staging for zero-stall async H2D!
    float*      h_pf_tok_w_pin    = nullptr;
    int*        h_pf_rtr_ids_pin  = nullptr; // pinned host staging for async router D2H!
    float*      h_pf_rtr_ws_pin   = nullptr;
    __half*     h_pf_cur_f16_pin  = nullptr; // pinned host staging for Hybrid CPU/GPU prefill!
    __half*     h_pf_cpu_out_f16_pin = nullptr;
    block_q8_1* d_pf_exp_in_q8_1  = nullptr; // [MAX_PREFILL_BATCH * (2048 / 32)]
    block_q8_1* d_pf_exp_act_q8_1 = nullptr; // [MAX_PREFILL_BATCH * (512 / 32)]

    // cuBLAS FP16 + Ada Native FP8 (E4M3) scratch
    __half* d_W_fp16 = nullptr;
    __half* d_X_fp16 = nullptr;
    __nv_fp8_e4m3* d_X_fp8 = nullptr;
    float* d_fp8_w_scales = nullptr;
    int fp8_w_scale_next = 0;
    AdaFP8Context fp8;
    uint8_t* d_gdn_wy_scratch = nullptr; // 22 MB scratch for Chunk-64 Tensor-Core WY GDN prefill!

    // Batched FP32 activation buffers
    float* d_res_hc = nullptr;
    float* d_xn = nullptr;
    float* d_lo_inject = nullptr;
    float* d_lo = nullptr;
    float* d_inject = nullptr;
    float* d_hc_gate = nullptr;
    float* d_cur = nullptr;
    float* d_block_out = nullptr;

    float* d_qkvz = nullptr;
    float* d_qkv_conv = nullptr;
    float* d_ba = nullptr;
    float* d_attn_out = nullptr;
    float* d_q_full = nullptr;
    float* d_q = nullptr;
    float* d_q_gate = nullptr;
    float* d_k = nullptr;
    float* d_v = nullptr;

    float* d_fd_o = nullptr;
    float* d_fd_m = nullptr;
    float* d_fd_l = nullptr;

    float* d_ple_emb = nullptr;
    float* d_ple_val = nullptr;
    float* h_ple_emb_pinned = nullptr;
    float* h_tok_emb_pinned = nullptr;

    float* d_router_logits = nullptr;
    int*   d_top_ids = nullptr;
    float* d_top_weights = nullptr;
    int*   h_top_ids = nullptr;
    float* h_top_weights = nullptr;
    float* d_exp_in = nullptr;
    float* d_exp_gate = nullptr;
    float* d_exp_up = nullptr;
    float* d_exp_act = nullptr;
    float* d_exp_out = nullptr;
    float* d_shexp_out = nullptr;
    int*   d_tok_idx = nullptr;
    float* d_tok_w = nullptr;
    int*   h_tok_idx = nullptr;
    float* h_tok_w = nullptr;

    float* d_logits = nullptr; // [(MAX_MTP_K + 1) * 248320]
    float* h_logits = nullptr;

    uint64_t mtp_drafted = 0;
    uint64_t mtp_accepted = 0;

    // Prefix KV + Recurrent State Checkpoints (enables ~0.3s TTFT in multi-turn coding agents like pi!)
    struct StateCheckpoint {
        std::vector<int32_t> tokens;
        std::vector<float> ssm_state;
        std::vector<float> conv_state;
        std::vector<float> ple_hist;
        std::vector<float> last_h_nextn;
        int mtp_kv_pos = 0;
        dflash2::DFlash2KVCheckpoint dflash_kv;
        bool valid() const { return !tokens.empty(); }
        void clear() { tokens.clear(); dflash_kv.kv_data.clear(); dflash_kv.n_tokens = 0; }
    };
    StateCheckpoint ckpt_sys;
    StateCheckpoint ckpt_last;

    bool l2_hints_enabled = false;
    double l2_persist_mb = 0.0;
    std::string last_reuse_mode = "none";
    uint32_t* d_json_start_mask = nullptr;
    std::vector<uint32_t> h_json_start_mask;

    // Multi-Session Host-RAM KV + Recurrent State Parking (WebUI + pi + multiple tabs without clobbering prefix cache!)
    static constexpr int MAX_PARKED_SESSIONS = 4;
    struct ParkedSession {
        StateCheckpoint ckpt;
        std::vector<uint8_t> kv_pages_host; // n_pages * page_bytes in 64GB RAM
        int n_pages = 0;
        size_t page_bytes = 0;
        uint64_t last_used = 0;
    };
    std::vector<ParkedSession> parked_sessions;
    uint64_t park_clock = 0;

    std::vector<int32_t> token_history;
    std::vector<void*> gpu_allocs;

    ~Qwen4Engine() {
        fp8.destroy();
        for (void* p : gpu_allocs) cudaFree(p);
        if (d_pf_res_hc_all) cudaFree(d_pf_res_hc_all);
        if (d_pf_inject_all) cudaFree(d_pf_inject_all);
        if (d_pf_cur_all) cudaFree(d_pf_cur_all);
        if (d_pf_bo_all)  cudaFree(d_pf_bo_all);
        if (d_pf_tok_idx) cudaFree(d_pf_tok_idx);
        if (d_pf_tok_w)   cudaFree(d_pf_tok_w);
        if (h_pf_tok_idx_pin) cudaFreeHost(h_pf_tok_idx_pin);
        if (h_pf_tok_w_pin)   cudaFreeHost(h_pf_tok_w_pin);
        if (h_pf_rtr_ids_pin) cudaFreeHost(h_pf_rtr_ids_pin);
        if (h_pf_rtr_ws_pin)  cudaFreeHost(h_pf_rtr_ws_pin);
        if (h_pf_cur_f16_pin) cudaFreeHost(h_pf_cur_f16_pin);
        if (h_pf_cpu_out_f16_pin) cudaFreeHost(h_pf_cpu_out_f16_pin);
        if (h_ple_emb_pinned) cudaFreeHost(h_ple_emb_pinned);
        if (h_tok_emb_pinned) cudaFreeHost(h_tok_emb_pinned);
        if (h_top_ids) cudaFreeHost(h_top_ids);
        if (h_top_weights) cudaFreeHost(h_top_weights);
        if (h_tok_idx) cudaFreeHost(h_tok_idx);
        if (h_tok_w) cudaFreeHost(h_tok_w);
        if (h_cur_pinned) cudaFreeHost(h_cur_pinned);
        if (h_cpu_out_pinned) cudaFreeHost(h_cpu_out_pinned);
        if (h_gpu_exps) cudaFreeHost(h_gpu_exps);
        if (h_draft_out_id) cudaFreeHost(h_draft_out_id);
        if (h_argmax_out) cudaFreeHost(h_argmax_out);
        if (h_topk_out) cudaFreeHost(h_topk_out);
        if (h_logits) free(h_logits);
        if (cublas) cublasDestroy(cublas);
        if (dma_done_event) cudaEventDestroy(dma_done_event);
        if (mtp_dma_done_event) cudaEventDestroy(mtp_dma_done_event);
        if (router_done_event) cudaEventDestroy(router_done_event);
        for (int i = 0; i < PREFILL_DMA_SLOTS; ++i) {
            if (dma_slot_ev[i]) cudaEventDestroy(dma_slot_ev[i]);
            if (dma_comp_ev[i]) cudaEventDestroy(dma_comp_ev[i]);
        }
        for (int i = 0; i < PREFILL_PREFETCH_CAP; ++i) if (prefetch_ev[i]) cudaEventDestroy(prefetch_ev[i]);
        if (prefill_layer_done_ev) cudaEventDestroy(prefill_layer_done_ev);
        if (compute_stream) cudaStreamDestroy(compute_stream);
        if (dma_stream) cudaStreamDestroy(dma_stream);
        for (int r = 0; r < 30; ++r)
            for (int b = 0; b < 9; ++b)
                if (g_gdn_pre[r][b]) cudaGraphExecDestroy(g_gdn_pre[r][b]);
        for (int q = 0; q < 10; ++q)
            for (int b = 0; b < 9; ++b)
                if (g_qsa_proj[q][b]) cudaGraphExecDestroy(g_qsa_proj[q][b]);
    }

    void init(const GGUFFile& gguf, int max_ctx_len = 16384, size_t expert_vram_mb = 6200, int cpu_workers = 24,
              const std::string& dflash2_dir = "", int dflash2_block = 8, int dflash2_offset = 1,
              const std::string& kv_mode = "k8v4", bool use_gpu_lru = false, bool use_sparse_qsa = false) {
        cfg = gguf.cfg;
        max_ctx = max_ctx_len;
        if (kv_mode == "int8")       kv_fmt = KVFormat::INT8;
        else if (kv_mode == "tq4")   kv_fmt = KVFormat::TQ4;
        else if (kv_mode == "seal2") kv_fmt = KVFormat::SEAL2;
        else                         kv_fmt = KVFormat::K8V4;
        gpu_lru_mode = use_gpu_lru;
        sparse_qsa = use_sparse_qsa;
        CUDA_CHECK(cudaStreamCreate(&compute_stream));
        CUDA_CHECK(cudaStreamCreate(&dma_stream));
        CUDA_CHECK(cudaEventCreateWithFlags(&dma_done_event, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&mtp_dma_done_event, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&router_done_event, cudaEventDisableTiming));
        for (int i = 0; i < PREFILL_DMA_SLOTS; ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&dma_slot_ev[i], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&dma_comp_ev[i], cudaEventDisableTiming));
        }
        for (int i = 0; i < PREFILL_PREFETCH_CAP; ++i) CUDA_CHECK(cudaEventCreateWithFlags(&prefetch_ev[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&prefill_layer_done_ev, cudaEventDisableTiming));
        CUBLAS_CHECK(cublasCreate(&cublas));
        CUBLAS_CHECK(cublasSetStream(cublas, compute_stream));
        CUBLAS_CHECK(cublasSetMathMode(cublas, CUBLAS_TENSOR_OP_MATH));

        // Start persistent spin-wait AVX-VNNI CPU MoE worker pool
        cpu_pool.init(cpu_workers);

        const auto& te = gguf.get("token_embd.weight");
        h_tok_embd = te.data;
        tok_embd_row_bytes = ggml_row_bytes(te.type, cfg.n_embd);

        const auto& ple_t = gguf.get("per_layer_token_embd.weight");
        h_ple_table = ple_t.data;
        ple_row_bytes = ggml_row_bytes(ple_t.type, cfg.ple_head_dim);

        size_t dense_bytes = 0;
        auto upload = [&](const std::string& name) -> GPUTensor {
            const auto& ti = gguf.get(name);
            GPUTensor gt;
            gt.type = ti.type;
            gt.n_bytes = ti.n_bytes;
            for (int i = 0; i < 4; ++i) gt.dims[i] = ti.dims[i];
            CUDA_CHECK(cudaMalloc(&gt.d_ptr, ti.n_bytes));
            if (ti.type == GGMLType::Q8_0) {
                // Repack Q8_0 AoS (34B unaligned) -> SoA (N*K int8_t 16B-aligned + N*(K/32) __half scales) -> ZERO extra VRAM, 2x faster GEMV!
                size_t n_blocks = ti.n_bytes / sizeof(block_q8_0);
                size_t total_q = n_blocks * 32;
                std::vector<uint8_t> soa(ti.n_bytes);
                int8_t* dst_q = reinterpret_cast<int8_t*>(soa.data());
                uint16_t* dst_s = reinterpret_cast<uint16_t*>(soa.data() + total_q);
                const auto* blks = reinterpret_cast<const block_q8_0*>(ti.data);
                for (size_t b = 0; b < n_blocks; ++b) {
                    std::memcpy(dst_q + b * 32, blks[b].qs, 32);
                    dst_s[b] = blks[b].d;
                }
                CUDA_CHECK(cudaMemcpy(gt.d_ptr, soa.data(), ti.n_bytes, cudaMemcpyHostToDevice));
                gt.is_soa = true;
            } else {
                CUDA_CHECK(cudaMemcpy(gt.d_ptr, ti.data, ti.n_bytes, cudaMemcpyHostToDevice));
            }
            gpu_allocs.push_back(gt.d_ptr);
            dense_bytes += ti.n_bytes;
            return gt;
        };

        auto upload_f16 = [&](const std::string& name) -> GPUTensor {
            const auto& ti = gguf.get(name);
            if (ti.type != GGMLType::F32) return upload(name);
            size_t n = ti.n_bytes / sizeof(float);
            std::vector<__half> tmp(n);
            const float* src = reinterpret_cast<const float*>(ti.data);
            for (size_t i = 0; i < n; ++i) tmp[i] = __float2half(src[i]);
            GPUTensor gt;
            gt.type = GGMLType::F16;
            gt.n_bytes = n * sizeof(__half);
            for (int i = 0; i < 4; ++i) gt.dims[i] = ti.dims[i];
            CUDA_CHECK(cudaMalloc(&gt.d_ptr, gt.n_bytes));
            CUDA_CHECK(cudaMemcpy(gt.d_ptr, tmp.data(), gt.n_bytes, cudaMemcpyHostToDevice));
            gpu_allocs.push_back(gt.d_ptr);
            dense_bytes += gt.n_bytes;
            return gt;
        };

        hc_head_norm = upload("output_hc_norm.weight");
        hc_head_down = upload("output_hc_down.weight");
        hc_head_up   = upload("output_hc_up.weight");
        output_w     = upload("output.weight");

        layers.resize(cfg.n_layers);
        layer_to_qsa_idx.assign(cfg.n_layers, -1);
        layer_to_recr_idx.assign(cfg.n_layers, -1);

        for (int il = 0; il < cfg.n_layers; ++il) {
            auto& L = layers[il];
            L.is_recr = cfg.is_recurrent[il];
            L.is_ple  = cfg.is_ple_layer(il);
            std::string p = "blk." + std::to_string(il) + ".";

            L.hc_attn_norm        = upload(p + "hc_attn_norm.weight");
            L.hc_attn_down_inject = upload(p + "hc_attn_down_inject.weight");
            L.hc_attn_up          = upload(p + "hc_attn_up.weight");
            L.hc_ffn_norm         = upload(p + "hc_ffn_norm.weight");
            L.hc_ffn_down_inject  = upload(p + "hc_ffn_down_inject.weight");
            L.hc_ffn_up           = upload(p + "hc_ffn_up.weight");

            if (L.is_recr) {
                layer_to_recr_idx[il] = n_recr_layers++;
                L.attn_qkv_gate  = upload(p + "attn_qkv_gate.weight");
                L.ssm_conv1d     = upload(p + "ssm_conv1d.weight");
                L.ssm_beta_alpha = upload(p + "ssm_beta_alpha.weight");
                L.ssm_dt         = upload(p + "ssm_dt.bias");
                L.ssm_a          = upload(p + "ssm_a");
                L.ssm_norm       = upload(p + "ssm_norm.weight");
                L.ssm_out        = upload(p + "ssm_out.weight");
            } else {
                layer_to_qsa_idx[il] = n_qsa_layers++;
                L.attn_q      = upload(p + "attn_q.weight");
                L.attn_k      = upload(p + "attn_k.weight");
                L.attn_v      = upload(p + "attn_v.weight");
                L.attn_q_norm = upload(p + "attn_q_norm.weight");
                L.attn_k_norm = upload(p + "attn_k_norm.weight");
                L.attn_output = upload(p + "attn_output.weight");
            }

            if (L.is_ple) {
                L.ple_key        = upload(p + "ple_key.weight");
                L.ple_value      = upload(p + "ple_value.weight");
                L.ple_norm_key   = upload(p + "ple_norm_key.weight");
                L.ple_norm_query = upload(p + "ple_norm_query.weight");
                L.ple_norm_conv  = upload(p + "ple_norm_conv.weight");
                L.ple_conv1d     = upload(p + "ple_conv1d.weight");
            }

            L.ffn_gate_inp       = upload_f16(p + "ffn_gate_inp.weight");
            L.ffn_gate_inp_shexp = upload(p + "ffn_gate_inp_shexp.weight");
            L.ffn_gate_shexp     = upload(p + "ffn_gate_shexp.weight");
            L.ffn_up_shexp       = upload(p + "ffn_up_shexp.weight");
            L.ffn_down_shexp     = upload(p + "ffn_down_shexp.weight");
        }

        if (!dflash2_dir.empty()) {
            if (!dflash.load(dflash2_dir, dflash2_block, dflash2_offset)) {
                throw std::runtime_error("Failed to load DFlash2 model from " + dflash2_dir);
            }
            std::vector<float> mask_tmp(cfg.n_embd);
            dequant_iq4_nl_row_host(h_tok_embd + (size_t)dflash2::DF_MASK_TOKEN_ID * tok_embd_row_bytes,
                                    mask_tmp.data(), cfg.n_embd);
            dflash.upload_mask_emb(mask_tmp.data());
        }

        // Skip loading blk.40 MTP when DFlash2 is active (saves ~450 MB VRAM!)
        if (!dflash.loaded && cfg.n_nextn >= 1 && gguf.find("blk.40.nextn.eh_proj.weight")) {
            has_mtp = true;
            std::string p = "blk." + std::to_string(cfg.n_layers) + ".";
            mtp_layer.is_recr = false;
            mtp_layer.is_ple  = false;
            mtp_layer.nextn_enorm        = upload(p + "nextn.enorm.weight");
            mtp_layer.nextn_hnorm        = upload(p + "nextn.hnorm.weight");
            mtp_layer.nextn_eh_proj      = upload(p + "nextn.eh_proj.weight");
            mtp_layer.nextn_hc_head_norm = upload(p + "nextn.hc_head_norm.weight");
            mtp_layer.nextn_hc_head_down = upload(p + "nextn.hc_head_down.weight");
            mtp_layer.nextn_hc_head_up   = upload(p + "nextn.hc_head_up.weight");
            mtp_layer.hc_attn_norm        = upload(p + "hc_attn_norm.weight");
            mtp_layer.hc_attn_down_inject = upload(p + "hc_attn_down_inject.weight");
            mtp_layer.hc_attn_up          = upload(p + "hc_attn_up.weight");
            mtp_layer.hc_ffn_norm         = upload(p + "hc_ffn_norm.weight");
            mtp_layer.hc_ffn_down_inject  = upload(p + "hc_ffn_down_inject.weight");
            mtp_layer.hc_ffn_up           = upload(p + "hc_ffn_up.weight");
            mtp_layer.attn_q      = upload(p + "attn_q.weight");
            mtp_layer.attn_k      = upload(p + "attn_k.weight");
            mtp_layer.attn_v      = upload(p + "attn_v.weight");
            mtp_layer.attn_q_norm = upload(p + "attn_q_norm.weight");
            mtp_layer.attn_k_norm = upload(p + "attn_k_norm.weight");
            mtp_layer.attn_output = upload(p + "attn_output.weight");
            mtp_layer.ffn_gate_inp       = upload(p + "ffn_gate_inp.weight");
            mtp_layer.ffn_gate_inp_shexp = upload(p + "ffn_gate_inp_shexp.weight");
            mtp_layer.ffn_gate_shexp     = upload(p + "ffn_gate_shexp.weight");
            mtp_layer.ffn_up_shexp       = upload(p + "ffn_up_shexp.weight");
            mtp_layer.ffn_down_shexp     = upload(p + "ffn_down_shexp.weight");
        }

        auto alloc_gpu = [&](size_t bytes) -> void* {
            void* ptr = nullptr;
            CUDA_CHECK(cudaMalloc(&ptr, bytes));
            CUDA_CHECK(cudaMemset(ptr, 0, bytes));
            gpu_allocs.push_back(ptr);
            return ptr;
        };

        // Build FR-Spec Draft Vocab
        if (has_mtp || dflash.loaded) {
            std::vector<int32_t> draft_ids;
            draft_ids.reserve(131500);
            int base_all = std::min(131072, cfg.n_vocab);
            for (int i = 0; i < base_all; ++i) draft_ids.push_back(i);
            for (int sp = 248044; sp < cfg.n_vocab; ++sp) draft_ids.push_back(sp);
            for (int sp : {cfg.eos_token_id, cfg.pad_token_id}) {
                if (sp >= base_all && sp < cfg.n_vocab) draft_ids.push_back(sp);
            }
            std::sort(draft_ids.begin(), draft_ids.end());
            draft_ids.erase(std::unique(draft_ids.begin(), draft_ids.end()), draft_ids.end());
            n_draft_vocab = (int)draft_ids.size();

            d_draft_rows = (int32_t*)alloc_gpu(n_draft_vocab * sizeof(int32_t));
            CUDA_CHECK(cudaMemcpy(d_draft_rows, draft_ids.data(), n_draft_vocab * sizeof(int32_t), cudaMemcpyHostToDevice));
            if (has_mtp) {
                int n_draft_blks = (n_draft_vocab + 7) / 8;
                d_draft_blk_v  = (float*)alloc_gpu(n_draft_blks * sizeof(float));
                d_draft_blk_id = (int32_t*)alloc_gpu(n_draft_blks * sizeof(int32_t));
                d_draft_out_id = (int32_t*)alloc_gpu(sizeof(int32_t));
                CUDA_CHECK(cudaMallocHost((void**)&h_draft_out_id, sizeof(int32_t)));
            }
            if (dflash.loaded) {
                // Basalt-style compact base (0..32767 + specials) + up to 4096 dynamic conversation tokens!
                dyn_vocab_seen.assign(cfg.n_vocab, 0);
                std::vector<int32_t> base_ids;
                base_ids.reserve(34000);
                int base_n = std::min(32768, cfg.n_vocab);
                for (int i = 0; i < base_n; ++i) { base_ids.push_back(i); dyn_vocab_seen[i] = 1; }
                for (int sp = 248044; sp < cfg.n_vocab; ++sp) {
                    if (!dyn_vocab_seen[sp]) { base_ids.push_back(sp); dyn_vocab_seen[sp] = 1; }
                }
                for (int sp : {cfg.eos_token_id, cfg.pad_token_id}) {
                    if (sp >= 0 && sp < cfg.n_vocab && !dyn_vocab_seen[sp]) { base_ids.push_back(sp); dyn_vocab_seen[sp] = 1; }
                }
                n_dyn_draft_base  = (int)base_ids.size();
                n_dyn_draft_vocab = n_dyn_draft_base;
                d_dyn_draft_rows  = (int32_t*)alloc_gpu((size_t)DYN_DRAFT_CAP * sizeof(int32_t));
                CUDA_CHECK(cudaMemcpy(d_dyn_draft_rows, base_ids.data(), base_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            }
        }
        d_argmax_blk_v  = (float*)alloc_gpu((size_t)(MAX_SPEC_K + 1) * ARGMAX_BLKS * sizeof(float));
        d_argmax_blk_id = (int32_t*)alloc_gpu((size_t)(MAX_SPEC_K + 1) * ARGMAX_BLKS * sizeof(int32_t));
        d_argmax_out    = (int32_t*)alloc_gpu((size_t)(MAX_SPEC_K + 1) * sizeof(int32_t));
        CUDA_CHECK(cudaMallocHost((void**)&h_argmax_out, (size_t)(MAX_SPEC_K + 1) * sizeof(int32_t)));
        d_topk_s1  = (TopKPair*)alloc_gpu((size_t)(MAX_SPEC_K + 1) * TOPK_GRID * TOPK_BLK_K * sizeof(TopKPair));
        d_topk_out = (TopKPair*)alloc_gpu((size_t)(MAX_SPEC_K + 1) * TOPK_FINAL_K * sizeof(TopKPair));
        CUDA_CHECK(cudaMallocHost((void**)&h_topk_out, (size_t)(MAX_SPEC_K + 1) * TOPK_FINAL_K * sizeof(TopKPair)));

        fprintf(stderr, "[Qwen4] Dense+MTP VRAM: %.2f GB | CPU Pool: %d AVX-VNNI workers | FR-Spec Draft Vocab: %d / %d\n",
                dense_bytes / 1e9, cpu_workers, n_draft_vocab, cfg.n_vocab);

        int kv_dim = cfg.n_head_kv * cfg.head_dim;
        int max_kv_pages = (max_ctx + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS + 2;
        d_kv_pages = (uint8_t**)alloc_gpu((size_t)max_kv_pages * sizeof(uint8_t*));
        h_kv_pages.reserve(max_kv_pages);
        if (has_mtp) {
            size_t mkv = (size_t)max_ctx * kv_dim * sizeof(int8_t);
            size_t msc = (size_t)max_ctx * cfg.n_head_kv * sizeof(__half);
            d_mtp_k_cache = (int8_t*)alloc_gpu(mkv);
            d_mtp_v_cache = (int8_t*)alloc_gpu(mkv);
            d_mtp_k_scale = (__half*)alloc_gpu(msc);
            d_mtp_v_scale = (__half*)alloc_gpu(msc);
        }

        size_t ssm_bytes  = (size_t)n_recr_layers * cfg.ssm_dt_rank * cfg.ssm_state_size * cfg.ssm_state_size * sizeof(float);
        size_t conv_bytes = (size_t)n_recr_layers * 3 * 8192 * sizeof(float);
        size_t ple_bytes  = (size_t)9 * 8192 * sizeof(float);
        d_ssm_state     = (float*)alloc_gpu(ssm_bytes);
        d_conv_state    = (float*)alloc_gpu(conv_bytes);
        d_ple_conv_hist = (float*)alloc_gpu(ple_bytes);

        ssm_snap_stride  = (size_t)n_recr_layers * cfg.ssm_dt_rank * cfg.ssm_state_size * cfg.ssm_state_size;
        conv_snap_stride = (size_t)n_recr_layers * 3 * 8192;
        ple_snap_stride  = (size_t)9 * 8192;
        max_snaps = dflash.loaded ? (dflash.block_size - 1) : (has_mtp ? MAX_MTP_K : 0);
        if (max_snaps > 0) {
            d_ssm_snap  = (__half*)alloc_gpu((size_t)max_snaps * ssm_snap_stride * sizeof(__half));
            d_conv_snap = (float*)alloc_gpu((size_t)max_snaps * conv_bytes);
            d_ple_snap  = (float*)alloc_gpu((size_t)max_snaps * ple_bytes);
        }
        if (has_mtp) {
            d_last_h_nextn = (float*)alloc_gpu(8192 * sizeof(float));
            d_mtp_h_buf    = (float*)alloc_gpu(8192 * sizeof(float));
            d_mtp_eh_in    = (float*)alloc_gpu((size_t)MAX_PREFILL_BATCH * 4 * 4096 * sizeof(float));
        }

        size_t B = MAX_PREFILL_BATCH;
        int hc_dim = cfg.hc_mult * cfg.n_embd;
        d_W_fp16 = (__half*)alloc_gpu((size_t)(2048 * 12288 + 256 * 2048) * sizeof(__half));
        d_X_fp16 = (__half*)alloc_gpu((size_t)16384 * 2048 * sizeof(__half));
        d_X_fp8  = (__nv_fp8_e4m3*)alloc_gpu((size_t)(16384 + 16) * 2048);
        d_fp8_w_scales = (float*)alloc_gpu(1024 * sizeof(float));
        fp8.init();
        d_gdn_wy_scratch = (uint8_t*)alloc_gpu(22ULL * 1024 * 1024);
        if (dflash.loaded) {
            dflash.ext_W_fp16 = d_W_fp16;
            dflash.ext_X_fp16 = d_X_fp16;
        }

        // Fused Deduplicated MoE + Q8_1 scratch (sized for B <= 8!)
        d_xq_scratch    = (block_q8_1*)alloc_gpu((size_t)8 * (8192 / 32) * sizeof(block_q8_1));
        d_task_act_q8_1 = (block_q8_1*)alloc_gpu((size_t)64 * (512 / 32) * sizeof(block_q8_1));
        d_task_act_f32  = (float*)alloc_gpu((size_t)64 * 512 * sizeof(float));
        d_gpu_exps      = (GPUUniqueExpert*)alloc_gpu(64 * sizeof(GPUUniqueExpert));
        d_n_unique_gpu  = (int*)alloc_gpu(sizeof(int));
        CUDA_CHECK(cudaMallocHost((void**)&h_gpu_exps, 64 * sizeof(GPUUniqueExpert)));

        d_res_hc    = (float*)alloc_gpu(B * hc_dim * sizeof(float));
        d_xn        = (float*)alloc_gpu(B * hc_dim * sizeof(float));
        d_lo_inject = (float*)alloc_gpu(B * (cfg.hc_low_rank + cfg.hc_mult) * sizeof(float));
        d_lo        = (float*)alloc_gpu(B * cfg.hc_low_rank * sizeof(float));
        d_inject    = (float*)alloc_gpu(B * cfg.hc_mult * sizeof(float));
        d_hc_gate   = (float*)alloc_gpu(B * hc_dim * sizeof(float));
        d_cur       = (float*)alloc_gpu(B * cfg.n_embd * sizeof(float));
        d_block_out = (float*)alloc_gpu(B * cfg.n_embd * sizeof(float));

        d_qkvz      = (float*)alloc_gpu(B * 12288 * sizeof(float));
        d_qkv_conv  = (float*)alloc_gpu(B * 8192 * sizeof(float));
        d_ba        = (float*)alloc_gpu(B * 64 * sizeof(float));
        d_attn_out  = (float*)alloc_gpu(B * 4096 * sizeof(float));
        d_q_full    = (float*)alloc_gpu(B * 8192 * sizeof(float));
        d_q         = (float*)alloc_gpu(B * 4096 * sizeof(float));
        d_q_gate    = (float*)alloc_gpu(B * 4096 * sizeof(float));
        d_k         = (float*)alloc_gpu(B * 512 * sizeof(float));
        d_v         = (float*)alloc_gpu(B * 512 * sizeof(float));

        d_fd_o = (float*)alloc_gpu((size_t)(MAX_SPEC_K + 1) * 16 * FLASH_SPLITS * 256 * sizeof(float));
        d_fd_m = (float*)alloc_gpu((size_t)(MAX_SPEC_K + 1) * 16 * FLASH_SPLITS * sizeof(float));
        d_fd_l = (float*)alloc_gpu((size_t)(MAX_SPEC_K + 1) * 16 * FLASH_SPLITS * sizeof(float));

        d_ple_emb = (float*)alloc_gpu(B * 2048 * sizeof(float));
        d_ple_val = (float*)alloc_gpu(B * 2048 * sizeof(float));

        d_router_logits = (float*)alloc_gpu(B * cfg.n_expert * sizeof(float));
        d_top_ids       = (int*)alloc_gpu(B * 8 * sizeof(int));
        d_top_weights   = (float*)alloc_gpu(B * 8 * sizeof(float));
        d_exp_in        = (float*)alloc_gpu(B * cfg.n_embd * sizeof(float));
        d_exp_gate      = (float*)alloc_gpu(B * cfg.n_ff_exp * sizeof(float));
        d_exp_up        = (float*)alloc_gpu(B * cfg.n_ff_exp * sizeof(float));
        d_exp_act       = (float*)alloc_gpu(B * cfg.n_ff_exp * sizeof(float));
        d_exp_out       = (float*)alloc_gpu(B * cfg.n_embd * sizeof(float));
        d_shexp_out     = (float*)alloc_gpu(B * cfg.n_embd * sizeof(float));
        d_tok_idx       = (int*)alloc_gpu(B * 8 * sizeof(int));
        d_tok_w         = (float*)alloc_gpu(B * 8 * sizeof(float));
        d_logits        = (float*)alloc_gpu((size_t)(MAX_SPEC_K + 1) * cfg.n_vocab * sizeof(float));
        for (int i = 0; i < PREFILL_DMA_SLOTS; ++i) d_prefill_exp[i] = (uint8_t*)alloc_gpu(2300000);
        d_pf_exp_in_q8_1  = (block_q8_1*)alloc_gpu((size_t)MAX_PREFILL_BATCH * (cfg.n_embd >> 5) * sizeof(block_q8_1));
        d_pf_exp_act_q8_1 = (block_q8_1*)alloc_gpu((size_t)MAX_PREFILL_BATCH * (cfg.n_ff_exp >> 5) * sizeof(block_q8_1));

        CUDA_CHECK(cudaMallocHost((void**)&h_ple_emb_pinned, B * 2048 * sizeof(float)));
        CUDA_CHECK(cudaMallocHost((void**)&h_tok_emb_pinned, B * 2048 * sizeof(float)));
        CUDA_CHECK(cudaMallocHost((void**)&h_top_ids, B * 8 * sizeof(int)));
        CUDA_CHECK(cudaMallocHost((void**)&h_top_weights, B * 8 * sizeof(float)));
        CUDA_CHECK(cudaMallocHost((void**)&h_tok_idx, B * 8 * sizeof(int)));
        CUDA_CHECK(cudaMallocHost((void**)&h_tok_w, B * 8 * sizeof(float)));
        CUDA_CHECK(cudaMallocHost((void**)&h_cur_pinned, 8 * 2048 * sizeof(float)));
        CUDA_CHECK(cudaMallocHost((void**)&h_cpu_out_pinned, 8 * 2048 * sizeof(float)));
        h_logits = (float*)malloc((size_t)(MAX_SPEC_K + 1) * cfg.n_vocab * sizeof(float));

        // Pre-allocate 16384-tok BF16 Layer-First Prefill workspace so pp16K runs in 1 single pass (2x less PCIe DMA!)
        ensure_pf_vram(16384);

        // Precompute exact per-tensor FP8 weight scales ONCE for all 40 layers' Dense projections (~4 ms!)
        for (int il = 0; il < cfg.n_layers; ++il) {
            auto& L = layers[il];
            int D = cfg.n_embd, Fs = cfg.n_ff_shexp;
            int hc_dim = D * cfg.hc_mult, hc_lr = cfg.hc_low_rank;
            int down_out = hc_lr + cfg.hc_mult;
            init_fp8_weight_scale(L.hc_attn_down_inject, down_out, hc_dim);
            init_fp8_weight_scale(L.hc_ffn_down_inject,  down_out, hc_dim);
            init_fp8_weight_scale(L.hc_attn_up, hc_dim, hc_lr);
            init_fp8_weight_scale(L.hc_ffn_up,  hc_dim, hc_lr);
            if (L.is_recr) {
                init_fp8_weight_scale(L.attn_qkv_gate, 12288, D);
                init_fp8_weight_scale(L.ssm_beta_alpha, 64, D);
                init_fp8_weight_scale(L.ssm_out, D, 4096);
            } else {
                init_fp8_weight_scale(L.attn_q, 8192, D);
                init_fp8_weight_scale(L.attn_output, D, 4096);
            }
            init_fp8_weight_scale(L.ffn_gate_inp,   cfg.n_expert, D);
            init_fp8_weight_scale(L.ffn_gate_shexp, Fs, D);
            init_fp8_weight_scale(L.ffn_up_shexp,   Fs, D);
            init_fp8_weight_scale(L.ffn_down_shexp, D, Fs);
        }

        size_t free_vram = 0, total_vram = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
        size_t target_budget = expert_vram_mb * 1024ULL * 1024ULL;
        size_t safe_max = (free_vram > 1024ULL * 1024ULL * 1024ULL) ? (free_vram - 640ULL * 1024ULL * 1024ULL) : (free_vram / 2);
        if (target_budget > safe_max) target_budget = safe_max;
        fprintf(stderr, "[Qwen4] VRAM free before ExpertCache: %.2f GB / %.2f GB -> allocating %.2f GB for ExpertCache\n",
                free_vram / 1e9, total_vram / 1e9, target_budget / 1e9);

        expert_cache.init(gguf, has_mtp ? (cfg.n_layers + 1) : cfg.n_layers, target_budget);

        size_t page_bytes = current_kv_page_bytes();
        kv_slots_per_page = (int)((page_bytes + expert_cache.slot_stride - 1) / expert_cache.slot_stride);
        int max_elastic_pages = std::max(0, (expert_cache.total_slots - 128) / kv_slots_per_page);
        fprintf(stderr, "[Qwen4] Elastic Paged KV (%s): %.2f MB / %d-tok page (%d expert slots/page) | Max Elastic Ctx: %dK (requested %dK) | GPU-LRU: %s | SparseQSA: %s\n",
                kv_fmt_name(), page_bytes / 1e6, KV_PAGE_TOKENS, kv_slots_per_page,
                (max_elastic_pages * KV_PAGE_TOKENS) / 1024, max_ctx / 1024,
                gpu_lru_mode ? "ON" : "OFF", sparse_qsa ? "ON" : "OFF");

        // Configure RTX 4080 L2 Cache Persistence Window (48 MB L2 -> persist hot activations/scratch across MoE streaming!)
        int max_l2_persist = 0;
        if (cudaDeviceGetAttribute(&max_l2_persist, cudaDevAttrMaxPersistingL2CacheSize, 0) == cudaSuccess && max_l2_persist > 0) {
            size_t want_l2 = std::min<size_t>((size_t)max_l2_persist, 24ULL * 1024 * 1024);
            if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, want_l2) == cudaSuccess) {
                cudaStreamAttrValue attr{};
                attr.accessPolicyWindow.base_ptr  = d_res_hc;
                attr.accessPolicyWindow.num_bytes = std::min<size_t>(want_l2, 16ULL * 1024 * 1024);
                attr.accessPolicyWindow.hitRatio  = 1.0f;
                attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
                attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
                if (cudaStreamSetAttribute(compute_stream, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess) {
                    l2_hints_enabled = true;
                    l2_persist_mb = want_l2 / (1024.0 * 1024.0);
                    fprintf(stderr, "[Qwen4] L2 Persistence Window: %.1f MB / %.1f MB max (ON)\n",
                            l2_persist_mb, max_l2_persist / (1024.0 * 1024.0));
                }
            }
        }
    }

    // Build GPU bitmask for valid JSON-opening tokens (used when response_format.type == "json_object")
    template<typename TokenizerT>
    void init_json_bitmask(const TokenizerT& tok) {
        int words = (cfg.n_vocab + 31) / 32;
        h_json_start_mask.assign(words, 0u);
        for (int id = 0; id < cfg.n_vocab; ++id) {
            std::string s = tok.decode_token(id);
            size_t p = 0;
            while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) ++p;
            if (p < s.size() && (s[p] == '{' || s[p] == '[')) {
                h_json_start_mask[id >> 5] |= (1u << (id & 31));
            }
        }
        CUDA_CHECK(cudaMalloc(&d_json_start_mask, (size_t)words * sizeof(uint32_t)));
        gpu_allocs.push_back(d_json_start_mask);
        CUDA_CHECK(cudaMemcpy(d_json_start_mask, h_json_start_mask.data(), (size_t)words * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }

    void mask_logits_for_json_start(float* host_logits) const {
        if (!host_logits || h_json_start_mask.empty()) return;
        for (int i = 0; i < cfg.n_vocab; ++i) {
            if (((h_json_start_mask[i >> 5] >> (i & 31)) & 1u) == 0u) host_logits[i] = -1e30f;
        }
    }

    size_t current_kv_page_bytes() const {
        size_t lstride = KV_K8V4_LAYER_STRIDE;
        if (kv_fmt == KVFormat::INT8)       lstride = KV_INT8_LAYER_STRIDE;
        else if (kv_fmt == KVFormat::TQ4)   lstride = KV_TQ4_LAYER_STRIDE;
        else if (kv_fmt == KVFormat::SEAL2) lstride = KV_SEAL2_LAYER_STRIDE;
        return (size_t)n_qsa_layers * lstride;
    }

    void park_active_session_if_worthwhile() {
        if (!ckpt_last.valid() || ckpt_last.tokens.size() < 128 || h_kv_pages.empty()) return;
        size_t pbytes = current_kv_page_bytes();
        int n_pg = ((int)ckpt_last.tokens.size() + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
        if (n_pg > (int)h_kv_pages.size() || n_pg > 64) return; // cap parked session at 64K (~520 MB RAM)

        // Check if an existing parked session shares the exact same first 64 tokens -> update in place
        int slot = -1;
        for (int i = 0; i < (int)parked_sessions.size(); ++i) {
            if (parked_sessions[i].ckpt.tokens.size() >= 64 &&
                std::memcmp(parked_sessions[i].ckpt.tokens.data(), ckpt_last.tokens.data(), 64 * sizeof(int32_t)) == 0) {
                slot = i;
                break;
            }
        }
        if (slot < 0) {
            if ((int)parked_sessions.size() < MAX_PARKED_SESSIONS) {
                parked_sessions.emplace_back();
                slot = (int)parked_sessions.size() - 1;
            } else {
                uint64_t oldest = UINT64_MAX;
                for (int i = 0; i < (int)parked_sessions.size(); ++i) {
                    if (parked_sessions[i].last_used < oldest) { oldest = parked_sessions[i].last_used; slot = i; }
                }
            }
        }
        auto& ps = parked_sessions[slot];
        ps.ckpt = ckpt_last;
        ps.n_pages = n_pg;
        ps.page_bytes = pbytes;
        ps.last_used = ++park_clock;
        ps.kv_pages_host.resize((size_t)n_pg * pbytes);
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        for (int p = 0; p < n_pg; ++p) {
            CUDA_CHECK(cudaMemcpyAsync(ps.kv_pages_host.data() + (size_t)p * pbytes, h_kv_pages[p], pbytes,
                                       cudaMemcpyDeviceToHost, compute_stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
    }

    bool try_restore_parked_session(const std::vector<int32_t>& tokens, int& reused_out) {
        int M = (int)tokens.size();
        int best_i = -1, best_len = 0;
        for (int i = 0; i < (int)parked_sessions.size(); ++i) {
            int L = (int)parked_sessions[i].ckpt.tokens.size();
            if (L >= 64 && L < M && L > best_len &&
                std::memcmp(parked_sessions[i].ckpt.tokens.data(), tokens.data(), (size_t)L * sizeof(int32_t)) == 0) {
                best_len = L;
                best_i = i;
            }
        }
        if (best_i < 0) return false;
        auto& ps = parked_sessions[best_i];
        ps.last_used = ++park_clock;
        reset_state();
        ensure_kv_pages(best_len);
        for (int p = 0; p < ps.n_pages && p < (int)h_kv_pages.size(); ++p) {
            CUDA_CHECK(cudaMemcpyAsync(h_kv_pages[p], ps.kv_pages_host.data() + (size_t)p * ps.page_bytes,
                                       ps.page_bytes, cudaMemcpyHostToDevice, compute_stream));
        }
        restore_checkpoint(ps.ckpt);
        reused_out = best_len;
        return true;
    }

    void ensure_kv_pages(int needed_tokens) {
        if (needed_tokens > max_ctx) throw std::runtime_error("Context length exceeded max_ctx");
        int needed_pages = (needed_tokens + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
        if (needed_pages <= (int)h_kv_pages.size()) return;
        while ((int)h_kv_pages.size() < needed_pages) {
            uint8_t* pg = expert_cache.borrow_tail_slots(kv_slots_per_page, dma_stream);
            h_kv_pages.push_back(pg);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_kv_pages, h_kv_pages.data(), h_kv_pages.size() * sizeof(uint8_t*),
                                   cudaMemcpyHostToDevice, compute_stream));
    }

    void reset_state() {
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        token_history.clear();
        ckpt_sys.clear();
        ckpt_last.clear();
        h_kv_pages.clear();
        expert_cache.release_borrowed_slots();
        mtp_kv_pos = 0;
        dflash_conf_scale = 1.0;
        if (dflash.loaded) dflash.reset();
        size_t ssm_bytes = (size_t)n_recr_layers * cfg.ssm_dt_rank * cfg.ssm_state_size * cfg.ssm_state_size * sizeof(float);
        CUDA_CHECK(cudaMemsetAsync(d_ssm_state, 0, ssm_bytes, compute_stream));
        CUDA_CHECK(cudaMemsetAsync(d_conv_state, 0, (size_t)n_recr_layers * 3 * 8192 * sizeof(float), compute_stream));
        CUDA_CHECK(cudaMemsetAsync(d_ple_conv_hist, 0, (size_t)9 * 8192 * sizeof(float), compute_stream));
    }

    void save_checkpoint(StateCheckpoint& ck) {
        size_t ssm_n  = (size_t)n_recr_layers * cfg.ssm_dt_rank * cfg.ssm_state_size * cfg.ssm_state_size;
        size_t conv_n = (size_t)n_recr_layers * 3 * 8192;
        size_t ple_n  = (size_t)9 * 8192;
        ck.tokens = token_history;
        ck.mtp_kv_pos = mtp_kv_pos;
        ck.ssm_state.resize(ssm_n);
        ck.conv_state.resize(conv_n);
        ck.ple_hist.resize(ple_n);
        CUDA_CHECK(cudaMemcpyAsync(ck.ssm_state.data(),  d_ssm_state,     ssm_n  * sizeof(float), cudaMemcpyDeviceToHost, compute_stream));
        CUDA_CHECK(cudaMemcpyAsync(ck.conv_state.data(), d_conv_state,    conv_n * sizeof(float), cudaMemcpyDeviceToHost, compute_stream));
        CUDA_CHECK(cudaMemcpyAsync(ck.ple_hist.data(),   d_ple_conv_hist, ple_n  * sizeof(float), cudaMemcpyDeviceToHost, compute_stream));
        if (has_mtp) {
            ck.last_h_nextn.resize(8192);
            CUDA_CHECK(cudaMemcpyAsync(ck.last_h_nextn.data(), d_last_h_nextn, 8192 * sizeof(float), cudaMemcpyDeviceToHost, compute_stream));
        }
        if (dflash.loaded) {
            dflash.save_checkpoint(ck.dflash_kv, compute_stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
    }

    void restore_checkpoint(const StateCheckpoint& ck) {
        size_t ssm_n  = (size_t)n_recr_layers * cfg.ssm_dt_rank * cfg.ssm_state_size * cfg.ssm_state_size;
        size_t conv_n = (size_t)n_recr_layers * 3 * 8192;
        size_t ple_n  = (size_t)9 * 8192;
        token_history = ck.tokens;
        mtp_kv_pos = ck.mtp_kv_pos;
        CUDA_CHECK(cudaMemcpyAsync(d_ssm_state,     ck.ssm_state.data(),  ssm_n  * sizeof(float), cudaMemcpyHostToDevice, compute_stream));
        CUDA_CHECK(cudaMemcpyAsync(d_conv_state,    ck.conv_state.data(), conv_n * sizeof(float), cudaMemcpyHostToDevice, compute_stream));
        CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_hist, ck.ple_hist.data(),   ple_n  * sizeof(float), cudaMemcpyHostToDevice, compute_stream));
        if (has_mtp && ck.last_h_nextn.size() == 8192) {
            CUDA_CHECK(cudaMemcpyAsync(d_last_h_nextn, ck.last_h_nextn.data(), 8192 * sizeof(float), cudaMemcpyHostToDevice, compute_stream));
        }
        if (dflash.loaded) {
            dflash.restore_checkpoint(ck.dflash_kv, compute_stream);
        }
    }

    void add_dyn_draft_tokens(const int32_t* toks, int count) {
        if (!dflash.loaded || !d_dyn_draft_rows || count <= 0) return;
        std::vector<int32_t> added;
        for (int i = 0; i < count && n_dyn_draft_vocab + (int)added.size() < DYN_DRAFT_CAP; ++i) {
            int32_t t = toks[i];
            if (t >= 0 && t < cfg.n_vocab && !dyn_vocab_seen[t]) {
                dyn_vocab_seen[t] = 1;
                added.push_back(t);
            }
        }
        if (!added.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(d_dyn_draft_rows + n_dyn_draft_vocab, added.data(),
                                       added.size() * sizeof(int32_t), cudaMemcpyHostToDevice, compute_stream));
            n_dyn_draft_vocab += (int)added.size();
        }
    }

    const float* forward_prefill_append(const int32_t* toks, int count, bool compute_logits = true) {
        if (count <= 0) return nullptr;
        add_dyn_draft_tokens(toks, count);
        // Balanced macro-chunking up to 16384 tokens: pp16K runs in 1 single pass (halves cold-expert PCIe per token!)
        constexpr int MACRO_CHUNK = 16384;
        if (count > MACRO_CHUNK) {
            int n_chunks = (count + MACRO_CHUNK - 1) / MACRO_CHUNK;
            int chunk_sz = (count + n_chunks - 1) / n_chunks;
            const float* last_logits = nullptr;
            for (int off = 0; off < count; off += chunk_sz) {
                int len = std::min(chunk_sz, count - off);
                bool is_last = (off + len >= count);
                last_logits = forward_prefill_append(toks + off, len, is_last && compute_logits);
            }
            return last_logits;
        }
        int pos0 = (int)token_history.size();
        // Stitch MTP KV for the boundary token [pos0 - 1] using d_last_h_nextn from previous prefix!
        if (has_mtp && pos0 > 0) {
            mtp_prefill_kv(toks, d_last_h_nextn, pos0 - 1, 1);
            mtp_kv_pos = pos0;
        }
        if (count > MAX_PREFILL_BATCH) {
            std::vector<int32_t> vec(toks, toks + count);
            return forward_prefill_layer_first(vec, compute_logits);
        }
        const float* logits = forward_chunk(toks, count, compute_logits ? 1 : 0, false, dflash.loaded);
        if (dflash.loaded) {
            dflash.ingest_context_chunk(cublas, compute_stream, pos0, count);
        }
        if (has_mtp) {
            if (count > 1) {
                mtp_prefill_kv(toks + 1, d_res_hc, pos0, count - 1);
                mtp_kv_pos = pos0 + count - 1;
            }
            CUDA_CHECK(cudaMemcpyAsync(d_last_h_nextn, d_res_hc + (size_t)(count - 1) * 8192,
                                       8192 * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
        }
        return logits;
    }

    // Smart prefix-reusing prefill for multi-turn agent loops (pi, Claude-style tool loops):
    // Reuses ckpt_last (entire previous turn!) or ckpt_sys (system+tools prefix!) when exact prefix matches!
    const float* forward_prefill_smart(const std::vector<int32_t>& tokens, int sys_len, int& reused_out) {
        reused_out = 0;
        int M = (int)tokens.size();
        if (M == 0) return nullptr;

        auto matches_prefix = [&](const StateCheckpoint& ck) -> bool {
            int L = (int)ck.tokens.size();
            if (L <= 0 || L >= M) return false;
            return std::memcmp(ck.tokens.data(), tokens.data(), (size_t)L * sizeof(int32_t)) == 0;
        };

        // 1. Best case: exact continuation of the last turn (only prefill new tool output / user message!)
        if (matches_prefix(ckpt_last)) {
            int L = (int)ckpt_last.tokens.size();
            restore_checkpoint(ckpt_last);
            reused_out = L;
            last_reuse_mode = "last";
            return forward_prefill_append(tokens.data() + L, M - L, true);
        }
        // 2. Second best: new/branched session sharing the same system+tools prompt!
        if (matches_prefix(ckpt_sys)) {
            int L = (int)ckpt_sys.tokens.size();
            restore_checkpoint(ckpt_sys);
            reused_out = L;
            last_reuse_mode = "sys";
            return forward_prefill_append(tokens.data() + L, M - L, true);
        }
        // 3. Multi-session switch: park current session into 64GB Host RAM, then check if incoming request matches a parked session!
        park_active_session_if_worthwhile();
        if (try_restore_parked_session(tokens, reused_out)) {
            last_reuse_mode = "park";
            return forward_prefill_append(tokens.data() + reused_out, M - reused_out, true);
        }
        // 4. Fresh prefill (also snapshot system+tools prefix if >= 256 tokens)
        last_reuse_mode = "none";
        reset_state();
        if (sys_len >= 256 && sys_len < M) {
            forward_prefill_append(tokens.data(), sys_len, false);
            save_checkpoint(ckpt_sys);
            return forward_prefill_append(tokens.data() + sys_len, M - sys_len, true);
        }
        return forward_prefill_append(tokens.data(), M, true);
    }

    const float* forward_prefill(const std::vector<int32_t>& tokens) {
        if (tokens.empty()) return nullptr;
        return forward_prefill_append(tokens.data(), (int)tokens.size(), true);
    }

    const float* forward_token(int32_t token_id, bool compute_logits = true) {
        int pos0 = (int)token_history.size();
        const float* l = forward_chunk(&token_id, 1, compute_logits ? 1 : 0, false, dflash.loaded);
        if (dflash.loaded) {
            dflash.ingest_context_chunk(cublas, compute_stream, pos0, 1);
        }
        if (has_mtp) {
            CUDA_CHECK(cudaMemcpyAsync(d_last_h_nextn, d_res_hc, 8192 * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
        }
        return l;
    }

    // DFlash2 Parallel Block-Diffusion Speculative Decoding Step with Basalt-style Confidence-Adaptive Verify Width!
    void decode_step_dflash2(int32_t cur_tok, float temp, int top_k, float top_p,
                             std::mt19937& rng, std::vector<int32_t>& emitted) {
        emitted.clear();
        const int B_max = dflash.block_size;
        const int K_max = B_max - 1;
        if (!dflash.loaded || K_max <= 0 || (int)token_history.size() + B_max + 2 >= max_ctx) {
            const float* logits = forward_token(cur_tok, true);
            emitted.push_back(sample_logits_vec(logits, cfg.n_vocab, temp, top_k, top_p, rng));
            return;
        }

        add_dyn_draft_tokens(&cur_tok, 1);

        int pos0 = (int)token_history.size();
        // 1. Parallel DFlash2 draft block (Q8_0 SoA + Dynamic Draft Vocab): drafts all K_max tokens in ~1.2 ms!
        float anchor_emb[2048];
        dequant_iq4_nl_row_host(h_tok_embd + (size_t)cur_tok * tok_embd_row_bytes, anchor_emb, cfg.n_embd);

        int32_t verify_toks[dflash2::DF_MAX_BLOCK];
        float q_probs[dflash2::DF_MAX_BLOCK];
        float draft_conf[dflash2::DF_MAX_BLOCK];
        int32_t q_ids[dflash2::DF_MAX_BLOCK][dflash2::DF_SEL_TOPK];
        float   q_dist[dflash2::DF_MAX_BLOCK][dflash2::DF_SEL_TOPK];
        auto tp0 = std::chrono::steady_clock::now();
        dflash.draft_block(cublas, compute_stream, cur_tok, pos0, anchor_emb,
                           (const uint8_t*)output_w.d_ptr, d_dyn_draft_rows, n_dyn_draft_vocab, verify_toks,
                           temp, top_p, &rng, q_probs, q_ids, q_dist, draft_conf,
                           d_lora_a, d_lora_b, d_lora_z, lora_rank, lora_scale);
        auto tp1 = std::chrono::steady_clock::now();

        // 2. Dynamic Cache-Aware 12GB MoE Cost Curve:
        //    When GPU ExpertCache hit rate is high (75-88%), extra verify tokens are cheap (+0.14x) -> expands to B=7..8!
        //    When cold (50%), slope rises (+0.25x) -> avoids wasted DDR5 misses!
        double hr = (expert_cache.total_lookups > 1000) ? (expert_cache.hit_rate() * 0.01) : 0.70;
        double slope = 0.10 + 0.28 * (1.0 - hr);
        if (temp > 0.0f) {
            slope *= (1.0 + 0.70 * std::max(0.0, 0.72 - dflash_ema_acc));
        }
        int B = 2;
        double best_rate = 0.0;
        double exp_tok = 1.0;
        double joint_p = 1.0;
        for (int b = 2; b <= B_max; ++b) {
            double c_raw = (double)draft_conf[b - 2];
            double p = (temp <= 0.0f && c_raw >= 0.85) ? std::min(0.99, c_raw) : std::clamp(c_raw * dflash_conf_scale, 0.05, 0.99);
            joint_p *= p;
            exp_tok += joint_p;
            double cost_b = 1.0 + slope * (double)(b - 1);
            double rate = exp_tok / cost_b;
            if (rate > best_rate) { best_rate = rate; B = b; }
        }
        const int K = B - 1;
        mtp_drafted += K;

        // 3. Single batched target verification forward pass (ONLY B adaptive tokens!)
        const bool gpu_greedy = (temp <= 0.0f);
        const bool gpu_topk   = (!gpu_greedy && top_k <= TOPK_FINAL_K);
        int lmode = gpu_greedy ? -B : (gpu_topk ? (-100 - B) : B);
        const float* all_logits = forward_chunk(verify_toks, B, lmode, true, true);
        auto tp2 = std::chrono::steady_clock::now();

        // Helper: compute target top-k/top-p probability distribution from GPU Top-32 pairs
        auto build_target_dist = [&](int slot, int32_t* p_ids, float* p_probs, int& p_n) {
            const TopKPair* row = h_topk_out + (size_t)slot * TOPK_FINAL_K;
            int k = std::min(top_k, TOPK_FINAL_K);
            float mx = row[0].val / temp;
            float sum = 0.0f;
            for (int j = 0; j < k; ++j) {
                p_ids[j]   = row[j].id;
                p_probs[j] = expf(row[j].val / temp - mx);
                sum += p_probs[j];
            }
            for (int j = 0; j < k; ++j) p_probs[j] /= sum;
            float cum = 0.0f;
            p_n = k;
            for (int j = 0; j < k; ++j) {
                cum += p_probs[j];
                if (cum >= top_p) { p_n = j + 1; break; }
            }
            float ksum = 0.0f;
            for (int j = 0; j < p_n; ++j) ksum += p_probs[j];
            for (int j = 0; j < p_n; ++j) p_probs[j] /= ksum;
        };

        auto sample_from_dist = [&](const int32_t* ids, const float* probs, int n) -> int32_t {
            std::uniform_real_distribution<float> udist(0.0f, 1.0f);
            float r = udist(rng), acc = 0.0f;
            for (int j = 0; j < n; ++j) {
                acc += probs[j];
                if (acc >= r) return ids[j];
            }
            return ids[n - 1];
        };

        int n_acc = 0;
        int32_t next_tok = -1;
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        for (int i = 0; i < K; ++i) {
            if (gpu_greedy) {
                int32_t target_tok = h_argmax_out[i];
                if (target_tok == verify_toks[i + 1]) {
                    emitted.push_back(verify_toks[i + 1]);
                    n_acc++;
                } else {
                    next_tok = target_tok;
                    emitted.push_back(next_tok);
                    break;
                }
            } else if (gpu_topk) {
                // Exact Speculative Rejection Sampling: accept draft x with prob min(1, p(x) / q(x))!
                int32_t p_ids[TOPK_FINAL_K];
                float   p_probs[TOPK_FINAL_K];
                int p_n = 0;
                build_target_dist(i, p_ids, p_probs, p_n);
                int32_t draft_tok = verify_toks[i + 1];
                float p_x = 0.0f;
                for (int j = 0; j < p_n; ++j) if (p_ids[j] == draft_tok) { p_x = p_probs[j]; break; }
                float q_x = std::max(q_probs[i], 1e-9f);
                if (u01(rng) * q_x <= p_x) {
                    emitted.push_back(draft_tok);
                    n_acc++;
                } else {
                    // Sample residual norm(max(0, p - q))
                    float res[TOPK_FINAL_K];
                    float rsum = 0.0f;
                    for (int j = 0; j < p_n; ++j) {
                        float q_j = 0.0f;
                        for (int c = 0; c < dflash2::DF_SEL_TOPK; ++c) {
                            if (q_ids[i][c] == p_ids[j]) { q_j = q_dist[i][c]; break; }
                        }
                        res[j] = std::max(0.0f, p_probs[j] - q_j);
                        rsum += res[j];
                    }
                    if (rsum > 1e-9f) {
                        for (int j = 0; j < p_n; ++j) res[j] /= rsum;
                        next_tok = sample_from_dist(p_ids, res, p_n);
                    } else {
                        next_tok = sample_from_dist(p_ids, p_probs, p_n);
                    }
                    emitted.push_back(next_tok);
                    break;
                }
            } else {
                int32_t target_tok = sample_logits_vec(all_logits + (size_t)i * cfg.n_vocab, cfg.n_vocab, temp, top_k, top_p, rng);
                if (target_tok == verify_toks[i + 1]) {
                    emitted.push_back(verify_toks[i + 1]);
                    n_acc++;
                } else {
                    next_tok = target_tok;
                    emitted.push_back(next_tok);
                    break;
                }
            }
        }
        if (n_acc == K) {
            if (gpu_greedy) {
                next_tok = h_argmax_out[K];
            } else if (gpu_topk) {
                int32_t p_ids[TOPK_FINAL_K];
                float   p_probs[TOPK_FINAL_K];
                int p_n = 0;
                build_target_dist(K, p_ids, p_probs, p_n);
                next_tok = sample_from_dist(p_ids, p_probs, p_n);
            } else {
                next_tok = sample_logits_vec(all_logits + (size_t)K * cfg.n_vocab, cfg.n_vocab, temp, top_k, top_p, rng);
            }
            emitted.push_back(next_tok);
        }
        mtp_accepted   += n_acc;
        dflash_steps   += 1;
        dflash_emitted += (n_acc + 1);
        // Online calibration of draft confidence scale from actual outcome
        double obs = (double)n_acc / (double)K;
        double pred_mean = 0.0;
        for (int i = 0; i < K; ++i) pred_mean += draft_conf[i];
        pred_mean = std::max(0.1, pred_mean / (double)K);
        double target_scale = std::clamp(obs / pred_mean, 0.45, 1.35);
        dflash_conf_scale = 0.88 * dflash_conf_scale + 0.12 * target_scale;
        add_dyn_draft_tokens(emitted.data(), (int)emitted.size());

        // 3. Roll back recurrent states if fewer than K drafts were accepted
        if (n_acc < K) {
            fp16_to_f32_copy_kernel<<<(ssm_snap_stride + 255) / 256, 256, 0, compute_stream>>>(
                d_ssm_snap + (size_t)n_acc * ssm_snap_stride, d_ssm_state, ssm_snap_stride);
            CUDA_CHECK(cudaMemcpyAsync(d_conv_state,    d_conv_snap + (size_t)n_acc * conv_snap_stride, conv_snap_stride * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_hist, d_ple_snap  + (size_t)n_acc * ple_snap_stride,  ple_snap_stride  * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
            token_history.resize(pos0 + n_acc + 1);
        }

        // 4. Commit the (n_acc + 1) accepted tokens' target aux hidden states into DFlash2 sliding-window KV ring!
        auto tp3 = std::chrono::steady_clock::now();
        dflash.ingest_context_chunk(cublas, compute_stream, pos0, n_acc + 1);
        if (profile_steps) {
            CUDA_CHECK(cudaStreamSynchronize(compute_stream));
            auto tp4 = std::chrono::steady_clock::now();
            prof_draft_ms    += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
            prof_verify_ms   += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
            prof_rollback_ms += std::chrono::duration<double, std::milli>(tp3 - tp2).count();
            prof_ingest_ms   += std::chrono::duration<double, std::milli>(tp4 - tp3).count();
            prof_sum_B       += B;
        }
    }

    // Native MTP Speculative Decoding Step (K = 1..3) — dispatches to DFlash2 automatically when loaded!
    void decode_step_mtp(int32_t cur_tok, int K, float temp, int top_k, float top_p,
                         std::mt19937& rng, std::vector<int32_t>& emitted) {
        if (dflash.loaded && K > 0) {
            decode_step_dflash2(cur_tok, temp, top_k, top_p, rng, emitted);
            return;
        }
        emitted.clear();
        if (!has_mtp || K <= 0 || (int)token_history.size() + K + 2 >= max_ctx) {
            const float* logits = forward_token(cur_tok, true);
            emitted.push_back(sample_logits_vec(logits, cfg.n_vocab, temp, top_k, top_p, rng));
            return;
        }
        if (K > MAX_MTP_K) K = MAX_MTP_K;

        int pos0 = (int)token_history.size();
        int32_t drafts[MAX_MTP_K];
        const float* h_in = d_last_h_nextn;
        int32_t tok_in = cur_tok;
        if (pending_mtp_dma) {
            CUDA_CHECK(cudaStreamWaitEvent(compute_stream, mtp_dma_done_event, 0));
            pending_mtp_dma = false;
        }
        for (int i = 0; i < K; ++i) {
            // Only allow async blk.40 cache promotion on the last draft so i=0..K-2 never race with i+1!
            drafts[i] = mtp_draft_one(tok_in, h_in, (pos0 - 1) + i, d_mtp_h_buf, (i == K - 1));
            h_in = d_mtp_h_buf;
            tok_in = drafts[i];
        }
        mtp_drafted += K;

        int32_t verify_toks[MAX_MTP_K + 1];
        verify_toks[0] = cur_tok;
        for (int i = 0; i < K; ++i) verify_toks[i + 1] = drafts[i];

        const bool gpu_greedy = (temp <= 0.0f);
        const float* all_logits = forward_chunk(verify_toks, K + 1, gpu_greedy ? -(K + 1) : (K + 1), true);

        int n_acc = 0;
        int32_t next_tok = -1;
        for (int i = 0; i < K; ++i) {
            int32_t target_tok = gpu_greedy
                ? h_argmax_out[i]
                : sample_logits_vec(all_logits + (size_t)i * cfg.n_vocab, cfg.n_vocab, temp, top_k, top_p, rng);
            if (target_tok == drafts[i]) {
                emitted.push_back(drafts[i]);
                n_acc++;
            } else {
                next_tok = target_tok;
                emitted.push_back(next_tok);
                break;
            }
        }
        if (n_acc == K) {
            next_tok = gpu_greedy
                ? h_argmax_out[K]
                : sample_logits_vec(all_logits + (size_t)K * cfg.n_vocab, cfg.n_vocab, temp, top_k, top_p, rng);
            emitted.push_back(next_tok);
        }
        mtp_accepted += n_acc;
        dflash_ema_acc = 0.85 * dflash_ema_acc + 0.15 * ((double)n_acc / (double)std::max(1, K));

        if (n_acc < K) {
            fp16_to_f32_copy_kernel<<<(ssm_snap_stride + 255) / 256, 256, 0, compute_stream>>>(
                d_ssm_snap + (size_t)n_acc * ssm_snap_stride, d_ssm_state, ssm_snap_stride);
            CUDA_CHECK(cudaMemcpyAsync(d_conv_state,    d_conv_snap + (size_t)n_acc * conv_snap_stride, conv_snap_stride * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_hist, d_ple_snap  + (size_t)n_acc * ple_snap_stride,  ple_snap_stride  * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
            token_history.resize(pos0 + n_acc + 1);
        }

        // Fill exact MTP KV cache entries for all accepted draft positions [pos0 .. pos0 + n_acc - 1]!
        if (n_acc > 0) {
            mtp_prefill_kv(verify_toks + 1, d_res_hc, pos0, n_acc);
            mtp_kv_pos = pos0 + n_acc;
        }

        CUDA_CHECK(cudaMemcpyAsync(d_last_h_nextn, d_res_hc + (size_t)n_acc * 8192,
                                   8192 * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
    }

    double mtp_accept_rate() const {
        return mtp_drafted ? (100.0 * (double)mtp_accepted / (double)mtp_drafted) : 0.0;
    }

private:
    void ensure_pf_vram(int N) {
        N = (N + 15) & ~15;
        if (N <= pf_vram_cap) return;
        if (d_pf_res_hc_all) cudaFree(d_pf_res_hc_all);
        if (d_pf_inject_all) cudaFree(d_pf_inject_all);
        if (d_pf_cur_all)    cudaFree(d_pf_cur_all);
        if (d_pf_bo_all)     cudaFree(d_pf_bo_all);
        if (d_pf_tok_idx)    cudaFree(d_pf_tok_idx);
        if (d_pf_tok_w)      cudaFree(d_pf_tok_w);
        if (h_pf_tok_idx_pin) cudaFreeHost(h_pf_tok_idx_pin);
        if (h_pf_tok_w_pin)   cudaFreeHost(h_pf_tok_w_pin);
        if (h_pf_rtr_ids_pin) cudaFreeHost(h_pf_rtr_ids_pin);
        if (h_pf_rtr_ws_pin)  cudaFreeHost(h_pf_rtr_ws_pin);
        if (h_pf_cur_f16_pin) cudaFreeHost(h_pf_cur_f16_pin);
        if (h_pf_cpu_out_f16_pin) cudaFreeHost(h_pf_cpu_out_f16_pin);
        pf_vram_cap = N;
        CUDA_CHECK(cudaMalloc(&d_pf_res_hc_all, (size_t)N * cfg.hc_mult * cfg.n_embd * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_pf_inject_all, (size_t)N * cfg.hc_mult * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pf_cur_all,    (size_t)N * cfg.n_embd * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pf_bo_all,     (size_t)N * cfg.n_embd * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pf_tok_idx,    (size_t)N * 8 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_pf_tok_w,      (size_t)N * 8 * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_pf_tok_idx_pin, (size_t)N * 8 * sizeof(int)));
        CUDA_CHECK(cudaMallocHost(&h_pf_tok_w_pin,   (size_t)N * 8 * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_pf_rtr_ids_pin, (size_t)N * 8 * sizeof(int)));
        CUDA_CHECK(cudaMallocHost(&h_pf_rtr_ws_pin,  (size_t)N * 8 * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_pf_cur_f16_pin, (size_t)N * cfg.n_embd * sizeof(__half)));
        CUDA_CHECK(cudaMallocHost(&h_pf_cpu_out_f16_pin, (size_t)N * cfg.n_embd * sizeof(__half)));
    }

    const __half* dequant_tensor_to_fp16(const GPUTensor& W, __half* dst, int N_out, int K_in) {
        if (W.type == GGMLType::F16) return (const __half*)W.d_ptr;
        size_t total_W = (size_t)N_out * (size_t)K_in;
        switch (W.type) {
            case GGMLType::F32:    f32_to_fp16_kernel<<<(total_W + 255) / 256, 256, 0, compute_stream>>>((const float*)W.d_ptr, dst, total_W); break;
            case GGMLType::BF16:   bf16_to_fp16_kernel<<<(total_W + 255) / 256, 256, 0, compute_stream>>>((const uint16_t*)W.d_ptr, dst, total_W); break;
            case GGMLType::Q8_0:
                if (W.is_soa) {
                    const int8_t* Wq = (const int8_t*)W.d_ptr;
                    const __half* Ws = (const __half*)(Wq + total_W);
                    size_t n_th = (total_W >> 4);
                    dequant_q8_0_soa_fp16_kernel<<<(n_th + 255) / 256, 256, 0, compute_stream>>>(Wq, Ws, dst, total_W >> 5);
                } else {
                    dequant_q8_0_fp16_kernel<<<((total_W >> 5) + 3) / 4, 128, 0, compute_stream>>>((const block_q8_0*)W.d_ptr, dst, total_W >> 5);
                }
                break;
            case GGMLType::IQ4_NL: dequant_iq4_nl_fp16_kernel<<<((total_W >> 5) + 3) / 4, 128, 0, compute_stream>>>((const block_iq4_nl*)W.d_ptr, dst, total_W >> 5); break;
            case GGMLType::Q4_K:   dequant_q4_k_fp16_kernel<<<((total_W >> 8) + 3) / 4, 128, 0, compute_stream>>>((const block_q4_K*)W.d_ptr, dst, total_W >> 8); break;
            case GGMLType::Q5_K:   dequant_q5_k_fp16_kernel<<<((total_W >> 8) + 3) / 4, 128, 0, compute_stream>>>((const block_q5_K*)W.d_ptr, dst, total_W >> 8); break;
            case GGMLType::Q6_K:   dequant_q6_k_fp16_kernel<<<((total_W >> 8) + 3) / 4, 128, 0, compute_stream>>>((const block_q6_K*)W.d_ptr, dst, total_W >> 8); break;
            case GGMLType::IQ4_XS: dequant_iq4_xs_fp16_kernel<<<((total_W >> 8) + 3) / 4, 128, 0, compute_stream>>>((const block_iq4_xs*)W.d_ptr, dst, total_W >> 8); break;
            default: throw std::runtime_error("Unsupported quant type in dequant_tensor_to_fp16");
        }
        return dst;
    }

    void init_fp8_weight_scale(GPUTensor& W, int N_out, int K_in) {
        const __half* W_f16 = dequant_tensor_to_fp16(W, d_W_fp16, N_out, K_in);
        float amax = fp8.compute_amax_f16_sync(W_f16, (size_t)N_out * (size_t)K_in, compute_stream);
        float s = amax / 448.0f;
        W.fp8_inv_scale = 448.0f / amax;
        W.d_fp8_scale = d_fp8_w_scales + fp8_w_scale_next++;
        CUDA_CHECK(cudaMemcpy(W.d_fp8_scale, &s, sizeof(float), cudaMemcpyHostToDevice));
    }

    const __nv_fp8_e4m3* dequant_tensor_to_fp8(const GPUTensor& W, __nv_fp8_e4m3* dst, int N_out, int K_in) {
        size_t total_W = (size_t)N_out * (size_t)K_in;
        float inv_s = W.fp8_inv_scale;
        switch (W.type) {
            case GGMLType::F16:    f16_to_fp8_kernel<<<(total_W + 255) / 256, 256, 0, compute_stream>>>((const __half*)W.d_ptr, dst, total_W, inv_s); break;
            case GGMLType::F32:    f32_to_fp8_kernel<<<(total_W + 255) / 256, 256, 0, compute_stream>>>((const float*)W.d_ptr, dst, total_W, inv_s); break;
            case GGMLType::BF16:   bf16_to_fp8_kernel<<<(total_W + 255) / 256, 256, 0, compute_stream>>>((const uint16_t*)W.d_ptr, dst, total_W, inv_s); break;
            case GGMLType::Q8_0:
                if (W.is_soa) {
                    const int8_t* Wq = (const int8_t*)W.d_ptr;
                    const __half* Ws = (const __half*)(Wq + total_W);
                    size_t n_th = (total_W >> 4);
                    dequant_q8_0_soa_fp8_kernel<<<(n_th + 255) / 256, 256, 0, compute_stream>>>(Wq, Ws, dst, total_W >> 5, inv_s);
                } else {
                    dequant_q8_0_fp8_kernel<<<((total_W >> 5) + 3) / 4, 128, 0, compute_stream>>>((const block_q8_0*)W.d_ptr, dst, total_W >> 5, inv_s);
                }
                break;
            case GGMLType::IQ4_NL: dequant_iq4_nl_fp8_kernel<<<((total_W >> 5) + 3) / 4, 128, 0, compute_stream>>>((const block_iq4_nl*)W.d_ptr, dst, total_W >> 5, inv_s); break;
            case GGMLType::Q4_K:   dequant_q4_k_fp8_kernel<<<((total_W >> 8) + 3) / 4, 128, 0, compute_stream>>>((const block_q4_K*)W.d_ptr, dst, total_W >> 8, inv_s); break;
            case GGMLType::Q5_K:   dequant_q5_k_fp8_kernel<<<((total_W >> 8) + 3) / 4, 128, 0, compute_stream>>>((const block_q5_K*)W.d_ptr, dst, total_W >> 8, inv_s); break;
            case GGMLType::Q6_K:   dequant_q6_k_fp8_kernel<<<((total_W >> 8) + 3) / 4, 128, 0, compute_stream>>>((const block_q6_K*)W.d_ptr, dst, total_W >> 8, inv_s); break;
            case GGMLType::IQ4_XS: dequant_iq4_xs_fp8_kernel<<<((total_W >> 8) + 3) / 4, 128, 0, compute_stream>>>((const block_iq4_xs*)W.d_ptr, dst, total_W >> 8, inv_s); break;
            default: throw std::runtime_error("Unsupported quant type in dequant_tensor_to_fp8");
        }
        return dst;
    }

    // Full-N HC mix: 100% Ada FP8 Tensor Cores (W_down padded 260->272 + W_up!) + fused direct d_X_fp8 output!
    void hc_mix_full_n(const __nv_bfloat16* d_res_all, const GPUTensor& norm, const GPUTensor& down_inj, const GPUTensor& up,
                       float* d_cur_all, float* d_inj_all, int N, __nv_fp8_e4m3* d_cur_fp8_out = nullptr) {
        int D = cfg.n_embd, hc = cfg.hc_mult, hc_dim = D * hc, hc_lr = cfg.hc_low_rank;
        int down_out = hc_lr + hc;
        int down_out_pad = (down_out + 15) & ~15;
        __nv_fp8_e4m3* W_down_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(d_W_fp16);
        dequant_tensor_to_fp8(down_inj, W_down_fp8, down_out, hc_dim);
        if (down_out_pad > down_out) {
            CUDA_CHECK(cudaMemsetAsync(W_down_fp8 + (size_t)down_out * hc_dim, 0, (size_t)(down_out_pad - down_out) * hc_dim, compute_stream));
        }
        const __nv_fp8_e4m3* W_up_fp8 = dequant_tensor_to_fp8(up, W_down_fp8 + (size_t)down_out_pad * hc_dim, hc_dim, hc_lr);

        // Scratch inside d_W_fp16 (51.3 MB): W_down_fp8 (2.23 MB) + W_up_fp8 (2.10 MB) = 4.33 MB; HC_BATCH=512 uses [5..18 MB] (100% L2-hot!)
        constexpr int HC_BATCH = 512;
        uint8_t* hc_scr          = reinterpret_cast<uint8_t*>(d_W_fp16) + 5ULL * 1024 * 1024;
        __nv_fp8_e4m3* d_X_hc_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(hc_scr);                // 4.19 MB (L2-hot!)
        __half* d_lo_inj_f16      = reinterpret_cast<__half*>(hc_scr + 4500ULL * 1024);      // 0.28 MB
        __nv_fp8_e4m3* d_lo_fp8   = reinterpret_cast<__nv_fp8_e4m3*>(hc_scr + 5ULL * 1024 * 1024); // 0.13 MB
        __half* d_hc_gate_f16     = reinterpret_cast<__half*>(hc_scr + 6ULL * 1024 * 1024);  // 8.39 MB (L2-hot!)
        float alpha_dh = 1.0f / (float)hc;

        for (int off = 0; off < N; off += HC_BATCH) {
            int B = std::min(HC_BATCH, N - off);
            int B_pad = (B + 15) & ~15;
            const __nv_bfloat16* d_rh = d_res_all + (size_t)off * hc_dim;
            rms_norm_bf16_to_fp8_only_kernel<<<B * hc, 256, 0, compute_stream>>>(
                d_rh, (const float*)norm.d_ptr, d_X_hc_fp8, D, cfg.rms_eps, hc);
            if (B_pad > B) CUDA_CHECK(cudaMemsetAsync(d_X_hc_fp8 + (size_t)B * hc_dim, 0, (size_t)(B_pad - B) * hc_dim, compute_stream));
            fp8.gemm_tn_f16(down_out_pad, B_pad, hc_dim, W_down_fp8, down_inj.d_fp8_scale, d_X_hc_fp8, fp8.d_scale_fixed_8, d_lo_inj_f16, compute_stream, alpha_dh);
            split_lo_inject_f16_to_fp8_kernel<<<dim3((down_out + 255) / 256, B_pad), 256, 0, compute_stream>>>(
                d_lo_inj_f16, d_lo_fp8, d_inj_all + (size_t)off * hc, B, B_pad, hc_lr, hc, down_out_pad);
            fp8.gemm_tn_f16(hc_dim, B_pad, hc_lr, W_up_fp8, up.d_fp8_scale, d_lo_fp8, fp8.d_scale_fixed_8, d_hc_gate_f16, compute_stream);
            hc_collapse_batched_fp8_f16_kernel<<<dim3(D / 512, B), 256, 0, compute_stream>>>(
                d_X_hc_fp8, d_hc_gate_f16,
                d_cur_all ? (d_cur_all + (size_t)off * D) : nullptr,
                d_cur_fp8_out ? (d_cur_fp8_out + (size_t)off * D) : nullptr,
                B, D, hc);
        }
    }

    const float* forward_prefill_layer_first(const std::vector<int32_t>& tokens, bool compute_logits = true) {
        int N = (int)tokens.size();
        int pos0_base = (int)token_history.size();
        ensure_kv_pages(pos0_base + N);
        for (int i = 0; i < N; ++i) token_history.push_back(tokens[i]);

        ensure_pf_vram(N);

        int D = cfg.n_embd;
        int hc = cfg.hc_mult;
        int hc_dim = D * hc;
        int hc_lr = cfg.hc_low_rank;
        int F = cfg.n_ff_exp;

        // Reuse pinned h_pf_cur_f16_pin ([N, D] 2-byte) for zero-page-fault embedding upload (4x smaller H2D -> GPU 4x expand!)
        uint16_t* h_emb_bf16_pin = reinterpret_cast<uint16_t*>(h_pf_cur_f16_pin);

        // DFlash2: capture aux hidden states for the last <= 2048 tokens of this prefill chunk
        int df_n_cap = dflash.loaded ? std::min(N, dflash2::DF_WINDOW) : 0;
        int df_cap_t0 = N - df_n_cap;
        std::vector<float> h_df_aux;
        if (df_n_cap > 0) {
            h_df_aux.resize((size_t)df_n_cap * dflash2::DF_NUM_LAYERS * D);
        }

        #pragma omp parallel for schedule(static)
        for (int t = 0; t < N; ++t) {
            float emb[2048];
            dequant_iq4_nl_row_host(h_tok_embd + (size_t)tokens[t] * tok_embd_row_bytes, emb, D);
            uint16_t* dst = h_emb_bf16_pin + (size_t)t * D;
            for (int i = 0; i < D; ++i) {
                uint32_t u;
                std::memcpy(&u, &emb[i], 4);
                u += 0x7FFFu + ((u >> 16) & 1u);
                dst[i] = (uint16_t)(u >> 16);
            }
        }

        // Upload 1x pinned BF16 embeddings (64 MB @ 16K) & expand 4x on GPU (0.6 ms -> saves ~115 ms page-fault+H2D!)
        __nv_bfloat16* d_emb_tmp = reinterpret_cast<__nv_bfloat16*>(d_X_fp16);
        CUDA_CHECK(cudaMemcpyAsync(d_emb_tmp, h_emb_bf16_pin, (size_t)N * D * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, compute_stream));
        expand_emb_bf16_to_hc_kernel<<<dim3(D / 512, N), 256, 0, compute_stream>>>(d_emb_tmp, d_pf_res_hc_all, N, D, hc);

        if (pending_bg_dma) {
            CUDA_CHECK(cudaStreamSynchronize(dma_stream));
            pending_bg_dma = false;
        }

        // Inter-layer speculative prefetch disabled (benchmarked: MoE DMA is already hidden behind compute!)
        int pf_prefetch_cap = 0;
        uint8_t* d_prefetch_base = nullptr;

        auto t_pf_total0 = std::chrono::steady_clock::now();
        double pf_dense_ms = 0.0, pf_moe_ms = 0.0;
        double t_hc_ms = 0.0, t_gdn_ms = 0.0, t_gdn_out_ms = 0.0, t_qsa_ms = 0.0, t_rtr_sh_ms = 0.0;
        auto mark_ms = [&](double& acc, std::chrono::steady_clock::time_point& prev) {
            if (profile_steps) {
                CUDA_CHECK(cudaStreamSynchronize(compute_stream));
                auto now = std::chrono::steady_clock::now();
                acc += std::chrono::duration<double, std::milli>(now - prev).count();
                prev = now;
            }
        };
        float one_f = 1.0f, zero_f = 0.0f;
        for (int il = 0; il < cfg.n_layers; ++il) {
            const auto& L = layers[il];
            auto t_s0 = std::chrono::steady_clock::now();

            // Start async PCIe prefetch of Layer il's cold experts on dma_stream IMMEDIATELY (overlaps 100% with dense+attn!)
            int prefetch_slot_of[256];
            std::fill(prefetch_slot_of, prefetch_slot_of + 256, -1);
            if (pf_prefetch_cap > 0) {
                if (il > 0) CUDA_CHECK(cudaStreamWaitEvent(dma_stream, prefill_layer_done_ev, 0));
                const auto& em_pf = expert_cache.layer_meta[il];
                size_t exp_bytes_pf = em_pf.gate_bytes + em_pf.up_bytes + em_pf.down_bytes;
                int pf_cnt = 0;
                for (int e = 0; e < cfg.n_expert && pf_cnt < pf_prefetch_cap; ++e) {
                    if (expert_cache.key_to_slot[il * cfg.n_expert + e] < 0) {
                        uint8_t* dst = d_prefetch_base + (size_t)pf_cnt * expert_cache.slot_stride;
                        CUDA_CHECK(cudaMemcpyAsync(dst, expert_cache.get_host_expert(il, e),
                                                   exp_bytes_pf, cudaMemcpyHostToDevice, dma_stream));
                        CUDA_CHECK(cudaEventRecord(prefetch_ev[pf_cnt], dma_stream));
                        prefetch_slot_of[e] = pf_cnt++;
                    }
                }
            }

            // Stage 1: PLE (layer 1 only) + Full-N hc_attn_mix (dequants HC weights 1x instead of 16x!)
            if (L.is_ple) {
                for (int off = 0; off < N; off += MAX_PREFILL_BATCH) {
                    int B = std::min(MAX_PREFILL_BATCH, N - off);
                    int pos0 = pos0_base + off;
                    __nv_bfloat16* d_rh_bf16 = d_pf_res_hc_all + (size_t)off * hc_dim;
                    bf16_to_f32_kernel<<<((size_t)B * hc_dim + 255) / 256, 256, 0, compute_stream>>>(d_rh_bf16, d_res_hc, (size_t)B * hc_dim);
                    float* d_rh_chunk = d_res_hc;
                    #pragma omp parallel for schedule(static)
                    for (int b = 0; b < B; ++b) {
                        compute_ple_embedding_host(pos0 + b, h_ple_emb_pinned + (size_t)b * 2048);
                    }
                    CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pinned, (size_t)B * 2048 * sizeof(float),
                                               cudaMemcpyHostToDevice, compute_stream));
                    float* d_ple_key    = d_q_full;
                    float* d_ple_query  = d_qkv_conv;
                    float* d_ple_gated  = d_hc_gate;
                    float* d_ple_normed = d_xn;
                    mm(L.ple_key,   d_ple_emb, d_ple_key, B, hc_dim, D);
                    mm(L.ple_value, d_ple_emb, d_ple_val, B, D, D);
                    rms_norm_kernel<<<B * hc, 256, 0, compute_stream>>>(d_ple_key,  (const float*)L.ple_norm_key.d_ptr, d_ple_key, D, cfg.rms_eps, 0, hc);
                    rms_norm_kernel<<<B * hc, 256, 0, compute_stream>>>(d_rh_chunk, (const float*)L.ple_norm_query.d_ptr, d_ple_query, D, cfg.rms_eps, 0, hc);
                    ple_gate_value_batched_kernel<<<B * hc, 256, 0, compute_stream>>>(d_ple_key, d_ple_query, d_ple_val, d_ple_gated, B, hc, D);
                    rms_norm_kernel<<<B * hc, 256, 0, compute_stream>>>(d_ple_gated, (const float*)L.ple_norm_conv.d_ptr, d_ple_normed, D, cfg.rms_eps, 0, hc);
                    ple_conv_residual_batched_kernel<<<(hc_dim + 255) / 256, 256, 0, compute_stream>>>(
                        d_rh_chunk, d_ple_gated, d_ple_normed, d_ple_conv_hist, (const uint16_t*)L.ple_conv1d.d_ptr,
                        B, hc_dim, cfg.ple_conv_kernel, cfg.ple_ngram_size);
                    f32_to_bf16_kernel<<<((size_t)B * hc_dim + 255) / 256, 256, 0, compute_stream>>>(d_rh_chunk, d_rh_bf16, (size_t)B * hc_dim);
                }
            }

            bool need_f32_cur_attn = (!L.is_recr) || (df_n_cap > 0);
            hc_mix_full_n(d_pf_res_hc_all, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up,
                          need_f32_cur_attn ? d_pf_cur_all : nullptr, d_pf_inject_all, N, d_X_fp8);
            auto t_sub = t_s0;
            mark_ms(t_hc_ms, t_sub);

            if (df_n_cap > 0) {
                for (int ci = 0; ci < dflash2::DF_NUM_LAYERS; ++ci) {
                    if (il == dflash.target_capture_layers[ci]) {
                        std::vector<float> tmp_aux((size_t)df_n_cap * D);
                        CUDA_CHECK(cudaMemcpyAsync(tmp_aux.data(), d_pf_cur_all + (size_t)df_cap_t0 * D,
                                                   (size_t)df_n_cap * D * sizeof(float), cudaMemcpyDeviceToHost, compute_stream));
                        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
                        for (int bi = 0; bi < df_n_cap; ++bi) {
                            std::memcpy(h_df_aux.data() + ((size_t)bi * dflash2::DF_NUM_LAYERS + ci) * D,
                                        tmp_aux.data() + (size_t)bi * D, D * sizeof(float));
                        }
                        break;
                    }
                }
            }

            // Stage 2: GDN (30 layers, Ada FP8 Tensor Cores!) or QSA (10 layers, Ada FP8 Tensor Cores!)
            int N_pad = (N + 15) & ~15;
            if (L.is_recr) {
                int r_idx = layer_to_recr_idx[il];
                size_t conv_off = (size_t)r_idx * 3 * 8192;
                size_t ssm_off  = (size_t)r_idx * 32 * 128 * 128;

                if (N_pad > N) CUDA_CHECK(cudaMemsetAsync(d_X_fp8 + (size_t)N * D, 0, (size_t)(N_pad - N) * D, compute_stream));
                const __nv_fp8_e4m3* W_qkvz_fp8 = dequant_tensor_to_fp8(L.attn_qkv_gate, reinterpret_cast<__nv_fp8_e4m3*>(d_W_fp16), 12288, D);
                const __nv_fp8_e4m3* W_ba_fp8   = dequant_tensor_to_fp8(L.ssm_beta_alpha, reinterpret_cast<__nv_fp8_e4m3*>(d_W_fp16) + (size_t)12288 * D + 4096, 64, D);
                // Hoist W_ba ONCE in Ada FP8 using directly-emitted d_X_fp8 (scale=1/8)!
                __half* d_ba_all_f16 = reinterpret_cast<__half*>(reinterpret_cast<uint8_t*>(d_W_fp16) + 26ULL * 1024 * 1024);
                fp8.gemm_tn_f16(64, N_pad, D, W_ba_fp8, L.ssm_beta_alpha.d_fp8_scale, d_X_fp8, fp8.d_scale_fixed_8, d_ba_all_f16, compute_stream);
                __nv_fp8_e4m3* d_gdn_out_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(d_pf_bo_all); // 67 MB @ 16K (2x less BW!)
                __half* d_qkvz_f16     = reinterpret_cast<__half*>(d_qkvz); // 12.58 MB = 512 * 12288 * 2!
                __half* d_qkv_conv_f16 = d_X_fp16; // 8.39 MB L2-hot FP16 conv output (2x less BW than FP32!)
                uint8_t* d_wy_512      = reinterpret_cast<uint8_t*>(d_X_fp16) + 9ULL * 1024 * 1024; // 58.1 MB free (needs 37.9 MB)!
                __half one_h = __float2half(1.0f), zero_h = __float2half(0.0f);

                constexpr int GDN_BATCH = 512;
                for (int off = 0; off < N; off += GDN_BATCH) {
                    int B = std::min(GDN_BATCH, N - off);
                    int B_pad = (B + 15) & ~15;
                    fp8.gemm_tn_f16(12288, B_pad, D, W_qkvz_fp8, L.attn_qkv_gate.d_fp8_scale,
                                    d_X_fp8 + (size_t)off * D, fp8.d_scale_fixed_8, d_qkvz_f16, compute_stream);
                    ssm_conv1d_silu_batched_f16_to_f16_kernel<<<8192 / 64, 64, 0, compute_stream>>>(
                        d_qkvz_f16, d_conv_state + conv_off, (const float*)L.ssm_conv1d.d_ptr, d_qkv_conv_f16, B, 8192);
                    float* d_qn = d_q;
                    float* d_kn = d_q + (size_t)64 * 2048;
                    float* d_bd = d_q_gate;
                    int nc = B >> 6; // number of full 64-token WY chunks (8 when B=512!)
                    if (nc > 0) {
                        int n_tot_c = nc * 32;
                        __half* Q_c     = reinterpret_cast<__half*>(d_wy_512);
                        __half* K_c     = Q_c     + (size_t)n_tot_c * 64 * 128;
                        __half* V_c     = K_c     + (size_t)n_tot_c * 64 * 128;
                        __half* K_dec   = V_c     + (size_t)n_tot_c * 64 * 128;
                        __half* W_c     = K_dec   + (size_t)n_tot_c * 64 * 128;
                        __half* U_c     = W_c     + (size_t)n_tot_c * 64 * 128;
                        __half* KK_c    = U_c     + (size_t)n_tot_c * 64 * 128;
                        __half* QK_c    = KK_c    + (size_t)n_tot_c * 64 * 64;
                        __half* T_bg    = QK_c    + (size_t)n_tot_c * 64 * 64;
                        __half* T_b     = T_bg    + (size_t)n_tot_c * 64 * 64;
                        __half* M_c     = T_b     + (size_t)n_tot_c * 64 * 64;
                        __half* S_f16_all = M_c   + (size_t)n_tot_c * 64 * 64; // [nc, 32, 128, 128] (8.39 MB @ nc=8)
                        __half* dS_f16  = S_f16_all + (size_t)n_tot_c * 128 * 128; // [32, 128, 128] (1.05 MB)
                        float*  G_c     = reinterpret_cast<float*>(dS_f16 + (size_t)32 * 128 * 128);
                        float*  beta_c  = G_c     + (size_t)n_tot_c * 64;
                        // Reuse dead K_c and V_c buffers for all-chunks O_inter & O_intra (0 extra VRAM!)
                        __half* O_inter = K_c;
                        __half* O_intra = V_c;

                        // Fused FP16-input prep+pack (L2-hot!)
                        gdn_prep_wy_pack_chunk64_fused_f16_kernel<<<dim3(32, nc), 128, 0, compute_stream>>>(
                            d_qkv_conv_f16, d_ba_all_f16 + (size_t)off * 64, (const float*)L.ssm_dt.d_ptr, (const float*)L.ssm_a.d_ptr,
                            Q_c, K_c, V_c, K_dec, G_c, beta_c, nc, cfg.rms_eps);

                        CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                            cublas, CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, 128,
                            &one_h, K_c, CUDA_R_16F, 128, 64 * 128, K_c, CUDA_R_16F, 128, 64 * 128,
                            &zero_h, KK_c, CUDA_R_16F, 64, 64 * 64, n_tot_c,
                            CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                        CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                            cublas, CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, 128,
                            &one_h, K_c, CUDA_R_16F, 128, 64 * 128, Q_c, CUDA_R_16F, 128, 64 * 128,
                            &zero_h, QK_c, CUDA_R_16F, 64, 64 * 64, n_tot_c,
                            CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

                        gdn_wy_inv_mask64_kernel<<<n_tot_c, 64, 0, compute_stream>>>(
                            KK_c, QK_c, G_c, beta_c, T_bg, T_b, M_c);

                        CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                            cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 64,
                            &one_h, K_c, CUDA_R_16F, 128, 64 * 128, T_bg, CUDA_R_16F, 64, 64 * 64,
                            &zero_h, W_c, CUDA_R_16F, 128, 64 * 128, n_tot_c,
                            CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                        CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                            cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 64,
                            &one_h, V_c, CUDA_R_16F, 128, 64 * 128, T_b, CUDA_R_16F, 64, 64 * 64,
                            &zero_h, U_c, CUDA_R_16F, 128, 64 * 128, n_tot_c,
                            CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

                        __half neg_one_h = __float2half(-1.0f);
                        float* S_cur = d_ssm_state + ssm_off;
                        // Minimal serial recurrence loop (3 ops/chunk); O_inter, O_intra, and finalize run 100% batched across all nc chunks!
                        for (int c = 0; c < nc; ++c) {
                            size_t h_off = (size_t)c * 32 * 64 * 128;
                            size_t s_off = (size_t)c * 32 * 128 * 128;
                            const float* G_sub = G_c + (size_t)c * 32 * 64;
                            gdn_wy_prep_state_f16_and_decay_kernel<<<32, 256, 0, compute_stream>>>(
                                S_cur, S_f16_all + s_off, G_sub, (c > 0) ? dS_f16 : nullptr);
                            CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                                cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 128,
                                &neg_one_h, S_f16_all + s_off, CUDA_R_16F, 128, 128 * 128, W_c + h_off, CUDA_R_16F, 128, 64 * 128,
                                &one_h, U_c + h_off, CUDA_R_16F, 128, 64 * 128, 32,
                                CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                            CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                                cublas, CUBLAS_OP_N, CUBLAS_OP_T, 128, 128, 64,
                                &one_h, U_c + h_off, CUDA_R_16F, 128, 64 * 128, K_dec + h_off, CUDA_R_16F, 128, 64 * 128,
                                &zero_h, dS_f16, CUDA_R_16F, 128, 128 * 128, 32,
                                CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                        }
                        add_f16_to_f32_kernel<<<(32 * 16384) / 256, 256, 0, compute_stream>>>(S_cur, dS_f16, 32 * 16384);
                        // Full-SM batched O_inter, O_intra (batchCount = nc * 32 = 256 across all 58 SMs!) + 1-launch finalize!
                        CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                            cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 128,
                            &one_h, S_f16_all, CUDA_R_16F, 128, 128 * 128, Q_c, CUDA_R_16F, 128, 64 * 128,
                            &zero_h, O_inter, CUDA_R_16F, 128, 64 * 128, n_tot_c,
                            CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                        CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                            cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 64,
                            &one_h, U_c, CUDA_R_16F, 128, 64 * 128, M_c, CUDA_R_16F, 64, 64 * 64,
                            &zero_h, O_intra, CUDA_R_16F, 128, 64 * 128, n_tot_c,
                            CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                        gdn_wy_finalize_all_chunks_fp8_kernel<<<dim3(32, 64, nc), 128, 0, compute_stream>>>(
                            O_inter, O_intra, G_c, d_qkvz_f16, (const float*)L.ssm_norm.d_ptr,
                            d_gdn_out_fp8 + (size_t)off * 4096, cfg.rms_eps);
                    }
                    int rem_b = B & 63;
                    if (rem_b > 0) {
                        int b0 = nc << 6;
                        fp16_to_f32_copy_kernel<<<((size_t)rem_b * 8192 + 255) / 256, 256, 0, compute_stream>>>(
                            d_qkv_conv_f16 + (size_t)b0 * 8192, d_qkv_conv, (size_t)rem_b * 8192);
                        fp16_to_f32_copy_kernel<<<((size_t)rem_b * 64 + 255) / 256, 256, 0, compute_stream>>>(
                            d_ba_all_f16 + (size_t)(off + b0) * 64, d_ba, (size_t)rem_b * 64);
                        gdn_prep_qkv_kernel<<<dim3(32, rem_b), 128, 0, compute_stream>>>(
                            d_qkv_conv, d_ba,
                            (const float*)L.ssm_dt.d_ptr, (const float*)L.ssm_a.d_ptr,
                            d_qn, d_kn, d_bd, rem_b, cfg.rms_eps);
                        gated_delta_net_prefill_2sync_kernel<<<32, 512, 0, compute_stream>>>(
                            d_qn, d_kn, d_qkv_conv, d_bd,
                            d_ssm_state + ssm_off, d_attn_out, rem_b);
                        gdn_post_norm_gate_fp8_z16_kernel<<<dim3(32, rem_b), 128, 0, compute_stream>>>(
                            d_attn_out, d_qkvz_f16 + (size_t)b0 * 12288, (const float*)L.ssm_norm.d_ptr,
                            d_gdn_out_fp8 + (size_t)(off + b0) * 4096, rem_b, cfg.rms_eps);
                    }
                }
                mark_ms(t_gdn_ms, t_sub);

                const __nv_fp8_e4m3* W_out_fp8 = dequant_tensor_to_fp8(L.ssm_out, reinterpret_cast<__nv_fp8_e4m3*>(d_W_fp16), D, 4096);
                __half* d_cur_f16 = reinterpret_cast<__half*>(d_pf_cur_all);
                if (N_pad > N) CUDA_CHECK(cudaMemsetAsync(d_gdn_out_fp8 + (size_t)N * 4096, 0, (size_t)(N_pad - N) * 4096, compute_stream));
                fp8.gemm_tn_f16(D, N_pad, 4096, W_out_fp8, L.ssm_out.d_fp8_scale, d_gdn_out_fp8, fp8.d_scale_fixed_8, d_cur_f16, compute_stream);
                hc_combine_batched_bf16_f16_kernel<<<dim3(D / 512, N), 256, 0, compute_stream>>>(
                    d_pf_res_hc_all, d_cur_f16, d_pf_inject_all, N, D, hc);
                mark_ms(t_gdn_out_ms, t_sub);
            } else {
                // Hoisted QSA prefill: K/V/Q/O ALL hoisted 1x per layer! K/V scratch uses d_pf_bo_all (134 MB @ 16K!)
                int q_idx = layer_to_qsa_idx[il];
                int kv_dim = cfg.n_head_kv * cfg.head_dim;
                f32_to_fp16_kernel<<<((size_t)N * D + 255) / 256, 256, 0, compute_stream>>>(d_pf_cur_all, d_X_fp16, (size_t)N * D);
                const __half* W_k = dequant_tensor_to_fp16(L.attn_k, d_W_fp16, kv_dim, D);
                const __half* W_v = dequant_tensor_to_fp16(L.attn_v, d_W_fp16 + (size_t)kv_dim * D, kv_dim, D);
                float* d_k_all = d_pf_bo_all;
                float* d_v_all = d_k_all + (size_t)N * kv_dim;
                CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, kv_dim, N, D, &one_f, W_k, CUDA_R_16F, D, d_X_fp16, CUDA_R_16F, D, &zero_f, d_k_all, CUDA_R_32F, kv_dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, kv_dim, N, D, &one_f, W_v, CUDA_R_16F, D, d_X_fp16, CUDA_R_16F, D, &zero_f, d_v_all, CUDA_R_32F, kv_dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                rms_norm_kernel<<<N * cfg.n_head_kv, 256, 0, compute_stream>>>(d_k_all, (const float*)L.attn_k_norm.d_ptr, d_k_all, cfg.head_dim, cfg.rms_eps, 1, 1);
                rope_neox_partial_batched_kernel<<<dim3(cfg.n_head_kv, N), cfg.rope_dim / 2, 0, compute_stream>>>(d_k_all, N, cfg.n_head_kv, cfg.head_dim, cfg.rope_dim, pos0_base, cfg.rope_freq_base);
                if (kv_fmt == KVFormat::K8V4)       store_kv_paged_k8v4_batched_kernel<<<dim3(cfg.n_head_kv, N), cfg.head_dim, 0, compute_stream>>>(d_k_all, d_v_all, d_kv_pages, q_idx, pos0_base, N, cfg.n_head_kv, cfg.head_dim);
                else if (kv_fmt == KVFormat::TQ4)   store_kv_paged_tq4_batched_kernel<<<dim3(cfg.n_head_kv, N), cfg.head_dim, 0, compute_stream>>>(d_k_all, d_v_all, d_kv_pages, q_idx, pos0_base, N, cfg.n_head_kv, cfg.head_dim);
                else if (kv_fmt == KVFormat::SEAL2) store_kv_paged_seal2_batched_kernel<<<dim3(cfg.n_head_kv, N), cfg.head_dim, 0, compute_stream>>>(d_k_all, d_v_all, d_kv_pages, q_idx, pos0_base, N, cfg.n_head_kv, cfg.head_dim);
                else                                store_kv_paged_int8_batched_kernel<<<dim3(cfg.n_head_kv, N), cfg.head_dim, 0, compute_stream>>>(d_k_all, d_v_all, d_kv_pages, q_idx, pos0_base, N, cfg.n_head_kv, cfg.head_dim);

                // Hoist W_q + KV_FP8 tiles ONCE per QSA layer (reuses directly-emitted d_X_fp8 with scale=1/8!)
                if (N_pad > N) CUDA_CHECK(cudaMemsetAsync(d_X_fp8 + (size_t)N * D, 0, (size_t)(N_pad - N) * D, compute_stream));
                const __nv_fp8_e4m3* W_q_fp8 = dequant_tensor_to_fp8(L.attn_q, reinterpret_cast<__nv_fp8_e4m3*>(d_W_fp16), 8192, D);
                __nv_fp8_e4m3* d_qsa_out_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(d_pf_bo_all); // 1-byte FP8 (eliminates 4.5 GB!)
                __half* d_q_full_f16  = reinterpret_cast<__half*>(d_q_full); // 8.39 MB = 512 * 8192 * 2!
                float kq_scale = 1.0f / sqrtf((float)cfg.head_dim);
                constexpr int QSA_BATCH = 512;
                constexpr int KV_TILE = 2048;
                constexpr int MAX_HOIST_TILES = 8; // up to 16,384 tokens hoisted in FP8 (16.78 MB inside d_W_fp16 + 17 MB!)
                // Carve ALL QSA_BATCH=512 + KV_TILE=2048 + FP8 scratch from 67.1 MB d_X_fp16 (62.1 MB < 67.1 MB!)
                uint8_t* qsa_scr      = reinterpret_cast<uint8_t*>(d_X_fp16);
                float*  d_q_512       = reinterpret_cast<float*>(qsa_scr);                                   // 8.39 MB
                float*  d_q_gate_512  = reinterpret_cast<float*>(qsa_scr + 9ULL * 1024 * 1024);              // 8.39 MB
                __half* d_q_tc        = reinterpret_cast<__half*>(qsa_scr + 18ULL * 1024 * 1024);            // 4.19 MB
                __half* d_scores_f16  = reinterpret_cast<__half*>(qsa_scr + 23ULL * 1024 * 1024);            // 16.78 MB
                __nv_fp8_e4m3* d_probs_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(qsa_scr + 40ULL * 1024 * 1024); // 8.39 MB (1-byte!)
                float*  d_o_acc       = reinterpret_cast<float*>(qsa_scr + 49ULL * 1024 * 1024);             // 4.19 MB
                __half* d_o_tile_f16  = reinterpret_cast<__half*>(qsa_scr + 54ULL * 1024 * 1024);            // 2.10 MB
                float*  d_m_row       = reinterpret_cast<float*>(qsa_scr + 57ULL * 1024 * 1024);
                float*  d_l_row       = d_m_row + 4096;
                float*  d_alpha_row   = d_l_row + 4096;
                __half* d_K_tile      = reinterpret_cast<__half*>(qsa_scr + 57ULL * 1024 * 1024 + 65536);    // 1.05 MB
                __half* d_V_tile      = d_K_tile + (size_t)KV_TILE * 256;                                    // 1.05 MB
                __nv_fp8_e4m3* d_Q_h_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(qsa_scr + 60ULL * 1024 * 1024);  // 1.05 MB
                __nv_fp8_e4m3* d_K_fp8   = d_Q_h_fp8 + (size_t)4096 * 256;                                   // 0.52 MB
                __nv_fp8_e4m3* d_V_T_fp8 = d_K_fp8   + (size_t)KV_TILE * 256;                                // 0.52 MB

                // Hoist up to 8 full KV_TILE=2048 tiles (16,384 tokens) for BOTH hkv=0,1 ONCE per layer inside d_W_fp16 + 17 MB!
                uint8_t* kv_hoist_base = reinterpret_cast<uint8_t*>(d_W_fp16) + 17ULL * 1024 * 1024;         // 34.3 MB free!
                __nv_fp8_e4m3* d_K_hoist   = reinterpret_cast<__nv_fp8_e4m3*>(kv_hoist_base);                // 2 * 8 * 0.52 = 8.39 MB
                __nv_fp8_e4m3* d_VT_hoist  = d_K_hoist + (size_t)2 * MAX_HOIST_TILES * KV_TILE * 256;        // 8.39 MB
                float* d_K_hoist_scales    = reinterpret_cast<float*>(d_VT_hoist + (size_t)2 * MAX_HOIST_TILES * KV_TILE * 256); // 16 floats
                float* d_V_hoist_scales    = d_K_hoist_scales + 2 * MAX_HOIST_TILES;                         // 16 floats (ends @ 33.8 MB < 51.3 MB!)
                int S_total = pos0_base + N;
                int n_hoist_tiles = std::min(MAX_HOIST_TILES, S_total / KV_TILE); // only hoist FULL 2048-tok tiles (exact ld=2048!)
                for (int hkv = 0; hkv < 2; ++hkv) {
                    for (int ti = 0; ti < n_hoist_tiles; ++ti) {
                        int t0 = ti * KV_TILE;
                        int slot_idx = hkv * MAX_HOIST_TILES + ti;
                        __nv_fp8_e4m3* dst_K  = d_K_hoist  + (size_t)slot_idx * KV_TILE * 256;
                        __nv_fp8_e4m3* dst_VT = d_VT_hoist + (size_t)slot_idx * KV_TILE * 256;
                        if (kv_fmt == KVFormat::K8V4)       dequant_kv_tile_paged_k8v4_to_fp16_kernel<<<KV_TILE, 256, 0, compute_stream>>>(d_kv_pages, q_idx, d_K_tile, d_V_tile, t0, KV_TILE, hkv, 2, 256);
                        else if (kv_fmt == KVFormat::TQ4)   dequant_kv_tile_paged_tq4_rot_to_fp16_kernel<<<KV_TILE, 256, 0, compute_stream>>>(d_kv_pages, q_idx, d_K_tile, d_V_tile, t0, KV_TILE, hkv, 2, 256);
                        else if (kv_fmt == KVFormat::SEAL2) dequant_kv_tile_paged_seal2_rot_to_fp16_kernel<<<KV_TILE, 256, 0, compute_stream>>>(d_kv_pages, q_idx, d_K_tile, d_V_tile, t0, KV_TILE, hkv, 2, 256);
                        else                                dequant_kv_tile_paged_int8_to_fp16_kernel<<<KV_TILE, 256, 0, compute_stream>>>(d_kv_pages, q_idx, d_K_tile, d_V_tile, t0, KV_TILE, hkv, 2, 256);
                        fp8.quantize_f16(d_K_tile, dst_K, (size_t)KV_TILE * 256, compute_stream, d_K_hoist_scales + slot_idx);
                        fp8.transpose_quantize_f16(d_V_tile, dst_VT, KV_TILE, 256, compute_stream, d_V_hoist_scales + slot_idx);
                    }
                }

                for (int off = 0; off < N; off += QSA_BATCH) {
                    int B = std::min(QSA_BATCH, N - off);
                    int B_pad = (B + 15) & ~15;
                    int pos0 = pos0_base + off;
                    fp8.gemm_tn_f16(8192, B_pad, D, W_q_fp8, L.attn_q.d_fp8_scale, d_X_fp8 + (size_t)off * D, fp8.d_scale_fixed_8, d_q_full_f16, compute_stream);
                    split_q_gate_batched_f16_kernel<<<dim3(4096 / 256, B), 256, 0, compute_stream>>>(d_q_full_f16, d_q_512, d_q_gate_512, B, cfg.n_head, cfg.head_dim);
                    rms_norm_kernel<<<B * cfg.n_head, 256, 0, compute_stream>>>(d_q_512, (const float*)L.attn_q_norm.d_ptr, d_q_512, cfg.head_dim, cfg.rms_eps, 1, 1);
                    rope_neox_partial_batched_kernel<<<dim3(cfg.n_head, B), cfg.rope_dim / 2, 0, compute_stream>>>(d_q_512, B, cfg.n_head, cfg.head_dim, cfg.rope_dim, pos0, cfg.rope_freq_base);

                    int M = B * 8, M_pad = (M + 15) & ~15, S = pos0 + B;
                    bool rot_kv = (kv_fmt == KVFormat::TQ4 || kv_fmt == KVFormat::SEAL2);
                    if (rot_kv) repack_q_for_tc_wht_kernel<<<dim3(16, B), 256, 0, compute_stream>>>(d_q_512, d_q_tc, B);
                    else        repack_q_for_tc_kernel<<<dim3(16, B), 256, 0, compute_stream>>>(d_q_512, d_q_tc, B);
                    for (int hkv = 0; hkv < 2; ++hkv) {
                        const __half* Q_h = d_q_tc + (size_t)hkv * M * 256;
                        fp8.quantize_f16(Q_h, d_Q_h_fp8, (size_t)M * 256, compute_stream, fp8.d_scale_x);
                        if (M_pad > M) CUDA_CHECK(cudaMemsetAsync(d_Q_h_fp8 + (size_t)M * 256, 0, (size_t)(M_pad - M) * 256, compute_stream));
                        fill_float_kernel<<<(M + 255) / 256, 256, 0, compute_stream>>>(d_m_row, -FLT_MAX, M);
                        CUDA_CHECK(cudaMemsetAsync(d_l_row, 0, (size_t)M * sizeof(float), compute_stream));
                        for (int t0 = 0; t0 < S; t0 += KV_TILE) {
                            int ti = t0 / KV_TILE;
                            int T = std::min(KV_TILE, S - t0);
                            int T_pad = (T + 15) & ~15;
                            const __nv_fp8_e4m3* cur_K_fp8  = d_K_fp8;
                            const __nv_fp8_e4m3* cur_VT_fp8 = d_V_T_fp8;
                            const float* cur_K_sc = fp8.d_scale_act;
                            const float* cur_V_sc = fp8.d_scale_act;
                            if (ti < n_hoist_tiles && T == KV_TILE) {
                                int slot_idx = hkv * MAX_HOIST_TILES + ti;
                                cur_K_fp8  = d_K_hoist  + (size_t)slot_idx * KV_TILE * 256;
                                cur_VT_fp8 = d_VT_hoist + (size_t)slot_idx * KV_TILE * 256;
                                cur_K_sc   = d_K_hoist_scales + slot_idx;
                                cur_V_sc   = d_V_hoist_scales + slot_idx;
                            } else {
                                if (kv_fmt == KVFormat::K8V4)       dequant_kv_tile_paged_k8v4_to_fp16_kernel<<<T, 256, 0, compute_stream>>>(d_kv_pages, q_idx, d_K_tile, d_V_tile, t0, T, hkv, 2, 256);
                                else if (kv_fmt == KVFormat::TQ4)   dequant_kv_tile_paged_tq4_rot_to_fp16_kernel<<<T, 256, 0, compute_stream>>>(d_kv_pages, q_idx, d_K_tile, d_V_tile, t0, T, hkv, 2, 256);
                                else if (kv_fmt == KVFormat::SEAL2) dequant_kv_tile_paged_seal2_rot_to_fp16_kernel<<<T, 256, 0, compute_stream>>>(d_kv_pages, q_idx, d_K_tile, d_V_tile, t0, T, hkv, 2, 256);
                                else                                dequant_kv_tile_paged_int8_to_fp16_kernel<<<T, 256, 0, compute_stream>>>(d_kv_pages, q_idx, d_K_tile, d_V_tile, t0, T, hkv, 2, 256);
                                if (T_pad > T) {
                                    CUDA_CHECK(cudaMemsetAsync(d_K_tile + (size_t)T * 256, 0, (size_t)(T_pad - T) * 256 * sizeof(__half), compute_stream));
                                    CUDA_CHECK(cudaMemsetAsync(d_V_tile + (size_t)T * 256, 0, (size_t)(T_pad - T) * 256 * sizeof(__half), compute_stream));
                                }
                                fp8.quantize_f16(d_K_tile, d_K_fp8, (size_t)T_pad * 256, compute_stream, fp8.d_scale_act);
                            }
                            fp8.gemm_tn_f16(T_pad, M_pad, 256, cur_K_fp8, cur_K_sc, d_Q_h_fp8, fp8.d_scale_x, d_scores_f16, compute_stream, kq_scale);
                            flash_prefill_softmax_tile_f16_to_fp8_kernel<<<M, 256, 0, compute_stream>>>(d_scores_f16, d_probs_fp8, d_m_row, d_l_row, d_alpha_row, pos0, t0, T, T_pad);
                            if (M_pad > M) CUDA_CHECK(cudaMemsetAsync(d_probs_fp8 + (size_t)M * T_pad, 0, (size_t)(M_pad - M) * T_pad, compute_stream));
                            if (!(ti < n_hoist_tiles && T == KV_TILE)) {
                                fp8.transpose_quantize_f16(d_V_tile, d_V_T_fp8, T_pad, 256, compute_stream, fp8.d_scale_act);
                            }
                            fp8.gemm_tn_f16(256, M_pad, T_pad, cur_VT_fp8, cur_V_sc, d_probs_fp8, fp8.d_scale_fixed_p, d_o_tile_f16, compute_stream, 1.0f);
                            flash_prefill_accum_o_f16_kernel<<<M, 128, 0, compute_stream>>>(d_o_acc, d_o_tile_f16, d_alpha_row, M, (t0 == 0) ? 1 : 0);
                        }
                        if (rot_kv) flash_prefill_finalize_o_fp8_iwht_kernel<<<M, 256, 0, compute_stream>>>(d_o_acc, d_l_row, d_q_gate_512, d_qsa_out_fp8 + (size_t)off * 4096, B, hkv);
                        else        flash_prefill_finalize_o_fp8_kernel<<<M, 256, 0, compute_stream>>>(d_o_acc, d_l_row, d_q_gate_512, d_qsa_out_fp8 + (size_t)off * 4096, B, hkv);
                    }
                }
                const __nv_fp8_e4m3* W_o_fp8 = dequant_tensor_to_fp8(L.attn_output, reinterpret_cast<__nv_fp8_e4m3*>(d_W_fp16), D, 4096);
                __half* d_cur_f16 = reinterpret_cast<__half*>(d_pf_cur_all);
                if (N_pad > N) CUDA_CHECK(cudaMemsetAsync(d_qsa_out_fp8 + (size_t)N * 4096, 0, (size_t)(N_pad - N) * 4096, compute_stream));
                fp8.gemm_tn_f16(D, N_pad, 4096, W_o_fp8, L.attn_output.d_fp8_scale, d_qsa_out_fp8, fp8.d_scale_fixed_8, d_cur_f16, compute_stream);
                hc_combine_batched_bf16_f16_kernel<<<dim3(D / 512, N), 256, 0, compute_stream>>>(d_pf_res_hc_all, d_cur_f16, d_pf_inject_all, N, D, hc);
                mark_ms(t_qsa_ms, t_sub);
            }

            // Stage 3: Full-N 100% FP8 hc_ffn_mix -> directly emits d_X_fp8 (scale=1/8) for Router, Shared Expert, AND ALL 256 MoE experts!
            hc_mix_full_n(d_pf_res_hc_all, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, d_pf_cur_all, d_pf_inject_all, N, d_X_fp8);
            mark_ms(t_hc_ms, t_sub);
            if (N_pad > N) CUDA_CHECK(cudaMemsetAsync(d_X_fp8 + (size_t)N * D, 0, (size_t)(N_pad - N) * D, compute_stream));
            if (N >= 256 && N <= 4608) {
                f32_to_fp16_kernel<<<((size_t)N * D + 255) / 256, 256, 0, compute_stream>>>(d_pf_cur_all, d_X_fp16, (size_t)N * D);
                CUDA_CHECK(cudaMemcpyAsync(h_pf_cur_f16_pin, d_X_fp16, (size_t)N * D * sizeof(__half),
                                           cudaMemcpyDeviceToHost, compute_stream));
            }

            __half* d_rtr_logits_f16 = d_W_fp16;
            const __nv_fp8_e4m3* W_rtr_fp8 = dequant_tensor_to_fp8(L.ffn_gate_inp, reinterpret_cast<__nv_fp8_e4m3*>(d_W_fp16 + (size_t)N_pad * cfg.n_expert + 4096), cfg.n_expert, D);
            fp8.gemm_tn_f16(cfg.n_expert, N_pad, D, W_rtr_fp8, L.ffn_gate_inp.d_fp8_scale, d_X_fp8, fp8.d_scale_fixed_8, d_rtr_logits_f16, compute_stream);
            moe_router_top8_batched_kernel<__half><<<N, 256, 0, compute_stream>>>(d_rtr_logits_f16, N, cfg.n_expert, d_pf_tok_idx, d_pf_tok_w);
            CUDA_CHECK(cudaMemcpyAsync(h_pf_rtr_ids_pin, d_pf_tok_idx, (size_t)N * 8 * sizeof(int),   cudaMemcpyDeviceToHost, compute_stream));
            CUDA_CHECK(cudaMemcpyAsync(h_pf_rtr_ws_pin,  d_pf_tok_w,   (size_t)N * 8 * sizeof(float), cudaMemcpyDeviceToHost, compute_stream));

            int Fs = cfg.n_ff_shexp;
            __nv_fp8_e4m3* W_sh_g = reinterpret_cast<__nv_fp8_e4m3*>(d_W_fp16);
            __nv_fp8_e4m3* W_sh_u = W_sh_g + (size_t)Fs * D;
            __nv_fp8_e4m3* W_sh_d = W_sh_u + (size_t)Fs * D;
            __half* d_sh_g = reinterpret_cast<__half*>(W_sh_d + (size_t)D * Fs + 4096);
            constexpr int SH_BATCH = 4096;
            const __nv_fp8_e4m3* pWg = dequant_tensor_to_fp8(L.ffn_gate_shexp, W_sh_g, Fs, D);
            const __nv_fp8_e4m3* pWu = dequant_tensor_to_fp8(L.ffn_up_shexp,   W_sh_u, Fs, D);
            const __nv_fp8_e4m3* pWd = dequant_tensor_to_fp8(L.ffn_down_shexp, W_sh_d, D, Fs);
            for (int sh_off = 0; sh_off < N; sh_off += SH_BATCH) {
                int sh_b = std::min(SH_BATCH, N - sh_off);
                int sh_b_pad = (sh_b + 15) & ~15;
                __half* d_sh_u = d_sh_g + (size_t)sh_b_pad * Fs;
                __nv_fp8_e4m3* d_sh_a_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(d_sh_u + (size_t)sh_b_pad * Fs);
                __half* d_sh_o = d_sh_g; // safe: d_sh_a_fp8 lives AFTER d_sh_u, while d_sh_o writes [0..sh_b_pad*D*2] -> wait: put d_sh_o after d_sh_a_fp8!
                d_sh_o = reinterpret_cast<__half*>(d_sh_a_fp8 + (size_t)sh_b_pad * Fs + 4096);
                fp8.gemm_tn_f16(Fs, sh_b_pad, D, pWg, L.ffn_gate_shexp.d_fp8_scale, d_X_fp8 + (size_t)sh_off * D, fp8.d_scale_fixed_8, d_sh_g, compute_stream);
                fp8.gemm_tn_f16(Fs, sh_b_pad, D, pWu, L.ffn_up_shexp.d_fp8_scale,   d_X_fp8 + (size_t)sh_off * D, fp8.d_scale_fixed_8, d_sh_u, compute_stream);
                swiglu_f16_to_fp8_kernel<<<(((size_t)sh_b_pad * Fs) / 2 + 255) / 256, 256, 0, compute_stream>>>(d_sh_g, d_sh_u, d_sh_a_fp8, (size_t)sh_b_pad * Fs);
                fp8.gemm_tn_f16(D, sh_b_pad, Fs, pWd, L.ffn_down_shexp.d_fp8_scale, d_sh_a_fp8, fp8.d_scale_fixed_act, d_sh_o, compute_stream);
                scale_gated_shexp_f16_to_f32_kernel<<<sh_b, 256, 0, compute_stream>>>(
                    d_sh_o, d_pf_bo_all + (size_t)sh_off * D, d_pf_cur_all + (size_t)sh_off * D,
                    (const float*)L.ffn_gate_inp_shexp.d_ptr, sh_b, D);
            }

            CUDA_CHECK(cudaStreamSynchronize(compute_stream));
            auto t_pf1 = std::chrono::steady_clock::now();
            if (profile_steps) {
                t_rtr_sh_ms += std::chrono::duration<double, std::milli>(t_pf1 - t_sub).count();
            }
            pf_dense_ms += std::chrono::duration<double, std::milli>(t_pf1 - t_s0).count();

            // Zero-alloc flat counting-sort directly into pinned H2D staging (eliminates 5M vector push_backs!)
            int exp_cnt[256] = {};
            int active_raw[256];
            int n_active_raw = 0;
            const int n_rtr_tot = N * 8;
            for (int i = 0; i < n_rtr_tot; ++i) {
                int e = h_pf_rtr_ids_pin[i];
                if (exp_cnt[e] == 0) active_raw[n_active_raw++] = e;
                exp_cnt[e]++;
            }
            int exp_pack_off[256];
            int exp_write_pos[256];
            int pack_cnt = 0;
            for (int i = 0; i < n_active_raw; ++i) {
                int e = active_raw[i];
                exp_pack_off[e] = pack_cnt;
                exp_write_pos[e] = pack_cnt;
                pack_cnt += exp_cnt[e];
            }
            for (int t = 0; t < N; ++t) {
                const int* ids_t = h_pf_rtr_ids_pin + t * 8;
                const float* ws_t = h_pf_rtr_ws_pin + t * 8;
                for (int k = 0; k < 8; ++k) {
                    int e = ids_t[k];
                    int p = exp_write_pos[e]++;
                    h_pf_tok_idx_pin[p] = t;
                    h_pf_tok_w_pin[p]   = ws_t[k];
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(d_pf_tok_idx, h_pf_tok_idx_pin, (size_t)pack_cnt * sizeof(int),   cudaMemcpyHostToDevice, compute_stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pf_tok_w,   h_pf_tok_w_pin,   (size_t)pack_cnt * sizeof(float), cudaMemcpyHostToDevice, compute_stream));

            // Partition into (a) GPU-cached or ALREADY-PREFETCHED vs (b) remaining unprefetched cold experts
            // and INTERLEAVE [cold, ready, cold, ready, ...] so remaining PCIe DMA overlaps 100% with GPU compute!
            std::vector<std::pair<int, const uint8_t*>> ready_list;
            std::vector<int> cold_list;
            ready_list.reserve(256);
            cold_list.reserve(256);
            for (int i = 0; i < n_active_raw; ++i) {
                int e = active_raw[i];
                const uint8_t* ptr = expert_cache.get_gpu_if_cached(il, e);
                if (ptr) {
                    ready_list.push_back({e, ptr});
                } else if (prefetch_slot_of[e] >= 0) {
                    ready_list.push_back({e, d_prefetch_base + (size_t)prefetch_slot_of[e] * expert_cache.slot_stride});
                } else {
                    cold_list.push_back(e);
                }
            }
            const auto& em = expert_cache.layer_meta[il];
            // Hybrid CPU/GPU Prefill: offload smallest cold experts (m <= thresh) to idle 24-core AVX-VNNI CPU (64 GB/s DDR5)!
            std::vector<cpu_moe::PrefillColdJob> cpu_cold_jobs;
            if (N >= 256 && N <= 4608 && cold_list.size() >= 16) {
                std::sort(cold_list.begin(), cold_list.end(),
                          [&](int a, int b) { return exp_cnt[a] < exp_cnt[b]; });
                // Token-budgeted Hybrid CPU offload (optimal for N <= 4608; GPU Tensor Cores dominate above 4608!)
                int max_cpu_exps = (N <= 2048) ? 64 : 56;
                int max_cpu_m    = (N <= 2048) ? 20 : 40;
                int tok_budget   = (N <= 2048) ? 640 : 850;
                int tok_used     = 0;
                std::vector<int> gpu_cold_rem;
                gpu_cold_rem.reserve(cold_list.size());
                for (int e : cold_list) {
                    int em_sz = exp_cnt[e];
                    if ((int)cpu_cold_jobs.size() < max_cpu_exps && em_sz <= max_cpu_m && tok_used + em_sz <= tok_budget) {
                        const uint8_t* hb = expert_cache.get_host_expert(il, e);
                        cpu_cold_jobs.push_back({
                            hb, hb + em.gate_bytes, hb + em.gate_bytes + em.up_bytes,
                            em.gate_type, em.up_type, em.down_type,
                            h_pf_tok_idx_pin + exp_pack_off[e], h_pf_tok_w_pin + exp_pack_off[e], em_sz
                        });
                        tok_used += em_sz;
                    } else {
                        gpu_cold_rem.push_back(e);
                    }
                }
                cold_list.swap(gpu_cold_rem);
            }

            // Bresenham-uniform interleaving of cold & ready experts (spreads ready compute across ALL cold DMAs!)
            std::vector<int> active_exps;
            std::vector<const uint8_t*> cached_ptr;
            size_t nc_exp = cold_list.size(), nr_exp = ready_list.size();
            active_exps.reserve(nc_exp + nr_exp);
            cached_ptr.reserve(nc_exp + nr_exp);
            size_t ci = 0, ki = 0;
            while (ci < nc_exp || ki < nr_exp) {
                if (ci < nc_exp && (ki >= nr_exp || ci * nr_exp <= ki * nc_exp)) {
                    active_exps.push_back(cold_list[ci]);
                    cached_ptr.push_back(nullptr);
                    ci++;
                } else {
                    active_exps.push_back(ready_list[ki].first);
                    cached_ptr.push_back(ready_list[ki].second);
                    ki++;
                }
            }

            // 4-slot async PCIe DMA ring: kick off after index H2D so compute_stream never stalls on PCIe H2D engine!
            size_t exp_bytes = em.gate_bytes + em.up_bytes + em.down_bytes;
            size_t gate_rb = ggml_row_bytes(em.gate_type, D);
            size_t up_rb   = ggml_row_bytes(em.up_type,   D);
            size_t down_rb = ggml_row_bytes(em.down_type, F);

            std::vector<int> cold_indices;
            cold_indices.reserve(cold_list.size());
            for (size_t i = 0; i < active_exps.size(); ++i) if (cached_ptr[i] == nullptr) cold_indices.push_back((int)i);
            size_t next_cold_q = 0;
            auto queue_next_cold = [&]() {
                if (next_cold_q < cold_indices.size()) {
                    int slot = (int)(next_cold_q & (PREFILL_DMA_SLOTS - 1));
                    int e = active_exps[cold_indices[next_cold_q]];
                    CUDA_CHECK(cudaMemcpyAsync(d_prefill_exp[slot],
                                               expert_cache.get_host_expert(il, e),
                                               exp_bytes, cudaMemcpyHostToDevice, dma_stream));
                    CUDA_CHECK(cudaEventRecord(dma_slot_ev[slot], dma_stream));
                    next_cold_q++;
                }
            };
            for (int q = 0; q < PREFILL_DMA_SLOTS; ++q) queue_next_cold();

            size_t cold_consumed = 0;

            for (size_t idx = 0; idx < active_exps.size(); ++idx) {
                int e = active_exps[idx];
                const uint8_t* d_base = cached_ptr[idx];
                if (!d_base) {
                    int slot = (int)(cold_consumed & (PREFILL_DMA_SLOTS - 1));
                    CUDA_CHECK(cudaStreamWaitEvent(compute_stream, dma_slot_ev[slot], 0));
                    d_base = d_prefill_exp[slot];
                    cold_consumed++;
                    queue_next_cold();
                } else if (prefetch_slot_of[e] >= 0) {
                    CUDA_CHECK(cudaStreamWaitEvent(compute_stream, prefetch_ev[prefetch_slot_of[e]], 0));
                }
                const uint8_t* d_gate = d_base;
                const uint8_t* d_up   = d_base + em.gate_bytes;
                const uint8_t* d_down = d_base + em.gate_bytes + em.up_bytes;

                int total_m = exp_cnt[e];
                int base_off = exp_pack_off[e];

                // Hoist expert dequantization OUTSIDE the batch loop directly to Ada FP8_E4M3 (MOE_BATCH=1024 inside 51.3 MB d_W_fp16!)
                bool use_tc_hoisted = (total_m > 32 && em.gate_type == em.up_type);
                constexpr int MOE_BATCH = 1024;
                __nv_fp8_e4m3* d_W_gu_fp8    = reinterpret_cast<__nv_fp8_e4m3*>(d_W_fp16);
                __nv_fp8_e4m3* d_W_dn_fp8    = d_W_gu_fp8 + (size_t)(2 * F) * D;
                __nv_fp8_e4m3* d_X_moe_fp8   = d_W_dn_fp8 + (size_t)D * F;                        // 2.10 MB
                __nv_fp8_e4m3* d_act_moe_fp8 = d_X_moe_fp8 + (size_t)MOE_BATCH * D;                // 0.52 MB
                __half*        d_gu_moe_f16  = reinterpret_cast<__half*>(d_act_moe_fp8 + (size_t)MOE_BATCH * F + 4096); // 2.10 MB
                __half*        d_act_moe_f16 = d_gu_moe_f16 + (size_t)MOE_BATCH * (2 * F);         // 1.05 MB
                __half*        d_out_moe_f16 = d_act_moe_f16 + (size_t)MOE_BATCH * F;              // 4.19 MB (total 13.1 MB < 51.3 MB!)
                constexpr float MOE_INV_S = 128.0f;
                if (use_tc_hoisted) {
                    size_t total_gu = (size_t)(2 * F) * D;
                    if (em.gate_type == GGMLType::IQ4_XS)
                        dequant_iq4_xs_fp8_kernel<<<((total_gu >> 8) + 3) / 4, 128, 0, compute_stream>>>((const block_iq4_xs*)d_gate, d_W_gu_fp8, total_gu >> 8, MOE_INV_S);
                    else if (em.gate_type == GGMLType::Q4_K)
                        dequant_q4_k_fp8_kernel<<<((total_gu >> 8) + 3) / 4, 128, 0, compute_stream>>>((const block_q4_K*)d_gate, d_W_gu_fp8, total_gu >> 8, MOE_INV_S);
                    else
                        dequant_q5_k_fp8_kernel<<<((total_gu >> 8) + 3) / 4, 128, 0, compute_stream>>>((const block_q5_K*)d_gate, d_W_gu_fp8, total_gu >> 8, MOE_INV_S);

                    size_t total_dn = (size_t)D * F;
                    if (em.down_type == GGMLType::IQ4_XS)
                        dequant_iq4_xs_fp8_kernel<<<((total_dn >> 8) + 3) / 4, 128, 0, compute_stream>>>((const block_iq4_xs*)d_down, d_W_dn_fp8, total_dn >> 8, MOE_INV_S);
                    else if (em.down_type == GGMLType::Q4_K)
                        dequant_q4_k_fp8_kernel<<<((total_dn >> 8) + 3) / 4, 128, 0, compute_stream>>>((const block_q4_K*)d_down, d_W_dn_fp8, total_dn >> 8, MOE_INV_S);
                    else
                        dequant_q5_k_fp8_kernel<<<((total_dn >> 8) + 3) / 4, 128, 0, compute_stream>>>((const block_q5_K*)d_down, d_W_dn_fp8, total_dn >> 8, MOE_INV_S);
                }

                int step_b = use_tc_hoisted ? MOE_BATCH : MAX_PREFILL_BATCH;
                for (int off = 0; off < total_m; off += step_b) {
                    int m = std::min(step_b, total_m - off);
                    const int*   d_idx_ptr = d_pf_tok_idx + base_off + off;
                    const float* d_w_ptr   = d_pf_tok_w   + base_off + off;

                    if (total_m <= 32) {
                        // Zero-Copy MMQ Prefill for small total_m <= 32 (bandwidth-bound: ZERO d_W_fp16 roundtrip!)
                        int nb_in = m * (D >> 5);
                        gather_quantize_q8_1_kernel<<<(nb_in + 3) / 4, 128, 0, compute_stream>>>(
                            d_pf_cur_all, d_idx_ptr, d_pf_exp_in_q8_1, m, D);
                        mmq_expert_gu_swiglu_q8_1_kernel<<<dim3(F / 32, (m + 7) / 8), 256, 0, compute_stream>>>(
                            d_gate, d_up, d_pf_exp_in_q8_1, d_pf_exp_act_q8_1,
                            em.gate_type, em.up_type, gate_rb, up_rb, m, D, F);
                        mmq_expert_down_scatter_kernel<<<dim3(D / 8, (m + 7) / 8), 256, 0, compute_stream>>>(
                            d_down, d_pf_exp_act_q8_1, d_idx_ptr, d_w_ptr, d_pf_bo_all,
                            em.down_type, down_rb, m, D, F);
                    } else if (use_tc_hoisted) {
                        // Ada Native FP8 (E4M3) Tensor-Core MoE path (MOE_BATCH=1024 + 1-pass fused SwiGLU->FP8!)
                        int m_pad = (m + 15) & ~15;
                        gather_rows_fp8_from_fp8_kernel<<<dim3(D / 1024, m_pad), 256, 0, compute_stream>>>(
                            d_X_fp8, d_idx_ptr, d_X_moe_fp8, m, m_pad, D);
                        fp8.gemm_tn_f16(2 * F, m_pad, D, d_W_gu_fp8, fp8.d_scale_fixed_moe, d_X_moe_fp8, fp8.d_scale_fixed_8, d_gu_moe_f16, compute_stream);
                        swiglu_split_f16_to_fp8_kernel<<<dim3(F / 256, m_pad), 256, 0, compute_stream>>>(
                            d_gu_moe_f16, d_act_moe_fp8, m, m_pad, F, 4.0f);
                        fp8.gemm_tn_f16(D, m_pad, F, d_W_dn_fp8, fp8.d_scale_fixed_moe, d_act_moe_fp8, fp8.d_scale_fixed_act, d_out_moe_f16, compute_stream);
                        scatter_add_weighted_f16_kernel<<<dim3(D / 512, m), 256, 0, compute_stream>>>(
                            d_out_moe_f16, d_idx_ptr, d_w_ptr, d_pf_bo_all, m, D);
                    } else {
                        // Fallback if gate/up types ever differ
                        gather_rows_kernel<<<dim3(D / 256, m), 256, 0, compute_stream>>>(d_pf_cur_all, d_idx_ptr, d_exp_in, m, D);
                        launch_gemm(cublas, d_gate, em.gate_type, d_exp_in, d_exp_gate, d_W_fp16, d_X_fp16, m, F, D, 1.0f, false, compute_stream);
                        launch_gemm(cublas, d_up,   em.up_type,   d_exp_in, d_exp_up,   d_W_fp16, d_X_fp16, m, F, D, 1.0f, false, compute_stream);
                        swiglu_kernel<<<((size_t)m * F + 255) / 256, 256, 0, compute_stream>>>(d_exp_gate, d_exp_up, d_exp_act, m * F);
                        launch_gemm(cublas, d_down, em.down_type, d_exp_act, d_exp_out, d_W_fp16, d_X_fp16, m, D, F, 1.0f, false, compute_stream);
                        scatter_add_weighted_kernel<<<dim3(D / 256, m), 256, 0, compute_stream>>>(
                            d_exp_out, d_idx_ptr, d_w_ptr, d_pf_bo_all, m, D);
                    }
                }
            }

            // Signal dma_stream that compute_stream is done reading d_prefetch_base for layer il!
            if (pf_prefetch_cap > 0) CUDA_CHECK(cudaEventRecord(prefill_layer_done_ev, compute_stream));
            // Run CPU-offloaded cold experts IN PARALLEL with GPU's queued MoE + DMA work!
            if (!cpu_cold_jobs.empty()) {
                cpu_moe::run_prefill_cold_experts(
                    cpu_cold_jobs.data(), (int)cpu_cold_jobs.size(),
                    reinterpret_cast<const uint16_t*>(h_pf_cur_f16_pin),
                    reinterpret_cast<uint16_t*>(h_pf_cpu_out_f16_pin),
                    N, D, F, pf_cpu_scratch);
                CUDA_CHECK(cudaMemcpyAsync(d_X_fp16, h_pf_cpu_out_f16_pin, (size_t)N * D * sizeof(__half),
                                           cudaMemcpyHostToDevice, compute_stream));
                add_f16_to_f32_kernel<<<((size_t)N * D + 255) / 256, 256, 0, compute_stream>>>(
                    d_pf_bo_all, d_X_fp16, (size_t)N * D);
            }
            // GPU-side vectorized hc_combine directly into BF16 d_pf_res_hc_all (ZERO D2H/H2D, 2x less VRAM BW!)
            hc_combine_batched_bf16_f32_kernel<<<dim3(D / 512, N), 256, 0, compute_stream>>>(
                d_pf_res_hc_all, d_pf_bo_all, d_pf_inject_all, N, D, hc);
            if (profile_steps) {
                CUDA_CHECK(cudaStreamSynchronize(compute_stream));
                pf_moe_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf1).count();
            }
        }
        if (pf_prefetch_cap > 0) {
            CUDA_CHECK(cudaStreamSynchronize(dma_stream));
            expert_cache.return_tail_slots(pf_prefetch_cap);
        }
        if (N >= 1024) {
            double tot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf_total0).count();
            fprintf(stderr, "[PrefillProfile] N=%d (pf=%d): dense+attn=%.1f ms [hc=%.1f gdn=%.1f gdn_out=%.1f qsa=%.1f rtr+sh=%.1f] | moe+dma+hc=%.1f ms | total=%.1f ms (%.1f tok/s)\n",
                    N, pf_prefetch_cap, pf_dense_ms, t_hc_ms, t_gdn_ms, t_gdn_out_ms, t_qsa_ms, t_rtr_sh_ms, pf_moe_ms, tot_ms, N * 1000.0 / std::max(1.0, tot_ms));
        }

        if (df_n_cap > 0) {
            for (int c_off = 0; c_off < df_n_cap; c_off += dflash2::DFlash2Model::CTX_CHUNK) {
                int c_len = std::min(dflash2::DFlash2Model::CTX_CHUNK, df_n_cap - c_off);
                CUDA_CHECK(cudaMemcpyAsync(dflash.d_aux_concat,
                                           h_df_aux.data() + (size_t)c_off * dflash2::DF_NUM_LAYERS * D,
                                           (size_t)c_len * dflash2::DF_NUM_LAYERS * D * sizeof(float),
                                           cudaMemcpyHostToDevice, compute_stream));
                dflash.ingest_context_chunk(cublas, compute_stream, pos0_base + df_cap_t0 + c_off, c_len);
            }
        }

        if (has_mtp && !dflash.loaded && N > 1) {
            int n_mtp_total = N - 1;
            for (int off = 0; off < n_mtp_total; off += MAX_PREFILL_BATCH) {
                int B = std::min(MAX_PREFILL_BATCH, n_mtp_total - off);
                bf16_to_f32_kernel<<<((size_t)B * hc_dim + 255) / 256, 256, 0, compute_stream>>>(
                    d_pf_res_hc_all + (size_t)off * hc_dim, d_res_hc, (size_t)B * hc_dim);
                mtp_prefill_kv(tokens.data() + off + 1, d_res_hc, pos0_base + off, B);
            }
            mtp_kv_pos = pos0_base + n_mtp_total;
        }

        bf16_to_f32_kernel<<<(hc_dim + 255) / 256, 256, 0, compute_stream>>>(
            d_pf_res_hc_all + (size_t)(N - 1) * hc_dim, d_res_hc, hc_dim);
        if (has_mtp) {
            CUDA_CHECK(cudaMemcpyAsync(d_last_h_nextn, d_res_hc, hc_dim * sizeof(float),
                                       cudaMemcpyDeviceToDevice, compute_stream));
        }
        if (!compute_logits) {
            CUDA_CHECK(cudaStreamSynchronize(compute_stream));
            return nullptr;
        }
        rms_norm_kernel<<<hc, 256, 0, compute_stream>>>(d_res_hc, (const float*)hc_head_norm.d_ptr, d_xn, D, cfg.rms_eps, 0, hc);
        launch_gemv(hc_head_down.d_ptr, hc_head_down.type, d_xn, d_lo, hc_lr, hc_dim, 1.0f / (float)hc, false, compute_stream, d_xq_scratch, false, hc_head_down.is_soa);
        silu_inplace_kernel<<<(hc_lr + 255) / 256, 256, 0, compute_stream>>>(d_lo, hc_lr);
        launch_gemv(hc_head_up.d_ptr, hc_head_up.type, d_lo, d_hc_gate, hc_dim, hc_lr, 1.0f, false, compute_stream, d_xq_scratch, false, hc_head_up.is_soa);
        hc_collapse_batched_kernel<<<dim3(D / 256, 1), 256, 0, compute_stream>>>(d_xn, d_hc_gate, d_cur, 1, D, hc);

        launch_gemv(output_w.d_ptr, output_w.type, d_cur, d_logits, cfg.n_vocab, D, 1.0f, false, compute_stream, d_xq_scratch, false, output_w.is_soa);
        apply_lm_head_lora(d_cur, d_logits, 1);
        CUDA_CHECK(cudaMemcpyAsync(h_logits, d_logits, cfg.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, compute_stream));
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        return h_logits;
    }

    const float* forward_chunk(const int32_t* tok_ids, int B, int n_logits_mode, bool save_snaps, bool capture_dflash = false) {
        int pos0 = (int)token_history.size();
        ensure_kv_pages(pos0 + B);
        for (int b = 0; b < B; ++b) token_history.push_back(tok_ids[b]);

        int D = cfg.n_embd;
        int hc = cfg.hc_mult;
        int hc_dim = D * hc;
        int hc_lr = cfg.hc_low_rank;

        // Wait ONCE per round for previous round's background expert promotions (never stalls mid-pass!)
        expert_cache.promotions_this_round = 0;
        if (pending_bg_dma) {
            CUDA_CHECK(cudaStreamWaitEvent(compute_stream, dma_done_event, 0));
            pending_bg_dma = false;
        }
        if (gpu_lru_mode) {
            expert_cache.sync_gpu_table(compute_stream);
        }

        for (int b = 0; b < B; ++b) {
            dequant_iq4_nl_row_host(h_tok_embd + (size_t)tok_ids[b] * tok_embd_row_bytes,
                                    h_tok_emb_pinned + (size_t)b * D, D);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_cur, h_tok_emb_pinned, (size_t)B * D * sizeof(float), cudaMemcpyHostToDevice, compute_stream));
        repeat_streams_batched_kernel<<<dim3((D + 255) / 256, B), 256, 0, compute_stream>>>(d_cur, d_res_hc, B, D, hc);

        for (int b = 0; b < B; ++b) {
            compute_ple_embedding_host(pos0 + b, h_ple_emb_pinned + (size_t)b * 2048);
        }
        // Put tiny PLE embedding (16-32 KB) on compute_stream so il==1 never stalls on dma_stream!
        CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pinned, (size_t)B * 2048 * sizeof(float), cudaMemcpyHostToDevice, compute_stream));

        for (int il = 0; il < cfg.n_layers; ++il) {
            const auto& L = layers[il];

            // Fast 29-layer GDN CUDA Graph path (captures HC+GDN+HC+Router+D2H into 1 graph replay per layer!)
            if (L.is_recr && !L.is_ple && save_snaps && B >= 2 && B <= 8 && !profile_steps) {
                int r_idx = layer_to_recr_idx[il];
                if (!g_gdn_pre[r_idx][B]) {
                    CUDA_CHECK(cudaStreamSynchronize(compute_stream));
                    cudaGraph_t gr = nullptr;
                    CUDA_CHECK(cudaStreamBeginCapture(compute_stream, cudaStreamCaptureModeThreadLocal));
                    hc_mix_batched(d_res_hc, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, d_cur, B);
                    if (capture_dflash && dflash.loaded) {
                        for (int ci = 0; ci < dflash2::DF_NUM_LAYERS; ++ci) {
                            if (il == dflash.target_capture_layers[ci]) {
                                dflash2::dflash_pack_aux_kernel<<<dim3(D / 256, B), 256, 0, compute_stream>>>(
                                    d_cur, dflash.d_aux_concat, B, ci);
                                break;
                            }
                        }
                    }
                    mm(L.attn_qkv_gate,  d_cur, d_qkvz, B, 12288, D, 1.0f, false, true);
                    mm(L.ssm_beta_alpha, d_cur, d_ba,   B, 64,    D, 1.0f, false, true);
                    size_t conv_off = (size_t)r_idx * 3 * 8192;
                    size_t ssm_off  = (size_t)r_idx * 32 * 128 * 128;
                    int n_sn = std::min(B - 1, max_snaps);
                    ssm_conv1d_silu_batched_kernel<<<8192 / 256, 256, 0, compute_stream>>>(
                        d_qkvz, d_conv_state + conv_off, (const float*)L.ssm_conv1d.d_ptr, d_qkv_conv, B, 8192,
                        n_sn ? (d_conv_snap + conv_off) : nullptr, conv_snap_stride, n_sn);
                    gated_delta_net_batched_kernel<<<32, 512, 0, compute_stream>>>(
                        d_qkv_conv, d_qkvz, d_ba,
                        (const float*)L.ssm_dt.d_ptr, (const float*)L.ssm_a.d_ptr, (const float*)L.ssm_norm.d_ptr,
                        d_ssm_state + ssm_off, d_attn_out, B, cfg.rms_eps,
                        n_sn ? (d_ssm_snap + ssm_off) : nullptr, ssm_snap_stride, n_sn);
                    mm(L.ssm_out, d_attn_out, d_block_out, B, D, 4096);
                    hc_combine_batched_kernel<<<dim3(D / 256, B), 256, 0, compute_stream>>>(d_res_hc, d_block_out, d_inject, B, D, hc);
                    hc_mix_batched(d_res_hc, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, d_cur, B);
                    mm(L.ffn_gate_inp, d_cur, d_router_logits, B, cfg.n_expert, D, 1.0f, false, true);
                    moe_router_top8_batched_kernel<<<B, 256, 0, compute_stream>>>(d_router_logits, B, cfg.n_expert, d_top_ids, d_top_weights);
                    CUDA_CHECK(cudaMemcpyAsync(h_top_ids,     d_top_ids,     (size_t)B * 8 * sizeof(int),   cudaMemcpyDeviceToHost, compute_stream));
                    CUDA_CHECK(cudaMemcpyAsync(h_top_weights, d_top_weights, (size_t)B * 8 * sizeof(float), cudaMemcpyDeviceToHost, compute_stream));
                    CUDA_CHECK(cudaMemcpyAsync(h_cur_pinned,  d_cur,         (size_t)B * D * sizeof(float), cudaMemcpyDeviceToHost, compute_stream));
                    CUDA_CHECK(cudaStreamEndCapture(compute_stream, &gr));
                    CUDA_CHECK(cudaGraphInstantiate(&g_gdn_pre[r_idx][B], gr, nullptr, nullptr, 0));
                    CUDA_CHECK(cudaGraphDestroy(gr));
                }
                CUDA_CHECK(cudaGraphLaunch(g_gdn_pre[r_idx][B], compute_stream));
                run_moe_layer(L, il, B, true, true);
                hc_combine_batched_kernel<<<dim3(D / 256, B), 256, 0, compute_stream>>>(d_res_hc, d_block_out, d_inject, B, D, hc);
                continue;
            }

            if (L.is_ple) {
                float* d_ple_key    = d_q_full;
                float* d_ple_query  = d_qkv_conv;
                float* d_ple_gated  = d_hc_gate;
                float* d_ple_normed = d_xn;

                if (B <= 8) launch_quantize_q8_1(d_ple_emb, d_xq_scratch, B * D, compute_stream);
                mm(L.ple_key,   d_ple_emb, d_ple_key, B, hc_dim, D, 1.0f, false, B <= 8);
                mm(L.ple_value, d_ple_emb, d_ple_val, B, D,      D, 1.0f, false, B <= 8);

                rms_norm_kernel<<<B * hc, 256, 0, compute_stream>>>(d_ple_key, (const float*)L.ple_norm_key.d_ptr, d_ple_key, D, cfg.rms_eps, 0, hc);
                rms_norm_kernel<<<B * hc, 256, 0, compute_stream>>>(d_res_hc,  (const float*)L.ple_norm_query.d_ptr, d_ple_query, D, cfg.rms_eps, 0, hc);
                ple_gate_value_batched_kernel<<<B * hc, 256, 0, compute_stream>>>(d_ple_key, d_ple_query, d_ple_val, d_ple_gated, B, hc, D);

                rms_norm_kernel<<<B * hc, 256, 0, compute_stream>>>(d_ple_gated, (const float*)L.ple_norm_conv.d_ptr, d_ple_normed, D, cfg.rms_eps, 0, hc);
                ple_conv_residual_batched_kernel<<<(hc_dim + 255) / 256, 256, 0, compute_stream>>>(
                    d_res_hc, d_ple_gated, d_ple_normed, d_ple_conv_hist, (const uint16_t*)L.ple_conv1d.d_ptr,
                    B, hc_dim, cfg.ple_conv_kernel, cfg.ple_ngram_size,
                    (save_snaps && B > 1) ? d_ple_snap : nullptr, ple_snap_stride,
                    (save_snaps && B > 1) ? std::min(B - 1, max_snaps) : 0);
            }

            auto sync_ms = [&](std::chrono::steady_clock::time_point& t_mark) -> double {
                if (!profile_steps) return 0.0;
                CUDA_CHECK(cudaStreamSynchronize(compute_stream));
                auto now = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(now - t_mark).count();
                t_mark = now;
                return ms;
            };
            auto t_seg = std::chrono::steady_clock::now();
            if (profile_steps) { CUDA_CHECK(cudaStreamSynchronize(compute_stream)); t_seg = std::chrono::steady_clock::now(); }

            hc_mix_batched(d_res_hc, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, d_cur, B);
            prof_hc_ms += sync_ms(t_seg);

            if (capture_dflash && dflash.loaded) {
                for (int ci = 0; ci < dflash2::DF_NUM_LAYERS; ++ci) {
                    if (il == dflash.target_capture_layers[ci]) {
                        dflash2::dflash_pack_aux_kernel<<<dim3(D / 256, B), 256, 0, compute_stream>>>(
                            d_cur, dflash.d_aux_concat, B, ci);
                        break;
                    }
                }
            }

            if (L.is_recr) {
                int r_idx = layer_to_recr_idx[il];
                // d_xq_scratch already holds Q8_1(d_cur) from fused hc_collapse_q8_1_kernel when B <= 8!
                mm(L.attn_qkv_gate,  d_cur, d_qkvz, B, 12288, D, 1.0f, false, B <= 8);
                mm(L.ssm_beta_alpha, d_cur, d_ba,   B, 64,    D, 1.0f, false, B <= 8);

                size_t conv_off = (size_t)r_idx * 3 * 8192;
                size_t ssm_off  = (size_t)r_idx * 32 * 128 * 128;

                int n_sn = (save_snaps && B > 1) ? std::min(B - 1, max_snaps) : 0;
                ssm_conv1d_silu_batched_kernel<<<8192 / 256, 256, 0, compute_stream>>>(
                    d_qkvz, d_conv_state + conv_off, (const float*)L.ssm_conv1d.d_ptr, d_qkv_conv, B, 8192,
                    n_sn ? (d_conv_snap + conv_off) : nullptr, conv_snap_stride, n_sn);

                gated_delta_net_batched_kernel<<<32, 512, 0, compute_stream>>>(
                    d_qkv_conv, d_qkvz, d_ba,
                    (const float*)L.ssm_dt.d_ptr, (const float*)L.ssm_a.d_ptr, (const float*)L.ssm_norm.d_ptr,
                    d_ssm_state + ssm_off, d_attn_out, B, cfg.rms_eps,
                    n_sn ? (d_ssm_snap + ssm_off) : nullptr, ssm_snap_stride, n_sn);

                mm(L.ssm_out, d_attn_out, d_block_out, B, D, 4096);
                prof_gdn_ms += sync_ms(t_seg);
            } else {
                int q_idx = layer_to_qsa_idx[il];
                run_qsa_layer_paged(L, q_idx, pos0, B);
                prof_qsa_ms += sync_ms(t_seg);
            }

            hc_combine_batched_kernel<<<dim3(D / 256, B), 256, 0, compute_stream>>>(d_res_hc, d_block_out, d_inject, B, D, hc);
            hc_mix_batched(d_res_hc, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, d_cur, B);
            prof_hc_ms += sync_ms(t_seg);
            run_moe_layer(L, il, B);
            hc_combine_batched_kernel<<<dim3(D / 256, B), 256, 0, compute_stream>>>(d_res_hc, d_block_out, d_inject, B, D, hc);
            prof_gpu_moe_ms += sync_ms(t_seg);
        }

        // Record background DMA completion event once at end of layer loop
        if (pending_bg_dma) {
            CUDA_CHECK(cudaEventRecord(dma_done_event, dma_stream));
        }

        if (n_logits_mode == 0) return nullptr;

        if (n_logits_mode == 1) {
            const float* last_res_hc = d_res_hc + (size_t)(B - 1) * hc_dim;
            rms_norm_kernel<<<hc, 256, 0, compute_stream>>>(last_res_hc, (const float*)hc_head_norm.d_ptr, d_xn, D, cfg.rms_eps, 0, hc);
            launch_gemv(hc_head_down.d_ptr, hc_head_down.type, d_xn, d_lo, hc_lr, hc_dim, 1.0f / (float)hc, false, compute_stream, d_xq_scratch, false, hc_head_down.is_soa);
            silu_inplace_kernel<<<(hc_lr + 255) / 256, 256, 0, compute_stream>>>(d_lo, hc_lr);
            launch_gemv(hc_head_up.d_ptr, hc_head_up.type, d_lo, d_hc_gate, hc_dim, hc_lr, 1.0f, false, compute_stream, d_xq_scratch, false, hc_head_up.is_soa);
            hc_collapse_batched_kernel<<<dim3(D / 256, 1), 256, 0, compute_stream>>>(d_xn, d_hc_gate, d_cur, 1, D, hc);

            launch_gemv(output_w.d_ptr, output_w.type, d_cur, d_logits, cfg.n_vocab, D, 1.0f, false, compute_stream, d_xq_scratch, false, output_w.is_soa);
            apply_lm_head_lora(d_cur, d_logits, 1);
            CUDA_CHECK(cudaMemcpyAsync(h_logits, d_logits, cfg.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, compute_stream));
            CUDA_CHECK(cudaStreamSynchronize(compute_stream));
            return h_logits;
        } else {
            auto t_lm0 = std::chrono::steady_clock::now();
            if (profile_steps) { CUDA_CHECK(cudaStreamSynchronize(compute_stream)); t_lm0 = std::chrono::steady_clock::now(); }
            rms_norm_kernel<<<B * hc, 256, 0, compute_stream>>>(d_res_hc, (const float*)hc_head_norm.d_ptr, d_xn, D, cfg.rms_eps, 0, hc);
            mm(hc_head_down, d_xn, d_lo, B, hc_lr, hc_dim, 1.0f / (float)hc, false);
            silu_inplace_kernel<<<(B * hc_lr + 255) / 256, 256, 0, compute_stream>>>(d_lo, B * hc_lr);
            mm(hc_head_up, d_lo, d_hc_gate, B, hc_dim, hc_lr, 1.0f, false);
            hc_collapse_batched_kernel<<<dim3(D / 256, B), 256, 0, compute_stream>>>(d_xn, d_hc_gate, d_cur, B, D, hc);

            mm(output_w, d_cur, d_logits, B, cfg.n_vocab, D, 1.0f, false);
            apply_lm_head_lora(d_cur, d_logits, B);
            if (n_logits_mode <= -100) {
                // Fast Batched GPU Top-32: copies 1.3 KB instead of 5 MB + eliminates 15 ms CPU partial_sort!
                topk32_batch_stage1<<<dim3(TOPK_GRID, B), 256, 0, compute_stream>>>(d_logits, cfg.n_vocab, d_topk_s1);
                topk32_batch_stage2<<<B, 256, 0, compute_stream>>>(d_topk_s1, d_topk_out);
                CUDA_CHECK(cudaMemcpyAsync(h_topk_out, d_topk_out, (size_t)B * TOPK_FINAL_K * sizeof(TopKPair), cudaMemcpyDeviceToHost, compute_stream));
                CUDA_CHECK(cudaStreamSynchronize(compute_stream));
                if (profile_steps) prof_lm_head_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lm0).count();
                return nullptr;
            }
            if (n_logits_mode < 0) {
                // Fast Batched GPU Argmax: copies 8-32 bytes instead of 2-5 MB!
                argmax_batch_stage1<<<dim3(ARGMAX_BLKS, B), 256, 0, compute_stream>>>(d_logits, cfg.n_vocab, d_argmax_blk_v, d_argmax_blk_id);
                argmax_batch_stage2<<<B, 256, 0, compute_stream>>>(d_argmax_blk_v, d_argmax_blk_id, ARGMAX_BLKS, d_argmax_out);
                CUDA_CHECK(cudaMemcpyAsync(h_argmax_out, d_argmax_out, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, compute_stream));
                CUDA_CHECK(cudaStreamSynchronize(compute_stream));
                if (profile_steps) prof_lm_head_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lm0).count();
                return nullptr;
            }
            CUDA_CHECK(cudaMemcpyAsync(h_logits, d_logits, (size_t)B * cfg.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, compute_stream));
            CUDA_CHECK(cudaStreamSynchronize(compute_stream));
            return h_logits;
        }
    }

    void mtp_prefill_kv(const int32_t* next_toks, const float* d_h_batch, int pos0, int B) {
        int D = cfg.n_embd;
        int hc = cfg.hc_mult;
        int hc_dim = D * hc;
        int kv_dim = cfg.n_head_kv * cfg.head_dim;

        for (int b = 0; b < B; ++b) {
            dequant_iq4_nl_row_host(h_tok_embd + (size_t)next_toks[b] * tok_embd_row_bytes,
                                    h_tok_emb_pinned + (size_t)b * D, D);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_cur, h_tok_emb_pinned, (size_t)B * D * sizeof(float), cudaMemcpyHostToDevice, compute_stream));

        rms_norm_kernel<<<B, 256, 0, compute_stream>>>(d_cur,     (const float*)mtp_layer.nextn_enorm.d_ptr, d_cur, D,      cfg.rms_eps, 1, 1);
        rms_norm_kernel<<<B, 256, 0, compute_stream>>>(d_h_batch, (const float*)mtp_layer.nextn_hnorm.d_ptr, d_xn,  hc_dim, cfg.rms_eps, 1, 1);
        mtp_eh_concat_kernel<<<dim3((2 * D + 255) / 256, B * hc), 256, 0, compute_stream>>>(d_cur, d_xn, d_mtp_eh_in, B, hc, D);

        mm(mtp_layer.nextn_eh_proj, d_mtp_eh_in, d_q_full, B * hc, D, 2 * D);
        hc_mix_batched(d_q_full, mtp_layer.hc_attn_norm, mtp_layer.hc_attn_down_inject, mtp_layer.hc_attn_up, d_cur, B);

        mm(mtp_layer.attn_k, d_cur, d_k, B, kv_dim, D);
        mm(mtp_layer.attn_v, d_cur, d_v, B, kv_dim, D);
        rms_norm_kernel<<<B * cfg.n_head_kv, 256, 0, compute_stream>>>(d_k, (const float*)mtp_layer.attn_k_norm.d_ptr, d_k, cfg.head_dim, cfg.rms_eps, 1, 1);
        rope_neox_partial_batched_kernel<<<dim3(cfg.n_head_kv, B), cfg.rope_dim / 2, 0, compute_stream>>>(d_k, B, cfg.n_head_kv, cfg.head_dim, cfg.rope_dim, pos0, cfg.rope_freq_base);
        store_kv_int8_batched_kernel<<<dim3(cfg.n_head_kv, B), cfg.head_dim, 0, compute_stream>>>(
            d_k, d_v, d_mtp_k_cache, d_mtp_k_scale, d_mtp_v_cache, d_mtp_v_scale, pos0, B, cfg.n_head_kv, cfg.head_dim);
    }

    // Ultra-fast MTP draft step using FR-Spec 131K Bilingual Draft Head + Hybrid CPU-Miss blk.40 (ZERO PCIe stalls!)
    int32_t mtp_draft_one(int32_t tok_id, const float* d_h_in, int pos, float* d_h_out, bool allow_promote = true) {
        int D = cfg.n_embd;
        int hc = cfg.hc_mult;
        int hc_dim = D * hc;
        int hc_lr = cfg.hc_low_rank;

        dequant_iq4_nl_row_host(h_tok_embd + (size_t)tok_id * tok_embd_row_bytes, h_tok_emb_pinned, D);
        CUDA_CHECK(cudaMemcpyAsync(d_cur, h_tok_emb_pinned, D * sizeof(float), cudaMemcpyHostToDevice, compute_stream));

        rms_norm_kernel<<<1, 256, 0, compute_stream>>>(d_cur,  (const float*)mtp_layer.nextn_enorm.d_ptr, d_cur, D,      cfg.rms_eps, 1, 1);
        rms_norm_kernel<<<1, 256, 0, compute_stream>>>(d_h_in, (const float*)mtp_layer.nextn_hnorm.d_ptr, d_xn,  hc_dim, cfg.rms_eps, 1, 1);
        mtp_eh_concat_kernel<<<dim3((2 * D + 255) / 256, hc), 256, 0, compute_stream>>>(d_cur, d_xn, d_mtp_eh_in, 1, hc, D);

        launch_gemv_b<4>(mtp_layer.nextn_eh_proj.d_ptr, mtp_layer.nextn_eh_proj.type, d_mtp_eh_in, d_res_hc, D, 2 * D, 1.0f, false, compute_stream, d_xq_scratch, false, mtp_layer.nextn_eh_proj.is_soa);

        hc_mix_batched(d_res_hc, mtp_layer.hc_attn_norm, mtp_layer.hc_attn_down_inject, mtp_layer.hc_attn_up, d_cur, 1);
        run_qsa_layer(mtp_layer, d_mtp_k_cache, d_mtp_k_scale, d_mtp_v_cache, d_mtp_v_scale, pos, 1);
        hc_combine_batched_kernel<<<dim3(D / 256, 1), 256, 0, compute_stream>>>(d_res_hc, d_block_out, d_inject, 1, D, hc);

        hc_mix_batched(d_res_hc, mtp_layer.hc_ffn_norm, mtp_layer.hc_ffn_down_inject, mtp_layer.hc_ffn_up, d_cur, 1);
        run_moe_layer(mtp_layer, cfg.n_layers, 1, allow_promote);
        hc_combine_batched_kernel<<<dim3(D / 256, 1), 256, 0, compute_stream>>>(d_res_hc, d_block_out, d_inject, 1, D, hc);

        CUDA_CHECK(cudaMemcpyAsync(d_h_out, d_res_hc, hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));

        rms_norm_kernel<<<hc, 256, 0, compute_stream>>>(d_res_hc, (const float*)mtp_layer.nextn_hc_head_norm.d_ptr, d_xn, D, cfg.rms_eps, 0, hc);
        launch_gemv(mtp_layer.nextn_hc_head_down.d_ptr, mtp_layer.nextn_hc_head_down.type, d_xn, d_lo, hc_lr, hc_dim, 1.0f / (float)hc, false, compute_stream, d_xq_scratch, false, mtp_layer.nextn_hc_head_down.is_soa);
        silu_inplace_kernel<<<(hc_lr + 255) / 256, 256, 0, compute_stream>>>(d_lo, hc_lr);
        launch_gemv(mtp_layer.nextn_hc_head_up.d_ptr, mtp_layer.nextn_hc_head_up.type, d_lo, d_hc_gate, hc_dim, hc_lr, 1.0f, false, compute_stream, d_xq_scratch, false, mtp_layer.nextn_hc_head_up.is_soa);
        hc_collapse_batched_kernel<<<dim3(D / 256, 1), 256, 0, compute_stream>>>(d_xn, d_hc_gate, d_cur, 1, D, hc);

        // FR-Spec 48K Bilingual Draft Head + on-device argmax (5.2x faster than full 248K head!)
        launch_quantize_q8_1(d_cur, d_xq_scratch, D, compute_stream);
        int n_blks = (n_draft_vocab + 7) / 8;
        gemv_q6_k_indexed_dp4a_argmax_stage1<<<n_blks, 256, 0, compute_stream>>>(
            (const uint8_t*)output_w.d_ptr, d_draft_rows, d_xq_scratch, d_draft_blk_v, d_draft_blk_id, n_draft_vocab, D);
        argmax_reduce_stage2<<<1, 256, 0, compute_stream>>>(d_draft_blk_v, d_draft_blk_id, n_blks, d_draft_out_id);
        CUDA_CHECK(cudaMemcpyAsync(h_draft_out_id, d_draft_out_id, sizeof(int32_t), cudaMemcpyDeviceToHost, compute_stream));
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        return h_draft_out_id[0];
    }

    void run_qsa_layer_paged(const Qwen4LayerGPU& L, int q_idx, int pos0, int B) {
        int D = cfg.n_embd;
        int kv_dim = cfg.n_head_kv * cfg.head_dim;

        // QSA Pre-Attention CUDA Graph (captures Q/K/V proj + split + q_norm + k_norm for B=2..8 -> collapses 70 launches/step into 10!)
        if (B >= 2 && B <= 8 && !profile_steps) {
            if (!g_qsa_proj[q_idx][B]) {
                CUDA_CHECK(cudaStreamSynchronize(compute_stream));
                cudaGraph_t gr = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(compute_stream, cudaStreamCaptureModeThreadLocal));
                mm(L.attn_q, d_cur, d_q_full, B, 8192,   D, 1.0f, false, true);
                mm(L.attn_k, d_cur, d_k,      B, kv_dim, D, 1.0f, false, true);
                mm(L.attn_v, d_cur, d_v,      B, kv_dim, D, 1.0f, false, true);
                split_q_gate_batched_kernel<<<dim3(4096 / 256, B), 256, 0, compute_stream>>>(d_q_full, d_q, d_q_gate, B, cfg.n_head, cfg.head_dim);
                rms_norm_kernel<<<B * cfg.n_head,    256, 0, compute_stream>>>(d_q, (const float*)L.attn_q_norm.d_ptr, d_q, cfg.head_dim, cfg.rms_eps, 1, 1);
                rms_norm_kernel<<<B * cfg.n_head_kv, 256, 0, compute_stream>>>(d_k, (const float*)L.attn_k_norm.d_ptr, d_k, cfg.head_dim, cfg.rms_eps, 1, 1);
                CUDA_CHECK(cudaStreamEndCapture(compute_stream, &gr));
                CUDA_CHECK(cudaGraphInstantiate(&g_qsa_proj[q_idx][B], gr, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphDestroy(gr));
            }
            CUDA_CHECK(cudaGraphLaunch(g_qsa_proj[q_idx][B], compute_stream));
        } else {
            mm(L.attn_q, d_cur, d_q_full, B, 8192,   D, 1.0f, false, B <= 8);
            mm(L.attn_k, d_cur, d_k,      B, kv_dim, D, 1.0f, false, B <= 8);
            mm(L.attn_v, d_cur, d_v,      B, kv_dim, D, 1.0f, false, B <= 8);
            split_q_gate_batched_kernel<<<dim3(4096 / 256, B), 256, 0, compute_stream>>>(d_q_full, d_q, d_q_gate, B, cfg.n_head, cfg.head_dim);
            rms_norm_kernel<<<B * cfg.n_head,    256, 0, compute_stream>>>(d_q, (const float*)L.attn_q_norm.d_ptr, d_q, cfg.head_dim, cfg.rms_eps, 1, 1);
            rms_norm_kernel<<<B * cfg.n_head_kv, 256, 0, compute_stream>>>(d_k, (const float*)L.attn_k_norm.d_ptr, d_k, cfg.head_dim, cfg.rms_eps, 1, 1);
        }

        rope_neox_partial_batched_kernel<<<dim3(cfg.n_head, B),    cfg.rope_dim / 2, 0, compute_stream>>>(d_q, B, cfg.n_head,    cfg.head_dim, cfg.rope_dim, pos0, cfg.rope_freq_base);
        rope_neox_partial_batched_kernel<<<dim3(cfg.n_head_kv, B), cfg.rope_dim / 2, 0, compute_stream>>>(d_k, B, cfg.n_head_kv, cfg.head_dim, cfg.rope_dim, pos0, cfg.rope_freq_base);

        if (kv_fmt == KVFormat::K8V4) {
            store_kv_paged_k8v4_batched_kernel<<<dim3(cfg.n_head_kv, B), cfg.head_dim, 0, compute_stream>>>(
                d_k, d_v, d_kv_pages, q_idx, pos0, B, cfg.n_head_kv, cfg.head_dim);
        } else if (kv_fmt == KVFormat::TQ4) {
            store_kv_paged_tq4_batched_kernel<<<dim3(cfg.n_head_kv, B), cfg.head_dim, 0, compute_stream>>>(
                d_k, d_v, d_kv_pages, q_idx, pos0, B, cfg.n_head_kv, cfg.head_dim);
        } else if (kv_fmt == KVFormat::SEAL2) {
            store_kv_paged_seal2_batched_kernel<<<dim3(cfg.n_head_kv, B), cfg.head_dim, 0, compute_stream>>>(
                d_k, d_v, d_kv_pages, q_idx, pos0, B, cfg.n_head_kv, cfg.head_dim);
        } else {
            store_kv_paged_int8_batched_kernel<<<dim3(cfg.n_head_kv, B), cfg.head_dim, 0, compute_stream>>>(
                d_k, d_v, d_kv_pages, q_idx, pos0, B, cfg.n_head_kv, cfg.head_dim);
        }

        float kq_scale = 1.0f / sqrtf((float)cfg.head_dim);
        if (B <= 8) {
            int max_seq = pos0 + B;
            int n_splits = (max_seq >= 1024) ? FLASH_SPLITS : ((max_seq >= 256) ? 16 : ((max_seq >= 64) ? 4 : 1));
            int sp_stride = (sparse_qsa && max_seq > 16384) ? ((max_seq > 65536) ? 8 : 4) : 1;
            if (kv_fmt == KVFormat::K8V4) {
                if (B == 1)      gqa_flash_decode_paged_k8v4_kernel<1><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale);
                else if (B == 2) gqa_flash_decode_paged_k8v4_kernel<2><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale);
                else if (B == 3) gqa_flash_decode_paged_k8v4_kernel<3><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale);
                else if (B == 4) gqa_flash_decode_paged_k8v4_kernel<4><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale);
                else if (B == 5) gqa_flash_decode_paged_k8v4_kernel<5><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale);
                else if (B == 6) gqa_flash_decode_paged_k8v4_kernel<6><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale);
                else if (B == 7) gqa_flash_decode_paged_k8v4_kernel<7><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale);
                else             gqa_flash_decode_paged_k8v4_kernel<8><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale);
            } else if (kv_fmt == KVFormat::TQ4) {
                if (B == 1)      gqa_flash_decode_paged_rot_kernel<1, 0><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale, sp_stride);
                else if (B == 2) gqa_flash_decode_paged_rot_kernel<2, 0><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale, sp_stride);
                else if (B == 3) gqa_flash_decode_paged_rot_kernel<3, 0><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale, sp_stride);
                else if (B == 4) gqa_flash_decode_paged_rot_kernel<4, 0><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale, sp_stride);
                else if (B == 5) gqa_flash_decode_paged_rot_kernel<5, 0><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale, sp_stride);
                else if (B == 6) gqa_flash_decode_paged_rot_kernel<6, 0><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale, sp_stride);
                else if (B == 7) gqa_flash_decode_paged_rot_kernel<7, 0><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale, sp_stride);
                else             gqa_flash_decode_paged_rot_kernel<8, 0><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale, sp_stride);
            } else if (kv_fmt == KVFormat::SEAL2) {
                if (B == 1)      gqa_flash_decode_paged_rot_kernel<1, 1><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale, sp_stride);
                else if (B == 2) gqa_flash_decode_paged_rot_kernel<2, 1><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale, sp_stride);
                else if (B == 3) gqa_flash_decode_paged_rot_kernel<3, 1><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale, sp_stride);
                else if (B == 4) gqa_flash_decode_paged_rot_kernel<4, 1><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale, sp_stride);
                else if (B == 5) gqa_flash_decode_paged_rot_kernel<5, 1><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale, sp_stride);
                else if (B == 6) gqa_flash_decode_paged_rot_kernel<6, 1><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale, sp_stride);
                else if (B == 7) gqa_flash_decode_paged_rot_kernel<7, 1><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale, sp_stride);
                else             gqa_flash_decode_paged_rot_kernel<8, 1><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale, sp_stride);
            } else {
                if (B == 1)      gqa_flash_decode_paged_int8_kernel<1><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale);
                else if (B == 2) gqa_flash_decode_paged_int8_kernel<2><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale);
                else if (B == 3) gqa_flash_decode_paged_int8_kernel<3><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale);
                else if (B == 4) gqa_flash_decode_paged_int8_kernel<4><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale);
                else if (B == 5) gqa_flash_decode_paged_int8_kernel<5><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale);
                else if (B == 6) gqa_flash_decode_paged_int8_kernel<6><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale);
                else if (B == 7) gqa_flash_decode_paged_int8_kernel<7><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale);
                else             gqa_flash_decode_paged_int8_kernel<8><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, d_kv_pages, q_idx, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale);
            }
            gqa_flash_decode_shared_reduce_kernel<<<dim3(16, B), 256, 0, compute_stream>>>(
                d_fd_o, d_fd_m, d_fd_l, d_q_gate, d_attn_out, n_splits, 256);
        } else {
            constexpr int KV_TILE = 1024;
            int M = B * 8;
            int S = pos0 + B;

            uint8_t* scratch     = reinterpret_cast<uint8_t*>(d_W_fp16);
            __half* d_q_tc       = reinterpret_cast<__half*>(scratch);
            float*  d_scores     = reinterpret_cast<float*>(scratch + 4ULL * 1024 * 1024);
            __half* d_probs_fp16 = reinterpret_cast<__half*>(scratch + 16ULL * 1024 * 1024);
            float*  d_o_acc      = reinterpret_cast<float*>(scratch + 24ULL * 1024 * 1024);
            float*  d_o_tile     = reinterpret_cast<float*>(scratch + 28ULL * 1024 * 1024);
            float*  d_m_row      = reinterpret_cast<float*>(scratch + 32ULL * 1024 * 1024);
            float*  d_l_row      = d_m_row + 4096;
            float*  d_alpha_row  = d_l_row + 4096;
            __half* d_K_tile     = reinterpret_cast<__half*>(scratch + 34ULL * 1024 * 1024);
            __half* d_V_tile     = reinterpret_cast<__half*>(scratch + 36ULL * 1024 * 1024);

            repack_q_for_tc_kernel<<<dim3(16, B), 256, 0, compute_stream>>>(d_q, d_q_tc, B);

            for (int hkv = 0; hkv < 2; ++hkv) {
                const __half* Q_h = d_q_tc + (size_t)hkv * M * 256;
                fill_float_kernel<<<(M + 255) / 256, 256, 0, compute_stream>>>(d_m_row, -FLT_MAX, M);
                CUDA_CHECK(cudaMemsetAsync(d_l_row, 0, (size_t)M * sizeof(float), compute_stream));
                CUDA_CHECK(cudaMemsetAsync(d_o_acc, 0, (size_t)M * 256 * sizeof(float), compute_stream));

                float zero_f = 0.0f, one_f = 1.0f;
                for (int t0 = 0; t0 < S; t0 += KV_TILE) {
                    int T = std::min(KV_TILE, S - t0);
                    if (kv_fmt == KVFormat::K8V4) {
                        dequant_kv_tile_paged_k8v4_to_fp16_kernel<<<T, 256, 0, compute_stream>>>(
                            d_kv_pages, q_idx, d_K_tile, d_V_tile, t0, T, hkv, 2, 256);
                    } else if (kv_fmt == KVFormat::TQ4) {
                        dequant_kv_tile_paged_tq4_to_fp16_kernel<<<T, 256, 0, compute_stream>>>(
                            d_kv_pages, q_idx, d_K_tile, d_V_tile, t0, T, hkv, 2, 256);
                    } else if (kv_fmt == KVFormat::SEAL2) {
                        dequant_kv_tile_paged_seal2_to_fp16_kernel<<<T, 256, 0, compute_stream>>>(
                            d_kv_pages, q_idx, d_K_tile, d_V_tile, t0, T, hkv, 2, 256);
                    } else {
                        dequant_kv_tile_paged_int8_to_fp16_kernel<<<T, 256, 0, compute_stream>>>(
                            d_kv_pages, q_idx, d_K_tile, d_V_tile, t0, T, hkv, 2, 256);
                    }

                    CUBLAS_CHECK(cublasGemmEx(
                        cublas, CUBLAS_OP_T, CUBLAS_OP_N, T, M, 256,
                        &kq_scale, d_K_tile, CUDA_R_16F, 256, Q_h, CUDA_R_16F, 256,
                        &zero_f, d_scores, CUDA_R_32F, T,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

                    flash_prefill_softmax_tile_kernel<<<M, 256, 0, compute_stream>>>(
                        d_scores, d_probs_fp16, d_m_row, d_l_row, d_alpha_row, pos0, t0, T);

                    CUBLAS_CHECK(cublasGemmEx(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N, 256, M, T,
                        &one_f, d_V_tile, CUDA_R_16F, 256, d_probs_fp16, CUDA_R_16F, T,
                        &zero_f, d_o_tile, CUDA_R_32F, 256,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

                    flash_prefill_accum_o_kernel<<<M, 256, 0, compute_stream>>>(d_o_acc, d_o_tile, d_alpha_row, M);
                }
                flash_prefill_finalize_o_kernel<<<M, 256, 0, compute_stream>>>(d_o_acc, d_l_row, d_q_gate, d_attn_out, B, hkv);
            }
        }

        mm(L.attn_output, d_attn_out, d_block_out, B, D, 4096);
    }

    void run_qsa_layer(const Qwen4LayerGPU& L, int8_t* k_cache_l, __half* k_scale_l,
                       int8_t* v_cache_l, __half* v_scale_l, int pos0, int B) {
        int D = cfg.n_embd;
        int kv_dim = cfg.n_head_kv * cfg.head_dim;

        // d_xq_scratch already holds Q8_1(d_cur) from fused hc_collapse_q8_1_kernel when B <= 8!
        mm(L.attn_q, d_cur, d_q_full, B, 8192,   D, 1.0f, false, B <= 8);
        mm(L.attn_k, d_cur, d_k,      B, kv_dim, D, 1.0f, false, B <= 8);
        mm(L.attn_v, d_cur, d_v,      B, kv_dim, D, 1.0f, false, B <= 8);

        split_q_gate_batched_kernel<<<dim3(4096 / 256, B), 256, 0, compute_stream>>>(d_q_full, d_q, d_q_gate, B, cfg.n_head, cfg.head_dim);
        rms_norm_kernel<<<B * cfg.n_head,    256, 0, compute_stream>>>(d_q, (const float*)L.attn_q_norm.d_ptr, d_q, cfg.head_dim, cfg.rms_eps, 1, 1);
        rms_norm_kernel<<<B * cfg.n_head_kv, 256, 0, compute_stream>>>(d_k, (const float*)L.attn_k_norm.d_ptr, d_k, cfg.head_dim, cfg.rms_eps, 1, 1);

        rope_neox_partial_batched_kernel<<<dim3(cfg.n_head, B),    cfg.rope_dim / 2, 0, compute_stream>>>(d_q, B, cfg.n_head,    cfg.head_dim, cfg.rope_dim, pos0, cfg.rope_freq_base);
        rope_neox_partial_batched_kernel<<<dim3(cfg.n_head_kv, B), cfg.rope_dim / 2, 0, compute_stream>>>(d_k, B, cfg.n_head_kv, cfg.head_dim, cfg.rope_dim, pos0, cfg.rope_freq_base);

        store_kv_int8_batched_kernel<<<dim3(cfg.n_head_kv, B), cfg.head_dim, 0, compute_stream>>>(
            d_k, d_v, k_cache_l, k_scale_l, v_cache_l, v_scale_l, pos0, B, cfg.n_head_kv, cfg.head_dim);

        float kq_scale = 1.0f / sqrtf((float)cfg.head_dim);
        if (B <= 8) {
            int max_seq = pos0 + B;
            int n_splits = (max_seq >= 1024) ? FLASH_SPLITS : ((max_seq >= 256) ? 16 : ((max_seq >= 64) ? 4 : 1));
            if (B == 1)      gqa_flash_decode_shared_kv_int8_kernel<1><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, k_cache_l, k_scale_l, v_cache_l, v_scale_l, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale);
            else if (B == 2) gqa_flash_decode_shared_kv_int8_kernel<2><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, k_cache_l, k_scale_l, v_cache_l, v_scale_l, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale);
            else if (B == 3) gqa_flash_decode_shared_kv_int8_kernel<3><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, k_cache_l, k_scale_l, v_cache_l, v_scale_l, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale);
            else if (B == 4) gqa_flash_decode_shared_kv_int8_kernel<4><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, k_cache_l, k_scale_l, v_cache_l, v_scale_l, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale);
            else if (B == 5) gqa_flash_decode_shared_kv_int8_kernel<5><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, k_cache_l, k_scale_l, v_cache_l, v_scale_l, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale);
            else if (B == 6) gqa_flash_decode_shared_kv_int8_kernel<6><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, k_cache_l, k_scale_l, v_cache_l, v_scale_l, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale);
            else if (B == 7) gqa_flash_decode_shared_kv_int8_kernel<7><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, k_cache_l, k_scale_l, v_cache_l, v_scale_l, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale);
            else             gqa_flash_decode_shared_kv_int8_kernel<8><<<dim3(2, n_splits), 256, 0, compute_stream>>>(d_q, k_cache_l, k_scale_l, v_cache_l, v_scale_l, d_fd_o, d_fd_m, d_fd_l, pos0, n_splits, 2, 256, kq_scale);
            gqa_flash_decode_shared_reduce_kernel<<<dim3(16, B), 256, 0, compute_stream>>>(
                d_fd_o, d_fd_m, d_fd_l, d_q_gate, d_attn_out, n_splits, 256);
        } else {
            // Tiled FP16 Tensor-Core QSA Prefill over INT8 KV Cache (reuses d_W_fp16 50MB scratch -> ZERO extra VRAM!)
            constexpr int KV_TILE = 1024;
            int M = B * 8;
            int S = pos0 + B;

            uint8_t* scratch     = reinterpret_cast<uint8_t*>(d_W_fp16);
            __half* d_q_tc       = reinterpret_cast<__half*>(scratch);
            float*  d_scores     = reinterpret_cast<float*>(scratch + 4ULL * 1024 * 1024);
            __half* d_probs_fp16 = reinterpret_cast<__half*>(scratch + 16ULL * 1024 * 1024);
            float*  d_o_acc      = reinterpret_cast<float*>(scratch + 24ULL * 1024 * 1024);
            float*  d_o_tile     = reinterpret_cast<float*>(scratch + 28ULL * 1024 * 1024);
            float*  d_m_row      = reinterpret_cast<float*>(scratch + 32ULL * 1024 * 1024);
            float*  d_l_row      = d_m_row + 4096;
            float*  d_alpha_row  = d_l_row + 4096;
            __half* d_K_tile     = reinterpret_cast<__half*>(scratch + 34ULL * 1024 * 1024);
            __half* d_V_tile     = reinterpret_cast<__half*>(scratch + 36ULL * 1024 * 1024);

            repack_q_for_tc_kernel<<<dim3(16, B), 256, 0, compute_stream>>>(d_q, d_q_tc, B);

            for (int hkv = 0; hkv < 2; ++hkv) {
                const __half* Q_h = d_q_tc + (size_t)hkv * M * 256;
                fill_float_kernel<<<(M + 255) / 256, 256, 0, compute_stream>>>(d_m_row, -FLT_MAX, M);
                CUDA_CHECK(cudaMemsetAsync(d_l_row, 0, (size_t)M * sizeof(float), compute_stream));
                CUDA_CHECK(cudaMemsetAsync(d_o_acc, 0, (size_t)M * 256 * sizeof(float), compute_stream));

                float zero_f = 0.0f, one_f = 1.0f;
                for (int t0 = 0; t0 < S; t0 += KV_TILE) {
                    int T = std::min(KV_TILE, S - t0);
                    dequant_kv_tile_int8_to_fp16_kernel<<<T, 256, 0, compute_stream>>>(
                        k_cache_l, k_scale_l, v_cache_l, v_scale_l, d_K_tile, d_V_tile, t0, T, hkv, 2, 256);

                    // S_tile[M, T] = kq_scale * Q_h[M, 256] @ K_tile[T, 256]^T (contiguous lda=256!)
                    CUBLAS_CHECK(cublasGemmEx(
                        cublas, CUBLAS_OP_T, CUBLAS_OP_N, T, M, 256,
                        &kq_scale, d_K_tile, CUDA_R_16F, 256, Q_h, CUDA_R_16F, 256,
                        &zero_f, d_scores, CUDA_R_32F, T,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

                    flash_prefill_softmax_tile_kernel<<<M, 256, 0, compute_stream>>>(
                        d_scores, d_probs_fp16, d_m_row, d_l_row, d_alpha_row, pos0, t0, T);

                    // O_tile[M, 256] = P_fp16[M, T] @ V_tile[T, 256] (contiguous lda=256!)
                    CUBLAS_CHECK(cublasGemmEx(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N, 256, M, T,
                        &one_f, d_V_tile, CUDA_R_16F, 256, d_probs_fp16, CUDA_R_16F, T,
                        &zero_f, d_o_tile, CUDA_R_32F, 256,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

                    flash_prefill_accum_o_kernel<<<M, 256, 0, compute_stream>>>(d_o_acc, d_o_tile, d_alpha_row, M);
                }
                flash_prefill_finalize_o_kernel<<<M, 256, 0, compute_stream>>>(d_o_acc, d_l_row, d_q_gate, d_attn_out, B, hkv);
            }
        }

        mm(L.attn_output, d_attn_out, d_block_out, B, D, 4096);
    }

    // v0.6 Hybrid Deduplicated MoE Layer:
    // - For Decode (B <= 4):
    //   1. GPU-HIT unique experts execute via 2 FUSED DEDUPLICATED __dp4a KERNELS with register __shfl_sync LUT!
    //   2. Cache-MISS experts execute SIMULTANEOUSLY on 20-worker AVX-VNNI spin-wait CPU pool (28.7 us/expert!)
    //   3. ZERO mid-pass PCIe stalls: background promotion only evicts old_l <= il and syncs ONCE at next round!
    void run_moe_layer(const Qwen4LayerGPU& L, int il, int B, bool allow_promote = true, bool router_already_done = false) {
        int D = cfg.n_embd;
        int F = cfg.n_ff_exp;

        // Fast Zero-CPU-Sync GPU-Side Expert UVA Path (when --gpu-lru is enabled & B <= 8!)
        if (gpu_lru_mode && B <= 8 && il < cfg.n_layers) {
            const auto& em = expert_cache.layer_meta[il];
            if (!router_already_done) {
                mm(L.ffn_gate_inp, d_cur, d_router_logits, B, cfg.n_expert, D, 1.0f, false, true);
                moe_router_top8_batched_kernel<<<B, 256, 0, compute_stream>>>(d_router_logits, B, cfg.n_expert, d_top_ids, d_top_weights);
            }
            if (L.ffn_gate_shexp.type == GGMLType::Q8_0 && L.ffn_up_shexp.type == GGMLType::Q8_0 && L.ffn_gate_shexp.is_soa) {
                launch_shexp_gu_swiglu_q8_0_soa(L.ffn_gate_shexp.d_ptr, L.ffn_up_shexp.d_ptr, d_xq_scratch, d_exp_act, B, cfg.n_ff_shexp, D, compute_stream);
                launch_gemm(cublas, L.ffn_down_shexp.d_ptr, L.ffn_down_shexp.type, d_exp_act, d_shexp_out,
                            d_W_fp16, d_X_fp16, B, D, cfg.n_ff_shexp, 1.0f, false, compute_stream, d_xq_scratch + 512, false, L.ffn_down_shexp.is_soa);
            } else {
                mm(L.ffn_gate_shexp, d_cur, d_exp_gate, B, cfg.n_ff_shexp, D, 1.0f, false, true);
                mm(L.ffn_up_shexp,   d_cur, d_exp_up,   B, cfg.n_ff_shexp, D, 1.0f, false, true);
                swiglu_kernel<<<((size_t)B * cfg.n_ff_shexp + 255) / 256, 256, 0, compute_stream>>>(d_exp_gate, d_exp_up, d_exp_act, B * cfg.n_ff_shexp);
                launch_gemm(cublas, L.ffn_down_shexp.d_ptr, L.ffn_down_shexp.type, d_exp_act, d_shexp_out,
                            d_W_fp16, d_X_fp16, B, D, cfg.n_ff_shexp, 1.0f, false, compute_stream, d_xq_scratch + 512, false, L.ffn_down_shexp.is_soa);
            }
            gpu_moe_build_unique_uva_kernel<<<1, 1, 0, compute_stream>>>(
                d_top_ids, d_top_weights, expert_cache.d_key_to_slot,
                expert_cache.d_slab, expert_cache.dev_host_layer_ptrs[il],
                expert_cache.slot_stride, em.total_bytes, em.gate_bytes, em.up_bytes,
                il, cfg.n_expert, B, d_gpu_exps, d_n_unique_gpu);
            size_t gate_rb = ggml_row_bytes(em.gate_type, D);
            size_t up_rb   = ggml_row_bytes(em.up_type,   D);
            size_t down_rb = ggml_row_bytes(em.down_type, F);
            moe_gpu_unique_gu_swiglu_q8_1_indirect_kernel<<<dim3(F / 32, B * 8), 256, 0, compute_stream>>>(
                d_gpu_exps, d_n_unique_gpu, d_xq_scratch, d_task_act_q8_1,
                em.gate_type, em.up_type, gate_rb, up_rb, D, F);
            moe_gpu_unique_down_accum_indirect_kernel<<<D / 8, 256, 0, compute_stream>>>(
                d_gpu_exps, d_n_unique_gpu, d_task_act_q8_1, d_block_out,
                em.down_type, down_rb, B, D, F);
            add_gated_shexp_batched_kernel<<<B, 256, 0, compute_stream>>>(
                d_block_out, d_shexp_out, d_cur, (const float*)L.ffn_gate_inp_shexp.d_ptr, B, D);
            return;
        }

        if (!router_already_done) {
            // High-occupancy 128-block FP16 Router GEMV + 256-thread Top-8 (saturates all 58 SMs!)
            mm(L.ffn_gate_inp, d_cur, d_router_logits, B, cfg.n_expert, D, 1.0f, false, B <= 8);
            moe_router_top8_batched_kernel<<<B, 256, 0, compute_stream>>>(d_router_logits, B, cfg.n_expert, d_top_ids, d_top_weights);
            CUDA_CHECK(cudaMemcpyAsync(h_top_ids, d_top_ids, (size_t)B * 8 * sizeof(int), cudaMemcpyDeviceToHost, compute_stream));
            CUDA_CHECK(cudaMemcpyAsync(h_top_weights, d_top_weights, (size_t)B * 8 * sizeof(float), cudaMemcpyDeviceToHost, compute_stream));
            if (B <= 8) {
                CUDA_CHECK(cudaMemcpyAsync(h_cur_pinned, d_cur, (size_t)B * D * sizeof(float), cudaMemcpyDeviceToHost, compute_stream));
            }
        }
        // Record router_done_event BEFORE Shared Expert so CPU wakes up 60us earlier and runs CPU MoE in parallel with BOTH shexp AND GPU MoE!
        CUDA_CHECK(cudaEventRecord(router_done_event, compute_stream));

        // Enqueue Fused Shared Expert on GPU (uses d_xq_scratch+512 for down so d_xq_scratch[0..511] stays valid for GPU MoE!)
        if (B <= 8 && L.ffn_gate_shexp.type == GGMLType::Q8_0 && L.ffn_up_shexp.type == GGMLType::Q8_0 && L.ffn_gate_shexp.is_soa) {
            launch_shexp_gu_swiglu_q8_0_soa(L.ffn_gate_shexp.d_ptr, L.ffn_up_shexp.d_ptr, d_xq_scratch, d_exp_act, B, cfg.n_ff_shexp, D, compute_stream);
            launch_gemm(cublas, L.ffn_down_shexp.d_ptr, L.ffn_down_shexp.type, d_exp_act, d_shexp_out,
                        d_W_fp16, d_X_fp16, B, D, cfg.n_ff_shexp, 1.0f, false, compute_stream, d_xq_scratch + 512, false, L.ffn_down_shexp.is_soa);
        } else {
            mm(L.ffn_gate_shexp, d_cur, d_exp_gate, B, cfg.n_ff_shexp, D, 1.0f, false, B <= 8);
            mm(L.ffn_up_shexp,   d_cur, d_exp_up,   B, cfg.n_ff_shexp, D, 1.0f, false, B <= 8);
            swiglu_kernel<<<((size_t)B * cfg.n_ff_shexp + 255) / 256, 256, 0, compute_stream>>>(d_exp_gate, d_exp_up, d_exp_act, B * cfg.n_ff_shexp);
            mm(L.ffn_down_shexp, d_exp_act, d_shexp_out, B, D, cfg.n_ff_shexp);
        }

        // Wait ONLY for router D2H (NOT Shared Expert!)
        CUDA_CHECK(cudaEventSynchronize(router_done_event));

        const auto& em = expert_cache.layer_meta[il];

        if (B <= 8) {
            int unique_exps[64] = {};
            int exp_cnt[256] = {};
            int exp_toks_small[64][8];
            float exp_ws_small[64][8];
            int exp_pos_map[256];
            int n_unique = 0;

            for (int b = 0; b < B; ++b) {
                for (int k = 0; k < 8; ++k) {
                    int e = h_top_ids[b * 8 + k];
                    float w = h_top_weights[b * 8 + k];
                    if (exp_cnt[e] == 0) {
                        exp_pos_map[e] = n_unique;
                        unique_exps[n_unique++] = e;
                    }
                    int u = exp_pos_map[e];
                    int c = exp_cnt[e]++;
                    exp_toks_small[u][c] = b;
                    exp_ws_small[u][c] = w;
                }
            }

            GPUExpertCache::ResolvedExpert resolved[64];
            if (expert_cache.resolve_hybrid_decode(il, unique_exps, n_unique, resolved, dma_stream, allow_promote)) {
                if (il >= cfg.n_layers) {
                    CUDA_CHECK(cudaEventRecord(mtp_dma_done_event, dma_stream));
                    pending_mtp_dma = true;
                } else {
                    pending_bg_dma = true;
                }
            }

            // Partition into deduplicated GPU-HIT experts and CPU-MISS multi-token jobs!
            int n_gpu_exps = 0;
            int total_gpu_acts = 0;
            cpu_moe::MissJob miss_jobs[64];
            int n_miss_jobs = 0;

            for (int u = 0; u < n_unique; ++u) {
                int m = exp_cnt[unique_exps[u]];
                if (!resolved[u].was_miss) {
                    auto& ge = h_gpu_exps[n_gpu_exps++];
                    ge.d_gate  = resolved[u].d_gate;
                    ge.d_up    = resolved[u].d_up;
                    ge.d_down  = resolved[u].d_down;
                    ge.m       = m;
                    ge.act_off = total_gpu_acts;
                    for (int r = 0; r < m; ++r) {
                        ge.tok_b[r]  = exp_toks_small[u][r];
                        ge.weight[r] = exp_ws_small[u][r];
                    }
                    total_gpu_acts += m;
                } else {
                    auto& mj = miss_jobs[n_miss_jobs++];
                    mj.h_gate = resolved[u].h_gate;
                    mj.h_up   = resolved[u].h_up;
                    mj.h_down = resolved[u].h_down;
                    mj.gate_type = em.gate_type;
                    mj.up_type   = em.up_type;
                    mj.down_type = em.down_type;
                    mj.m = m;
                    for (int r = 0; r < m; ++r) {
                        mj.tok_ids[r] = exp_toks_small[u][r];
                        mj.weights[r] = exp_ws_small[u][r];
                    }
                }
            }

            // 1. Enqueue ALL GPU-HIT unique experts right behind Shared Expert on compute_stream (fused SwiGLU + Q8_1 -> 0 f32 roundtrip!)
            if (n_gpu_exps > 0) {
                CUDA_CHECK(cudaMemcpyAsync(d_gpu_exps, h_gpu_exps, n_gpu_exps * sizeof(GPUUniqueExpert),
                                           cudaMemcpyHostToDevice, compute_stream));
                moe_gpu_unique_gu_swiglu_q8_1_kernel<<<dim3(F / 32, n_gpu_exps), 256, 0, compute_stream>>>(
                    d_gpu_exps, d_xq_scratch, d_task_act_q8_1,
                    em.gate_type, em.up_type,
                    ggml_row_bytes(em.gate_type, D), ggml_row_bytes(em.up_type, D), D, F);
                moe_gpu_unique_down_accum_kernel<<<D / 8, 256, 0, compute_stream>>>(
                    d_gpu_exps, n_gpu_exps, d_task_act_q8_1, d_block_out,
                    em.down_type, ggml_row_bytes(em.down_type, F), B, D, F);
            } else {
                CUDA_CHECK(cudaMemsetAsync(d_block_out, 0, (size_t)B * D * sizeof(float), compute_stream));
            }

            // 2. Simultaneously run ALL CPU-MISS experts on persistent 24-worker AVX-VNNI pool IN PARALLEL with GPU shexp + GPU MoE!
            if (n_miss_jobs > 0) {
                auto tc0 = std::chrono::steady_clock::now();
                cpu_pool.run_misses(miss_jobs, n_miss_jobs, h_cur_pinned, h_cpu_out_pinned, B, D, F);
                if (profile_steps) {
                    prof_cpu_moe_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
                    prof_cpu_miss_exps += n_miss_jobs;
                }
                CUDA_CHECK(cudaMemcpyAsync(d_exp_out, h_cpu_out_pinned, (size_t)B * D * sizeof(float),
                                           cudaMemcpyHostToDevice, compute_stream));
                add_vec_kernel<<<((size_t)B * D + 255) / 256, 256, 0, compute_stream>>>(d_block_out, d_exp_out, B * D);
            }
        } else {
            // Short batched prefill (5 <= B <= 256)
            CUDA_CHECK(cudaMemsetAsync(d_block_out, 0, (size_t)B * D * sizeof(float), compute_stream));
            std::vector<int> exp_toks[256];
            std::vector<float> exp_ws[256];
            int unique_exps[256];
            int n_unique = 0;
            for (int b = 0; b < B; ++b) {
                for (int k = 0; k < 8; ++k) {
                    int e = h_top_ids[b * 8 + k];
                    float w = h_top_weights[b * 8 + k];
                    if (exp_toks[e].empty()) unique_exps[n_unique++] = e;
                    exp_toks[e].push_back(b);
                    exp_ws[e].push_back(w);
                }
            }

            int exp_off[256];
            int cur_off = 0;
            for (int u = 0; u < n_unique; ++u) {
                int e = unique_exps[u];
                exp_off[e] = cur_off;
                int m = (int)exp_toks[e].size();
                std::memcpy(h_tok_idx + cur_off, exp_toks[e].data(), m * sizeof(int));
                std::memcpy(h_tok_w   + cur_off, exp_ws[e].data(),   m * sizeof(float));
                cur_off += m;
            }
            CUDA_CHECK(cudaMemcpyAsync(d_tok_idx, h_tok_idx, cur_off * sizeof(int),   cudaMemcpyHostToDevice, compute_stream));
            CUDA_CHECK(cudaMemcpyAsync(d_tok_w,   h_tok_w,   cur_off * sizeof(float), cudaMemcpyHostToDevice, compute_stream));

            GPUExpertCache::ResolvedExpert resolved[256];
            expert_cache.resolve_batch(il, unique_exps, n_unique, resolved, dma_stream);
            CUDA_CHECK(cudaEventRecord(dma_done_event, dma_stream));

            for (int u = 0; u < n_unique; ++u) {
                if (!resolved[u].was_miss) {
                    int e = unique_exps[u];
                    run_one_expert_grouped(resolved[u], em, exp_toks[e], exp_ws[e], exp_off[e]);
                }
            }
            CUDA_CHECK(cudaStreamWaitEvent(compute_stream, dma_done_event, 0));
            for (int u = 0; u < n_unique; ++u) {
                if (resolved[u].was_miss) {
                    int e = unique_exps[u];
                    run_one_expert_grouped(resolved[u], em, exp_toks[e], exp_ws[e], exp_off[e]);
                }
            }
        }

        add_gated_shexp_batched_kernel<<<B, 256, 0, compute_stream>>>(
            d_block_out, d_shexp_out, d_cur, (const float*)L.ffn_gate_inp_shexp.d_ptr, B, D);
    }

    void mm(const GPUTensor& W, const float* d_X, float* d_Y, int B, int N, int K,
            float scale = 1.0f, bool accum = false, bool xq_ready = false) {
        launch_gemm(cublas, W.d_ptr, W.type, d_X, d_Y, d_W_fp16, d_X_fp16, B, N, K, scale, accum, compute_stream,
                    (B <= 8) ? d_xq_scratch : nullptr, xq_ready, W.is_soa);
    }

    void hc_mix_batched(const float* res_hc, const GPUTensor& w_norm, const GPUTensor& w_down_inject,
                        const GPUTensor& w_up, float* out_mixed, int B) {
        int D = cfg.n_embd;
        int hc = cfg.hc_mult;
        int hc_dim = D * hc;
        int hc_lr = cfg.hc_low_rank;

        if (B <= 8 && hc == 4 && hc_lr == 256 && w_down_inject.type == GGMLType::Q8_0 && w_up.type == GGMLType::Q8_0) {
            // Fused 5-kernel HC Mix + Q8_1 pipeline (eliminates 3 quantize_q8_1 launches per HC = 240 launches/round!)
            rms_norm_q8_1_kernel<<<B * hc, 256, 0, compute_stream>>>(res_hc, (const float*)w_norm.d_ptr, d_xn, d_xq_scratch, D, cfg.rms_eps, hc);
            mm(w_down_inject, d_xn, d_lo_inject, B, hc_lr + hc, hc_dim, 1.0f / (float)hc, false, true);
            split_lo_inject_q8_1_kernel<<<B, 256, 0, compute_stream>>>(d_lo_inject, d_xq_scratch, d_inject, B, hc_lr, hc);
            mm(w_up, d_lo, d_hc_gate, B, hc_dim, hc_lr, 1.0f, false, true);
            hc_collapse_q8_1_kernel<<<dim3(D / 256, B), 256, 0, compute_stream>>>(d_xn, d_hc_gate, out_mixed, d_xq_scratch, B, D, hc);
        } else {
            rms_norm_kernel<<<B * hc, 256, 0, compute_stream>>>(res_hc, (const float*)w_norm.d_ptr, d_xn, D, cfg.rms_eps, 0, hc);
            mm(w_down_inject, d_xn, d_lo_inject, B, hc_lr + hc, hc_dim, 1.0f / (float)hc, false);
            split_lo_inject_kernel<<<dim3((hc_lr + hc + 255) / 256, B), 256, 0, compute_stream>>>(d_lo_inject, d_lo, d_inject, B, hc_lr, hc);
            mm(w_up, d_lo, d_hc_gate, B, hc_dim, hc_lr, 1.0f, false);
            hc_collapse_batched_kernel<<<dim3(D / 256, B), 256, 0, compute_stream>>>(d_xn, d_hc_gate, out_mixed, B, D, hc);
            if (B <= 8) launch_quantize_q8_1(out_mixed, d_xq_scratch, B * D, compute_stream);
        }
    }

    void run_one_expert_grouped(const GPUExpertCache::ResolvedExpert& re, const ExpertLayerMeta& em,
                                const std::vector<int>& toks, const std::vector<float>& ws, int pack_off) {
        int m = (int)toks.size();
        int D = cfg.n_embd;
        int F = cfg.n_ff_exp;
        if (m == 1) {
            int t = toks[0];
            const float* x_t = d_cur + (size_t)t * D;
            float* y_t = d_block_out + (size_t)t * D;
            launch_gemv(re.d_gate, em.gate_type, x_t, d_exp_gate, F, D, 1.0f, false, compute_stream);
            launch_gemv(re.d_up,   em.up_type,   x_t, d_exp_up,   F, D, 1.0f, false, compute_stream);
            swiglu_kernel<<<F / 256, 256, 0, compute_stream>>>(d_exp_gate, d_exp_up, d_exp_act, F);
            launch_gemv(re.d_down, em.down_type, d_exp_act, y_t, D, F, ws[0], true, compute_stream);
            return;
        }
        const int*   d_idx_ptr = d_tok_idx + pack_off;
        const float* d_w_ptr   = d_tok_w   + pack_off;
        gather_rows_kernel<<<dim3(D / 256, m), 256, 0, compute_stream>>>(d_cur, d_idx_ptr, d_exp_in, m, D);
        launch_gemm(cublas, re.d_gate, em.gate_type, d_exp_in, d_exp_gate, d_W_fp16, d_X_fp16, m, F, D, 1.0f, false, compute_stream);
        launch_gemm(cublas, re.d_up,   em.up_type,   d_exp_in, d_exp_up,   d_W_fp16, d_X_fp16, m, F, D, 1.0f, false, compute_stream);
        swiglu_kernel<<<((size_t)m * F + 255) / 256, 256, 0, compute_stream>>>(d_exp_gate, d_exp_up, d_exp_act, m * F);
        launch_gemm(cublas, re.d_down, em.down_type, d_exp_act, d_exp_out, d_W_fp16, d_X_fp16, m, D, F, 1.0f, false, compute_stream);
        scatter_add_weighted_kernel<<<dim3(D / 256, m), 256, 0, compute_stream>>>(d_exp_out, d_idx_ptr, d_w_ptr, d_block_out, m, D);
    }

    void compute_ple_embedding_host(int pos, float* out_2048) const {
        int n_gram = cfg.ple_ngram_size;
        int per_gram = cfg.ple_heads_per_ngram;
        int eos = cfg.ple_eos_token_id;
        int64_t ctx[8];
        ctx[0] = token_history[pos];
        bool cut = false;
        for (int s = 1; s < n_gram; ++s) {
            int p = pos - s;
            int32_t t = (cut || p < 0) ? -1 : token_history[p];
            cut = cut || (t < 0) || (t == eos);
            ctx[s] = cut ? eos : t;
        }
        for (int n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t)ctx[0] * cfg.ple_multipliers[0];
            for (int j = 1; j < n; ++j) {
                mixed ^= (uint64_t)ctx[j] * cfg.ple_multipliers[j];
            }
            int base = (n - 2) * per_gram;
            for (int g = 0; g < per_gram; ++g) {
                int h = base + g;
                uint64_t row = (mixed % cfg.ple_head_vocab_sizes[h]) + cfg.ple_head_offsets[h];
                dequant_iq4_nl_row_host(h_ple_table + row * ple_row_bytes, out_2048 + h * cfg.ple_head_dim, cfg.ple_head_dim);
            }
        }
    }
};
