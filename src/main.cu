#include "gguf.hpp"
#include "qwen4.cuh"
#include "server.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::string model_dir = "/home/kuchris/models/unsloth/Qwen4-35B-A3B-GGUF";
    std::string prompt = "Explain in 3 concise sentences why Mixture-of-Experts models run fast on 12GB VRAM + 64GB RAM.";
    std::string system_prompt = "You are a helpful AI assistant.";
    int max_tokens = 128;
    int max_ctx = 16384;
    size_t cache_mb = 6200;
    float temp = 0.6f;
    int top_k = 20;
    float top_p = 0.95f;
    int mtp_k = 2;
    std::string dflash2_dir = "";
    int dflash2_block = 8;
    int dflash2_offset = 1;
    std::string kv_mode = "k8v4";
    std::string lora_path = "";
    float lora_scale = 1.0f;
    bool use_gpu_lru = false;
    bool use_sparse_qsa = false;
    bool thinking = false;
    bool interactive = false;
    bool serve = false;
    bool do_profile = false;
    std::string host = "0.0.0.0";
    int port = 8080;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-m" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "-p" && i + 1 < argc) prompt = argv[++i];
        else if (a == "-s" && i + 1 < argc) system_prompt = argv[++i];
        else if (a == "-n" && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
        else if (a == "--cache-mb" && i + 1 < argc) cache_mb = (size_t)std::atoll(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = std::atof(argv[++i]);
        else if (a == "--mtp" && i + 1 < argc) mtp_k = std::atoi(argv[++i]);
        else if (a == "--dflash2" && i + 1 < argc) dflash2_dir = argv[++i];
        else if (a == "--dflash2-block" && i + 1 < argc) dflash2_block = std::atoi(argv[++i]);
        else if (a == "--dflash2-offset" && i + 1 < argc) dflash2_offset = std::atoi(argv[++i]);
        else if (a == "--kv" && i + 1 < argc) kv_mode = argv[++i];
        else if (a == "--lora" && i + 1 < argc) lora_path = argv[++i];
        else if (a == "--lora-scale" && i + 1 < argc) lora_scale = std::atof(argv[++i]);
        else if (a == "--gpu-lru") use_gpu_lru = true;
        else if (a == "--sparse-qsa") use_sparse_qsa = true;
        else if (a == "--think") thinking = true;
        else if (a == "-i" || a == "--interactive") interactive = true;
        else if (a == "--serve") serve = true;
        else if (a == "--profile") do_profile = true;
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
    }

    auto t0 = std::chrono::steady_clock::now();
    GGUFFile gguf;
    gguf.load({
        model_dir + "/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf",
        model_dir + "/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf"
    });

    BPETokenizer tok;
    tok.init(gguf);

    Qwen4Engine engine;
    engine.init(gguf, max_ctx, cache_mb, 24, dflash2_dir, dflash2_block, dflash2_offset, kv_mode, use_gpu_lru, use_sparse_qsa);
    if (!lora_path.empty()) engine.load_lm_head_lora(lora_path, lora_scale);
    engine.profile_steps = do_profile;
    auto t_load = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (engine.dflash.loaded) {
        fprintf(stderr, "[Init] Ready in %.2f s (DFlash2 block=%d, offset=%d)\n\n", t_load, engine.dflash.block_size, engine.dflash.layer_offset);
    } else {
        fprintf(stderr, "[Init] Ready in %.2f s (MTP draft K=%d)\n\n", t_load, mtp_k);
    }

    if (serve) {
        http_srv::run_server(engine, tok, host, port, thinking, mtp_k);
        return 0;
    }

    std::mt19937 rng(42);

    auto run_prompt = [&](const std::string& user_text) {
        engine.reset_state();
        std::string full = tok.format_chat(system_prompt, user_text, thinking);
        auto ids = tok.encode(full);
        fprintf(stderr, "[Prefill] %zu tokens...\n", ids.size());

        auto tp0 = std::chrono::steady_clock::now();
        const float* logits = engine.forward_prefill(ids);
        auto tp1 = std::chrono::steady_clock::now();
        double prefill_s = std::chrono::duration<double>(tp1 - tp0).count();

        auto td0 = std::chrono::steady_clock::now();
        int gen_count = 0;
        auto emit_tok = [&](int32_t tid) -> bool {
            if (tid == tok.eos_id || tid == tok.im_end_id) return false;
            std::string piece = tok.decode_token(tid);
            fwrite(piece.data(), 1, piece.size(), stdout);
            fflush(stdout);
            gen_count++;
            return gen_count < max_tokens;
        };

        int32_t cur_tok = sample_logits_vec(logits, engine.cfg.n_vocab, temp, top_k, top_p, rng);
        bool keep_going = emit_tok(cur_tok);
        std::vector<int32_t> batch_out;
        while (keep_going) {
            engine.decode_step_mtp(cur_tok, mtp_k, temp, top_k, top_p, rng, batch_out);
            for (int32_t tid : batch_out) {
                keep_going = emit_tok(tid);
                cur_tok = tid;
                if (!keep_going) break;
            }
        }
        printf("\n");
        auto td1 = std::chrono::steady_clock::now();
        double decode_s = std::chrono::duration<double>(td1 - td0).count();

        if (engine.dflash.loaded && engine.dflash_steps > 0) {
            double al = (double)engine.dflash_emitted / (double)engine.dflash_steps;
            fprintf(stderr, "\n[Stats] Prefill: %zu tok in %.2fs (%.1f tok/s) | Decode: %d tok in %.2fs (%.1f tok/s) | Cache: %.1f%% | DFlash2 AL: %.2f tok/step (accept %.1f%%)\n",
                    ids.size(), prefill_s, ids.size() / std::max(prefill_s, 1e-6),
                    gen_count, decode_s, gen_count / std::max(decode_s, 1e-6),
                    engine.expert_cache.hit_rate(), al, engine.mtp_accept_rate());
            if (engine.profile_steps) {
                double n = (double)engine.dflash_steps;
                fprintf(stderr, "[Profile] avg B=%.2f | draft=%.2f | hc=%.2f | gdn=%.2f | qsa=%.2f | moe_tot=%.2f (cpu=%.2f, %.0f miss) | lm=%.2f | ing=%.2f | total=%.2f ms/step\n",
                        engine.prof_sum_B / n, engine.prof_draft_ms / n,
                        engine.prof_hc_ms / n, engine.prof_gdn_ms / n, engine.prof_qsa_ms / n,
                        engine.prof_gpu_moe_ms / n, engine.prof_cpu_moe_ms / n, engine.prof_cpu_miss_exps / n,
                        engine.prof_lm_head_ms / n, engine.prof_ingest_ms / n,
                        (engine.prof_draft_ms + engine.prof_verify_ms + engine.prof_rollback_ms + engine.prof_ingest_ms) / n);
            }
        } else {
            fprintf(stderr, "\n[Stats] Prefill: %zu tok in %.2fs (%.1f tok/s) | Decode: %d tok in %.2fs (%.1f tok/s) | Cache: %.1f%% | MTP Accept: %.1f%%\n",
                    ids.size(), prefill_s, ids.size() / std::max(prefill_s, 1e-6),
                    gen_count, decode_s, gen_count / std::max(decode_s, 1e-6),
                    engine.expert_cache.hit_rate(), engine.mtp_accept_rate());
        }
    };

    if (!interactive) {
        run_prompt(prompt);
    } else {
        std::string line;
        while (true) {
            fprintf(stderr, "\n> ");
            if (!std::getline(std::cin, line)) break;
            if (line == "/quit" || line == "/exit") break;
            if (line.empty()) continue;
            run_prompt(line);
        }
    }
    return 0;
}
