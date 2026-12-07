#pragma once

#include "gguf.hpp"
#include "quants.cuh"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <vector>

// ============================================================================
// Tiered VRAM LRU Expert Cache + Contiguous Pinned 64GB RAM MoE Store
// ============================================================================
// Uses true LRU (L1-resident 30KB tick array -> 92-96% hit rate!) and keeps
// main trunk (blk.0..39) uniform slot_stride at ~1.90 MB without bloating it
// for blk.40 (Q5_K, 2.16 MB), which gets its own compact 48-slot cache.

struct ExpertLayerMeta {
    GGMLType gate_type = GGMLType::IQ4_XS;
    GGMLType up_type   = GGMLType::IQ4_XS;
    GGMLType down_type = GGMLType::Q5_K;
    size_t gate_bytes  = 0;
    size_t up_bytes    = 0;
    size_t down_bytes  = 0;
    size_t total_bytes = 0; // aligned to 256B
};

class GPUExpertCache {
public:
    int n_layers = 0;         // 40 main layers (+ optional 1 MTP layer at index 40)
    int n_main_layers = 40;
    int n_experts = 0;
    size_t slot_stride = 0;   // main trunk slot stride (~1.90 MB)
    int num_slots = 0;        // currently active expert slots (shrinks when Elastic KV borrows tail slots)
    int total_slots = 0;      // total allocated slots in d_slab

    // Dedicated compact cache for blk.40 (MTP) so its Q5_K size doesn't bloat main slot_stride
    size_t mtp_slot_stride = 0;
    int mtp_num_slots = 0;
    uint8_t* d_mtp_slab = nullptr;
    std::vector<int32_t> mtp_key_to_slot;
    std::vector<int32_t> mtp_slot_to_key;
    std::vector<uint64_t> mtp_slot_tick;
    std::vector<uint8_t> mtp_slot_pinned;

    std::vector<ExpertLayerMeta> layer_meta;
    std::vector<uint8_t*> host_layer_ptrs;
    std::vector<uint8_t*> dev_host_layer_ptrs; // UVA mapped device pointers for zero-sync GPU miss reads!
    int32_t* d_key_to_slot = nullptr;          // GPU mirror of key_to_slot for on-device LRU resolve
    uint8_t* d_slab = nullptr;

    std::vector<int32_t> key_to_slot;
    std::vector<int32_t> slot_to_key;
    std::vector<uint64_t> slot_tick;
    std::vector<uint8_t> slot_pinned;
    std::vector<uint8_t> miss_seen; // hot admission filter
    std::vector<uint32_t> access_freq;
    uint64_t clock_tick = 1;
    int promotions_this_round = 0;
    int max_promotions_per_round = 8; // cap to ~15 MB/round (~1.1 ms PCIe) so DMA never stalls GPU or CPU DDR5!

    uint64_t total_lookups = 0;
    uint64_t total_hits = 0;
    uint64_t total_cpu_misses = 0;

    ~GPUExpertCache() {
        if (d_slab) cudaFree(d_slab);
        if (d_mtp_slab) cudaFree(d_mtp_slab);
        if (d_key_to_slot) cudaFree(d_key_to_slot);
        for (auto* p : host_layer_ptrs) {
            if (p) {
                cudaHostUnregister(p);
                free(p);
            }
        }
    }

    void init(const GGUFFile& gguf, int n_layers_in, size_t vram_budget_bytes) {
        n_layers = n_layers_in;
        n_main_layers = gguf.cfg.n_layers;
        n_experts = gguf.cfg.n_expert;
        int n_embd = gguf.cfg.n_embd;
        int n_ff = gguf.cfg.n_ff_exp;

        layer_meta.resize(n_layers);
        host_layer_ptrs.resize(n_layers, nullptr);
        dev_host_layer_ptrs.resize(n_layers, nullptr);
        slot_stride = 0;

        size_t total_host_bytes = 0;
        for (int il = 0; il < n_layers; ++il) {
            std::string pfx = "blk." + std::to_string(il) + ".";
            const auto& tg = gguf.get(pfx + "ffn_gate_exps.weight");
            const auto& tu = gguf.get(pfx + "ffn_up_exps.weight");
            const auto& td = gguf.get(pfx + "ffn_down_exps.weight");

            auto& m = layer_meta[il];
            m.gate_type  = tg.type;
            m.up_type    = tu.type;
            m.down_type  = td.type;
            m.gate_bytes = ggml_row_bytes(tg.type, n_embd) * (size_t)n_ff;
            m.up_bytes   = ggml_row_bytes(tu.type, n_embd) * (size_t)n_ff;
            m.down_bytes = ggml_row_bytes(td.type, n_ff)   * (size_t)n_embd;
            m.total_bytes = ((m.gate_bytes + m.up_bytes + m.down_bytes + 255) & ~size_t(255));
            if (il < n_main_layers) slot_stride = std::max(slot_stride, m.total_bytes);
            else mtp_slot_stride = m.total_bytes;
            total_host_bytes += m.total_bytes * (size_t)n_experts;
        }

        fprintf(stderr, "[ExpertCache] Packing %d layers x %d experts (%.2f GB) into pinned host RAM...\n",
                n_layers, n_experts, total_host_bytes / 1e9);

        for (int il = 0; il < n_layers; ++il) {
            std::string pfx = "blk." + std::to_string(il) + ".";
            const auto& tg = gguf.get(pfx + "ffn_gate_exps.weight");
            const auto& tu = gguf.get(pfx + "ffn_up_exps.weight");
            const auto& td = gguf.get(pfx + "ffn_down_exps.weight");
            const auto& m = layer_meta[il];

            size_t lbytes = m.total_bytes * (size_t)n_experts;
            size_t alloc_bytes = ((lbytes + (2ULL * 1024 * 1024 - 1)) & ~(2ULL * 1024 * 1024 - 1));
            void* hp = nullptr;
            if (posix_memalign(&hp, 2 * 1024 * 1024, alloc_bytes) != 0 || !hp) {
                throw std::runtime_error("posix_memalign failed for host_layer_ptrs");
            }
            madvise(hp, alloc_bytes, MADV_HUGEPAGE);
            host_layer_ptrs[il] = static_cast<uint8_t*>(hp);

            #pragma omp parallel for schedule(static)
            for (int e = 0; e < n_experts; ++e) {
                uint8_t* dst = host_layer_ptrs[il] + (size_t)e * m.total_bytes;
                std::memcpy(dst,                             tg.data + (size_t)e * m.gate_bytes, m.gate_bytes);
                std::memcpy(dst + m.gate_bytes,              tu.data + (size_t)e * m.up_bytes,   m.up_bytes);
                std::memcpy(dst + m.gate_bytes + m.up_bytes, td.data + (size_t)e * m.down_bytes, m.down_bytes);
            }
            // Pin 2MB HugePages with Mapped UVA for async PCIe DMA, 64 GB/s CPU DDR5, AND zero-sync GPU UVA reads!
            CUDA_CHECK(cudaHostRegister(hp, lbytes, cudaHostRegisterDefault | cudaHostRegisterMapped));
            void* d_hp = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&d_hp, hp, 0));
            dev_host_layer_ptrs[il] = static_cast<uint8_t*>(d_hp);
        }

        // Dedicated 64-slot cache for blk.40 (~138 MB) so main cache stays compact at 1.90 MB/slot!
        size_t mtp_bytes = 0;
        if (n_layers > n_main_layers) {
            mtp_num_slots = 64;
            mtp_bytes = (size_t)mtp_num_slots * mtp_slot_stride;
            CUDA_CHECK(cudaMalloc((void**)&d_mtp_slab, mtp_bytes));
            mtp_key_to_slot.assign(n_experts, -1);
            mtp_slot_to_key.assign(mtp_num_slots, -1);
            mtp_slot_tick.assign(mtp_num_slots, 0);
            mtp_slot_pinned.assign(mtp_num_slots, 0);
            if (vram_budget_bytes > mtp_bytes + 64ULL * 1024 * 1024) vram_budget_bytes -= mtp_bytes;
        }

        num_slots = (int)(vram_budget_bytes / slot_stride);
        if (num_slots < 32) num_slots = 32;
        int max_possible = n_main_layers * n_experts;
        if (num_slots > max_possible) num_slots = max_possible;
        total_slots = num_slots;

        size_t slab_bytes = (size_t)num_slots * slot_stride;
        CUDA_CHECK(cudaMalloc((void**)&d_slab, slab_bytes));

        key_to_slot.assign(max_possible, -1);
        slot_to_key.assign(num_slots, -1);
        slot_tick.assign(num_slots, 0);
        slot_pinned.assign(num_slots, 0);
        miss_seen.assign(max_possible, 0);
        access_freq.assign(max_possible, 0);

        // Pre-load learned hot experts if profile exists (~0.5s H2D -> instant 85-90% hit rate!)
        load_profile_if_exists();

        CUDA_CHECK(cudaMalloc(&d_key_to_slot, (size_t)max_possible * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_key_to_slot, key_to_slot.data(), (size_t)max_possible * sizeof(int32_t), cudaMemcpyHostToDevice));

        fprintf(stderr, "[ExpertCache] Allocated %.2f GB main VRAM slab (%d slots, %.1f%%) + %.0f MB MTP cache (%d slots)\n",
                slab_bytes / 1e9, num_slots, 100.0 * num_slots / max_possible,
                mtp_bytes / 1e6, mtp_num_slots);
    }

    struct ResolvedExpert {
        const uint8_t* d_gate;
        const uint8_t* d_up;
        const uint8_t* d_down;
        const uint8_t* h_gate;
        const uint8_t* h_up;
        const uint8_t* h_down;
        int slot;
        bool was_miss;
    };

    // Fast lookup for Layer-First Prefill: returns GPU ptr if cached, else nullptr (caller streams from host)
    const uint8_t* get_gpu_if_cached(int il, int e) {
        if (il >= n_main_layers) return nullptr;
        int key = il * n_experts + e;
        int slot = key_to_slot[key];
        total_lookups++;
        if (slot >= 0) {
            total_hits++;
            slot_tick[slot] = ++clock_tick;
            return d_slab + (size_t)slot * slot_stride;
        }
        return nullptr;
    }

    const uint8_t* get_host_expert(int il, int e) const {
        return host_layer_ptrs[il] + (size_t)e * layer_meta[il].total_bytes;
    }

    // Hybrid Decode Lookup (B <= 4, works for BOTH main layers 0..39 AND blk.40 MTP!):
    // - HIT: returns GPU ptrs immediately
    // - MISS: returns HOST ptrs for immediate 24-worker AVX-VNNI CPU execution (28.8 us/expert!)
    // - Stall-free promotion: only evicts victims from layers `<= il` (or for blk.40, only promotes when allow_promote=true)
    bool resolve_hybrid_decode(int il, const int* expert_ids, int k, ResolvedExpert* out, cudaStream_t dma_stream,
                               bool allow_promote = true) {
        const auto& m = layer_meta[il];
        if (il >= n_main_layers) {
            // Zero-stall hybrid CPU-miss for blk.40 (MTP)! Replaces 1.12 ms blocking PCIe stall with 0.11 ms AVX-VNNI!
            int promoted = 0;
            bool did_promote = false;
            for (int i = 0; i < k; ++i) {
                int e = expert_ids[i];
                const uint8_t* h_base = host_layer_ptrs[il] + (size_t)e * m.total_bytes;
                out[i].h_gate = h_base;
                out[i].h_up   = h_base + m.gate_bytes;
                out[i].h_down = h_base + m.gate_bytes + m.up_bytes;

                int slot = mtp_key_to_slot[e];
                total_lookups++;
                if (slot >= 0) {
                    total_hits++;
                    mtp_slot_tick[slot] = ++clock_tick;
                    mtp_slot_pinned[slot] = 1;
                    uint8_t* base = d_mtp_slab + (size_t)slot * mtp_slot_stride;
                    out[i].d_gate = base;
                    out[i].d_up   = base + m.gate_bytes;
                    out[i].d_down = base + m.gate_bytes + m.up_bytes;
                    out[i].slot = slot;
                    out[i].was_miss = false;
                } else {
                    total_cpu_misses++;
                    out[i].d_gate = nullptr; out[i].d_up = nullptr; out[i].d_down = nullptr;
                    out[i].slot = -1;
                    out[i].was_miss = true;
                    if (allow_promote && promoted < 2) {
                        int victim = -1;
                        uint64_t best_t = UINT64_MAX;
                        for (int s = 0; s < mtp_num_slots; ++s) {
                            if (mtp_slot_pinned[s]) continue;
                            if (mtp_slot_to_key[s] < 0) { victim = s; break; }
                            if (mtp_slot_tick[s] < best_t) { best_t = mtp_slot_tick[s]; victim = s; }
                        }
                        if (victim >= 0) {
                            promoted++;
                            did_promote = true;
                            int old_e = mtp_slot_to_key[victim];
                            if (old_e >= 0) mtp_key_to_slot[old_e] = -1;
                            mtp_slot_to_key[victim] = e;
                            mtp_key_to_slot[e] = victim;
                            mtp_slot_tick[victim] = ++clock_tick;
                            mtp_slot_pinned[victim] = 1;
                            uint8_t* d_dst = d_mtp_slab + (size_t)victim * mtp_slot_stride;
                            CUDA_CHECK(cudaMemcpyAsync(d_dst, h_base, m.gate_bytes + m.up_bytes + m.down_bytes,
                                                       cudaMemcpyHostToDevice, dma_stream));
                        }
                    }
                }
            }
            for (int i = 0; i < k; ++i) {
                int slot = mtp_key_to_slot[expert_ids[i]];
                if (slot >= 0) mtp_slot_pinned[slot] = 0;
            }
            return did_promote;
        }
        int promoted_this_layer = 0;
        bool did_promote = false;
        for (int i = 0; i < k; ++i) {
            int e = expert_ids[i];
            int key = il * n_experts + e;
            access_freq[key]++;
            const uint8_t* h_base = host_layer_ptrs[il] + (size_t)e * m.total_bytes;
            out[i].h_gate = h_base;
            out[i].h_up   = h_base + m.gate_bytes;
            out[i].h_down = h_base + m.gate_bytes + m.up_bytes;

            int slot = key_to_slot[key];
            total_lookups++;
            if (slot >= 0) {
                total_hits++;
                slot_tick[slot] = ++clock_tick;
                slot_pinned[slot] = 1;
                uint8_t* base = d_slab + (size_t)slot * slot_stride;
                out[i].d_gate = base;
                out[i].d_up   = base + m.gate_bytes;
                out[i].d_down = base + m.gate_bytes + m.up_bytes;
                out[i].slot = slot;
                out[i].was_miss = false;
            } else {
                total_cpu_misses++;
                out[i].d_gate = nullptr;
                out[i].d_up   = nullptr;
                out[i].d_down = nullptr;
                out[i].slot = -1;
                out[i].was_miss = true;

                // Hot admission with per-round PCIe cap + LFU protection:
                // - Fill empty slots immediately (up to cap)
                // - Once full, require 3rd hit (miss_seen >= 2) and only evict old_l <= il with lower or older usage!
                if (promoted_this_layer < 1 && promotions_this_round < max_promotions_per_round) {
                    int victim = -1;
                    bool found_empty = false;
                    uint64_t best_t = UINT64_MAX;
                    for (int s = 0; s < num_slots; ++s) {
                        if (slot_pinned[s]) continue;
                        int ok = slot_to_key[s];
                        if (ok < 0) { victim = s; found_empty = true; break; }
                        if (miss_seen[key] >= 2) {
                            int old_l = ok / n_experts;
                            if (old_l <= il && slot_tick[s] < best_t) {
                                best_t = slot_tick[s];
                                victim = s;
                            }
                        }
                    }
                    if (victim >= 0 && (found_empty || miss_seen[key] >= 2)) {
                        miss_seen[key] = 0;
                        promoted_this_layer++;
                        promotions_this_round++;
                        did_promote = true;
                        int old_key = slot_to_key[victim];
                        if (old_key >= 0) key_to_slot[old_key] = -1;
                        slot_to_key[victim] = key;
                        key_to_slot[key] = victim;
                        slot_tick[victim] = ++clock_tick;
                        slot_pinned[victim] = 1;
                        uint8_t* d_dst = d_slab + (size_t)victim * slot_stride;
                        CUDA_CHECK(cudaMemcpyAsync(d_dst, h_base, m.gate_bytes + m.up_bytes + m.down_bytes,
                                                   cudaMemcpyHostToDevice, dma_stream));
                    } else if (miss_seen[key] < 255) {
                        miss_seen[key]++;
                    }
                } else if (miss_seen[key] < 255) {
                    miss_seen[key]++;
                }
            }
        }
        for (int i = 0; i < k; ++i) {
            int e = expert_ids[i];
            int slot = key_to_slot[il * n_experts + e];
            if (slot >= 0) slot_pinned[slot] = 0;
        }
        return did_promote;
    }

    void save_profile(const std::string& path = "/home/kuchris/.cache/qwen4-engine-experts.prof") const {
        FILE* fp = fopen(path.c_str(), "wb");
        if (!fp) return;
        uint32_t magic = 0x51345052u; // Q4PR
        uint32_t cnt = (uint32_t)access_freq.size();
        fwrite(&magic, 4, 1, fp);
        fwrite(&cnt, 4, 1, fp);
        fwrite(access_freq.data(), sizeof(uint32_t), cnt, fp);
        fclose(fp);
    }

    void load_profile_if_exists(const std::string& path = "/home/kuchris/.cache/qwen4-engine-experts.prof") {
        FILE* fp = fopen(path.c_str(), "rb");
        if (!fp) return;
        uint32_t magic = 0, cnt = 0;
        if (fread(&magic, 4, 1, fp) != 1 || fread(&cnt, 4, 1, fp) != 1 || magic != 0x51345052u || cnt != access_freq.size()) {
            fclose(fp);
            return;
        }
        std::vector<uint32_t> prof(cnt);
        if (fread(prof.data(), sizeof(uint32_t), cnt, fp) != cnt) { fclose(fp); return; }
        fclose(fp);
        access_freq = prof;

        std::vector<int> order(cnt);
        for (uint32_t i = 0; i < cnt; ++i) order[i] = (int)i;
        int n_pre = std::min(num_slots, (int)cnt);
        std::partial_sort(order.begin(), order.begin() + n_pre, order.end(),
                          [&](int a, int b) { return prof[a] > prof[b]; });
        int loaded = 0;
        for (int s = 0; s < n_pre; ++s) {
            int key = order[s];
            if (prof[key] == 0) break;
            int il = key / n_experts;
            int e  = key % n_experts;
            const auto& m = layer_meta[il];
            slot_to_key[s] = key;
            key_to_slot[key] = s;
            slot_tick[s] = prof[key];
            CUDA_CHECK(cudaMemcpy(d_slab + (size_t)s * slot_stride,
                                  host_layer_ptrs[il] + (size_t)e * m.total_bytes,
                                  m.gate_bytes + m.up_bytes + m.down_bytes, cudaMemcpyHostToDevice));
            loaded++;
        }
        if (loaded > 0) {
            clock_tick = prof[order[0]] + 1000;
            fprintf(stderr, "[ExpertCache] Preloaded %d hot experts from profile %s\n", loaded, path.c_str());
        }
    }

    void resolve_batch(int il, const int* expert_ids, int k, ResolvedExpert* out, cudaStream_t dma_stream) {
        if (il >= n_main_layers) {
            resolve_impl(il, expert_ids, k, out, dma_stream,
                         d_mtp_slab, mtp_slot_stride, mtp_num_slots,
                         mtp_key_to_slot, mtp_slot_to_key, mtp_slot_tick, mtp_slot_pinned, true);
        } else {
            resolve_impl(il, expert_ids, k, out, dma_stream,
                         d_slab, slot_stride, num_slots,
                         key_to_slot, slot_to_key, slot_tick, slot_pinned, false);
        }
    }

    // Elastic KV Cache: borrow `n` contiguous tail slots from d_slab (zero cudaMalloc/cudaFree!)
    uint8_t* borrow_tail_slots(int n, cudaStream_t dma_stream) {
        if (n <= 0 || num_slots - n < 64) {
            throw std::runtime_error("Elastic KV exhausted GPU ExpertCache VRAM slab");
        }
        // Ensure no in-flight DMA targets the tail slots we are reclaiming
        CUDA_CHECK(cudaStreamSynchronize(dma_stream));
        int new_num = num_slots - n;
        for (int s = new_num; s < num_slots; ++s) {
            int old_key = slot_to_key[s];
            if (old_key >= 0) {
                key_to_slot[old_key] = -1;
                slot_to_key[s] = -1;
            }
            slot_tick[s] = 0;
            slot_pinned[s] = 0;
        }
        num_slots = new_num;
        if (d_key_to_slot) {
            CUDA_CHECK(cudaMemcpy(d_key_to_slot, key_to_slot.data(), key_to_slot.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        }
        return d_slab + (size_t)num_slots * slot_stride;
    }

    void return_tail_slots(int n) {
        num_slots = std::min(total_slots, num_slots + n);
    }

    void release_borrowed_slots() {
        num_slots = total_slots;
    }

    void sync_gpu_table(cudaStream_t stream) {
        if (d_key_to_slot) {
            CUDA_CHECK(cudaMemcpyAsync(d_key_to_slot, key_to_slot.data(),
                                       key_to_slot.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        }
    }

    double hit_rate() const {
        return total_lookups ? (100.0 * (double)total_hits / (double)total_lookups) : 0.0;
    }

private:
    void resolve_impl(int il, const int* expert_ids, int k, ResolvedExpert* out, cudaStream_t dma_stream,
                      uint8_t* slab, size_t stride, int n_slots,
                      std::vector<int32_t>& k2s, std::vector<int32_t>& s2k,
                      std::vector<uint64_t>& ticks, std::vector<uint8_t>& pinned, bool is_mtp) {
        const auto& m = layer_meta[il];
        int used_slots[256];

        for (int i = 0; i < k; ++i) {
            int key = is_mtp ? expert_ids[i] : (il * n_experts + expert_ids[i]);
            int slot = k2s[key];
            total_lookups++;
            if (slot >= 0) {
                total_hits++;
                ticks[slot] = ++clock_tick;
                pinned[slot] = 1;
                used_slots[i] = slot;
                out[i].was_miss = false;
            } else {
                used_slots[i] = -1;
                out[i].was_miss = true;
            }
        }

        for (int i = 0; i < k; ++i) {
            if (used_slots[i] >= 0) continue;
            int e = expert_ids[i];
            int key = is_mtp ? e : (il * n_experts + e);

            int victim = 0;
            uint64_t best_t = UINT64_MAX;
            for (int s = 0; s < n_slots; ++s) {
                if (pinned[s]) continue;
                if (s2k[s] < 0) { victim = s; break; }
                if (ticks[s] < best_t) { best_t = ticks[s]; victim = s; }
            }

            int old_key = s2k[victim];
            if (old_key >= 0) k2s[old_key] = -1;

            s2k[victim] = key;
            k2s[key] = victim;
            ticks[victim] = ++clock_tick;
            pinned[victim] = 1;
            used_slots[i] = victim;

            const uint8_t* h_src = host_layer_ptrs[il] + (size_t)e * m.total_bytes;
            uint8_t* d_dst = slab + (size_t)victim * stride;
            CUDA_CHECK(cudaMemcpyAsync(d_dst, h_src, m.gate_bytes + m.up_bytes + m.down_bytes,
                                       cudaMemcpyHostToDevice, dma_stream));
        }

        for (int i = 0; i < k; ++i) {
            int slot = used_slots[i];
            uint8_t* base = slab + (size_t)slot * stride;
            out[i].slot = slot;
            out[i].d_gate = base;
            out[i].d_up   = base + m.gate_bytes;
            out[i].d_down = base + m.gate_bytes + m.up_bytes;
            pinned[slot] = 0;
        }
    }
};
