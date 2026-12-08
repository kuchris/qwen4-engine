#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

enum class GGMLType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    I8      = 24,
    I16     = 25,
    I32     = 26,
    I64     = 27,
    F64     = 28,
    IQ1_M   = 29,
    BF16    = 30,
};

inline const char* ggml_type_name(GGMLType t) {
    switch (t) {
        case GGMLType::F32:    return "F32";
        case GGMLType::F16:    return "F16";
        case GGMLType::Q8_0:   return "Q8_0";
        case GGMLType::Q4_K:   return "Q4_K";
        case GGMLType::Q5_K:   return "Q5_K";
        case GGMLType::Q6_K:   return "Q6_K";
        case GGMLType::IQ4_NL: return "IQ4_NL";
        case GGMLType::IQ4_XS: return "IQ4_XS";
        case GGMLType::BF16:   return "BF16";
        default:               return "OTHER";
    }
}

inline size_t ggml_block_size(GGMLType t) {
    switch (t) {
        case GGMLType::F32:    return 1;
        case GGMLType::F16:    return 1;
        case GGMLType::BF16:   return 1;
        case GGMLType::Q8_0:   return 32;
        case GGMLType::IQ4_NL: return 32;
        case GGMLType::Q4_K:   return 256;
        case GGMLType::Q5_K:   return 256;
        case GGMLType::Q6_K:   return 256;
        case GGMLType::IQ4_XS: return 256;
        default: throw std::runtime_error("Unsupported GGMLType in block_size: " + std::to_string((uint32_t)t));
    }
}

inline size_t ggml_type_size(GGMLType t) {
    switch (t) {
        case GGMLType::F32:    return 4;
        case GGMLType::F16:    return 2;
        case GGMLType::BF16:   return 2;
        case GGMLType::Q8_0:   return 34;
        case GGMLType::IQ4_NL: return 18;
        case GGMLType::Q4_K:   return 144;
        case GGMLType::Q5_K:   return 176;
        case GGMLType::Q6_K:   return 210;
        case GGMLType::IQ4_XS: return 136;
        default: throw std::runtime_error("Unsupported GGMLType in type_size: " + std::to_string((uint32_t)t));
    }
}

inline size_t ggml_row_bytes(GGMLType t, int64_t ne0) {
    return (size_t(ne0) / ggml_block_size(t)) * ggml_type_size(t);
}

struct TensorInfo {
    std::string name;
    int32_t n_dims = 0;
    int64_t dims[4] = {1, 1, 1, 1}; // GGML order: ne[0] is contiguous inner dim
    GGMLType type = GGMLType::F32;
    size_t n_bytes = 0;
    const uint8_t* data = nullptr;  // points into mmap'd file
    int shard_idx = 0;
};

struct Qwen4Config {
    int n_layers = 40;              // main layers (block_count - nextn_predict_layers)
    int n_layers_all = 41;
    int n_nextn = 1;
    int n_vocab = 248320;
    int n_embd = 2048;
    int n_head = 16;
    int n_head_kv = 2;
    int head_dim = 256;
    int rope_dim = 64;
    float rope_freq_base = 10000000.0f;
    float rms_eps = 1e-6f;

    // Hyper-Connections
    int hc_mult = 4;
    int hc_low_rank = 256;

    // MoE
    int n_expert = 256;
    int n_expert_used = 8;
    int n_ff_exp = 512;
    int n_ff_shexp = 512;

    // Gated DeltaNet (SSM)
    int ssm_conv_kernel = 4;
    int ssm_state_size = 128;       // head_k_dim = head_v_dim = 128
    int ssm_group_count = 16;       // num_k_heads = 16
    int ssm_dt_rank = 32;           // num_v_heads = 32
    int ssm_inner_size = 4096;      // 32 * 128

    // QSA Indexer
    int indexer_n_head = 4;
    int indexer_head_dim = 128;
    int indexer_top_k = 2048;
    int indexer_kpool = 4;

    // Per-layer flags
    std::vector<bool> is_recurrent;
    std::vector<int> compress_ratios;

    // PLE (Per-Layer N-gram Embedding)
    std::vector<int> ple_layers;
    int ple_ngram_size = 3;
    int ple_heads_per_ngram = 8;
    int ple_n_heads = 16;
    int ple_head_dim = 128;
    int ple_conv_kernel = 4;
    int ple_eos_token_id = 248044;
    int ple_image_token_id = 248056;
    std::vector<uint64_t> ple_multipliers;
    std::vector<uint64_t> ple_head_offsets;
    std::vector<uint64_t> ple_head_vocab_sizes;

    // Tokenizer IDs
    float lora_alpha = 0.0f;
    int eos_token_id = 248046;
    int pad_token_id = 248044;

    bool is_ple_layer(int il) const {
        for (int l : ple_layers) if (l == il) return true;
        return false;
    }
};

struct MappedFile {
    int fd = -1;
    uint8_t* ptr = nullptr;
    size_t size = 0;

    void open_ro(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Failed to open GGUF: " + path);
        struct stat st{};
        if (fstat(fd, &st) != 0) throw std::runtime_error("fstat failed: " + path);
        size = (size_t)st.st_size;
        void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
        ptr = (uint8_t*)p;
    }

    ~MappedFile() {
        if (ptr && ptr != MAP_FAILED) munmap(ptr, size);
        if (fd >= 0) ::close(fd);
    }
};

struct GGUFFile {
    std::vector<MappedFile*> shards;
    std::unordered_map<std::string, TensorInfo> tensors;
    Qwen4Config cfg;

    // Tokenizer raw metadata
    std::vector<std::string> vocab_tokens;
    std::vector<int32_t> vocab_types;
    std::vector<std::string> bpe_merges;

    ~GGUFFile() {
        for (auto* s : shards) delete s;
    }

    const TensorInfo& get(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing tensor: " + name);
        return it->second;
    }

    const TensorInfo* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    void load(const std::vector<std::string>& paths) {
        for (size_t si = 0; si < paths.size(); ++si) {
            auto* mf = new MappedFile();
            mf->open_ro(paths[si]);
            shards.push_back(mf);
            parse_shard(mf, (int)si);
        }
        cfg.n_layers = cfg.n_layers_all - cfg.n_nextn;
        cfg.ple_n_heads = (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram;
        if (!vocab_tokens.empty()) cfg.n_vocab = (int)vocab_tokens.size();
    }

private:
    struct Reader {
        const uint8_t* p;
        size_t pos = 0;
        size_t len;

        template<typename T> T read() {
            if (pos + sizeof(T) > len) throw std::runtime_error("GGUF EOF");
            T v;
            std::memcpy(&v, p + pos, sizeof(T));
            pos += sizeof(T);
            return v;
        }
        std::string read_str() {
            uint64_t n = read<uint64_t>();
            if (pos + n > len) throw std::runtime_error("GGUF string EOF");
            std::string s((const char*)(p + pos), n);
            pos += n;
            return s;
        }
        void skip_val(uint32_t t) {
            switch (t) {
                case 0: case 1: case 7: pos += 1; break;
                case 2: case 3: pos += 2; break;
                case 4: case 5: case 6: pos += 4; break;
                case 10: case 11: case 12: pos += 8; break;
                case 8: { uint64_t n = read<uint64_t>(); pos += n; break; }
                case 9: {
                    uint32_t et = read<uint32_t>();
                    uint64_t cnt = read<uint64_t>();
                    for (uint64_t i = 0; i < cnt; ++i) skip_val(et);
                    break;
                }
                default: throw std::runtime_error("Unknown GGUF val type: " + std::to_string(t));
            }
        }
        int64_t read_int(uint32_t t) {
            switch (t) {
                case 0: return read<uint8_t>();
                case 1: return read<int8_t>();
                case 2: return read<uint16_t>();
                case 3: return read<int16_t>();
                case 4: return read<uint32_t>();
                case 5: return read<int32_t>();
                case 7: return read<uint8_t>();
                case 10: return (int64_t)read<uint64_t>();
                case 11: return read<int64_t>();
                default: throw std::runtime_error("Expected int type, got " + std::to_string(t));
            }
        }
        uint64_t read_u64(uint32_t t) {
            switch (t) {
                case 4: return read<uint32_t>();
                case 5: return (uint64_t)read<int32_t>();
                case 10: return read<uint64_t>();
                case 11: return (uint64_t)read<int64_t>();
                default: throw std::runtime_error("Expected u64 type, got " + std::to_string(t));
            }
        }
        float read_f32(uint32_t t) {
            if (t == 6) return read<float>();
            if (t == 12) return (float)read<double>();
            throw std::runtime_error("Expected float type");
        }
    };

    void parse_shard(MappedFile* mf, int si) {
        Reader r{mf->ptr, 0, mf->size};
        if (std::memcmp(mf->ptr, "GGUF", 4) != 0) throw std::runtime_error("Not a GGUF file");
        r.pos = 4;
        uint32_t ver = r.read<uint32_t>();
        uint64_t n_tensors = r.read<uint64_t>();
        uint64_t n_kv = r.read<uint64_t>();
        (void)ver;

        uint64_t alignment = 32;

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k = r.read_str();
            uint32_t vt = r.read<uint32_t>();

            if (k == "general.alignment") alignment = r.read_u64(vt);
            else if (k == "qwen4exp.block_count") cfg.n_layers_all = (int)r.read_int(vt);
            else if (k == "qwen4exp.nextn_predict_layers") cfg.n_nextn = (int)r.read_int(vt);
            else if (k == "qwen4exp.embedding_length") cfg.n_embd = (int)r.read_int(vt);
            else if (k == "qwen4exp.attention.head_count") cfg.n_head = (int)r.read_int(vt);
            else if (k == "qwen4exp.attention.head_count_kv") cfg.n_head_kv = (int)r.read_int(vt);
            else if (k == "qwen4exp.attention.key_length") cfg.head_dim = (int)r.read_int(vt);
            else if (k == "qwen4exp.rope.dimension_count") cfg.rope_dim = (int)r.read_int(vt);
            else if (k == "qwen4exp.rope.freq_base") cfg.rope_freq_base = r.read_f32(vt);
            else if (k == "qwen4exp.attention.layer_norm_rms_epsilon") cfg.rms_eps = r.read_f32(vt);
            else if (k == "qwen4exp.hyper_connection.count") cfg.hc_mult = (int)r.read_int(vt);
            else if (k == "qwen4exp.hyper_connection.low_rank") cfg.hc_low_rank = (int)r.read_int(vt);
            else if (k == "qwen4exp.expert_count") cfg.n_expert = (int)r.read_int(vt);
            else if (k == "qwen4exp.expert_used_count") cfg.n_expert_used = (int)r.read_int(vt);
            else if (k == "qwen4exp.expert_feed_forward_length") cfg.n_ff_exp = (int)r.read_int(vt);
            else if (k == "qwen4exp.expert_shared_feed_forward_length") cfg.n_ff_shexp = (int)r.read_int(vt);
            else if (k == "qwen4exp.ssm.conv_kernel") cfg.ssm_conv_kernel = (int)r.read_int(vt);
            else if (k == "qwen4exp.ssm.state_size") cfg.ssm_state_size = (int)r.read_int(vt);
            else if (k == "qwen4exp.ssm.group_count") cfg.ssm_group_count = (int)r.read_int(vt);
            else if (k == "qwen4exp.ssm.time_step_rank") cfg.ssm_dt_rank = (int)r.read_int(vt);
            else if (k == "qwen4exp.ssm.inner_size") cfg.ssm_inner_size = (int)r.read_int(vt);
            else if (k == "qwen4exp.attention.indexer.head_count") cfg.indexer_n_head = (int)r.read_int(vt);
            else if (k == "qwen4exp.attention.indexer.key_length") cfg.indexer_head_dim = (int)r.read_int(vt);
            else if (k == "qwen4exp.attention.indexer.top_k") cfg.indexer_top_k = (int)r.read_int(vt);
            else if (k == "qwen4exp.ple.ngram_size") cfg.ple_ngram_size = (int)r.read_int(vt);
            else if (k == "qwen4exp.ple.heads_per_ngram") cfg.ple_heads_per_ngram = (int)r.read_int(vt);
            else if (k == "qwen4exp.ple.conv_kernel") cfg.ple_conv_kernel = (int)r.read_int(vt);
            else if (k == "qwen4exp.ple.eos_token_id") cfg.ple_eos_token_id = (int)r.read_int(vt);
            else if (k == "qwen4exp.ple.image_token_id") cfg.ple_image_token_id = (int)r.read_int(vt);
            else if (k == "qwen4exp.embedding_length_per_layer_input") cfg.ple_head_dim = (int)r.read_int(vt);
            else if (k == "tokenizer.ggml.eos_token_id") cfg.eos_token_id = (int)r.read_int(vt);
            else if (k == "tokenizer.ggml.padding_token_id") cfg.pad_token_id = (int)r.read_int(vt);
            else if (k == "adapter.lora.alpha") cfg.lora_alpha = r.read_f32(vt);
            else if (k == "qwen4exp.attention.recurrent_layers" && vt == 9) {
                uint32_t et = r.read<uint32_t>();
                uint64_t cnt = r.read<uint64_t>();
                cfg.is_recurrent.resize(cnt);
                for (uint64_t j = 0; j < cnt; ++j) cfg.is_recurrent[j] = (r.read_int(et) != 0);
            }
            else if (k == "qwen4exp.attention.compress_ratios" && vt == 9) {
                uint32_t et = r.read<uint32_t>();
                uint64_t cnt = r.read<uint64_t>();
                cfg.compress_ratios.resize(cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    cfg.compress_ratios[j] = (int)r.read_int(et);
                    if (cfg.compress_ratios[j] > 0) cfg.indexer_kpool = cfg.compress_ratios[j];
                }
            }
            else if (k == "qwen4exp.ple.layers" && vt == 9) {
                uint32_t et = r.read<uint32_t>();
                uint64_t cnt = r.read<uint64_t>();
                cfg.ple_layers.resize(cnt);
                for (uint64_t j = 0; j < cnt; ++j) cfg.ple_layers[j] = (int)r.read_int(et);
            }
            else if (k == "qwen4exp.ple.layer_multipliers" && vt == 9) {
                uint32_t et = r.read<uint32_t>();
                uint64_t cnt = r.read<uint64_t>();
                cfg.ple_multipliers.resize(cnt);
                for (uint64_t j = 0; j < cnt; ++j) cfg.ple_multipliers[j] = r.read_u64(et);
            }
            else if (k == "qwen4exp.ple.head_offsets" && vt == 9) {
                uint32_t et = r.read<uint32_t>();
                uint64_t cnt = r.read<uint64_t>();
                cfg.ple_head_offsets.resize(cnt);
                for (uint64_t j = 0; j < cnt; ++j) cfg.ple_head_offsets[j] = r.read_u64(et);
            }
            else if (k == "qwen4exp.ple.head_vocab_sizes" && vt == 9) {
                uint32_t et = r.read<uint32_t>();
                uint64_t cnt = r.read<uint64_t>();
                cfg.ple_head_vocab_sizes.resize(cnt);
                for (uint64_t j = 0; j < cnt; ++j) cfg.ple_head_vocab_sizes[j] = r.read_u64(et);
            }
            else if (k == "tokenizer.ggml.tokens" && vt == 9) {
                uint32_t et = r.read<uint32_t>(); (void)et;
                uint64_t cnt = r.read<uint64_t>();
                vocab_tokens.reserve(cnt);
                for (uint64_t j = 0; j < cnt; ++j) vocab_tokens.push_back(r.read_str());
            }
            else if (k == "tokenizer.ggml.token_type" && vt == 9) {
                uint32_t et = r.read<uint32_t>();
                uint64_t cnt = r.read<uint64_t>();
                vocab_types.resize(cnt);
                for (uint64_t j = 0; j < cnt; ++j) vocab_types[j] = (int32_t)r.read_int(et);
            }
            else if (k == "tokenizer.ggml.merges" && vt == 9) {
                uint32_t et = r.read<uint32_t>(); (void)et;
                uint64_t cnt = r.read<uint64_t>();
                bpe_merges.reserve(cnt);
                for (uint64_t j = 0; j < cnt; ++j) bpe_merges.push_back(r.read_str());
            }
            else {
                r.skip_val(vt);
            }
        }

        struct Pending { TensorInfo ti; uint64_t offset; };
        std::vector<Pending> pend;
        pend.reserve(n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorInfo ti;
            ti.name = r.read_str();
            ti.n_dims = (int32_t)r.read<uint32_t>();
            int64_t ne_rest = 1;
            for (int d = 0; d < ti.n_dims; ++d) {
                ti.dims[d] = (int64_t)r.read<uint64_t>();
                if (d > 0) ne_rest *= ti.dims[d];
            }
            ti.type = (GGMLType)r.read<uint32_t>();
            uint64_t off = r.read<uint64_t>();
            ti.n_bytes = ggml_row_bytes(ti.type, ti.dims[0]) * (size_t)ne_rest;
            ti.shard_idx = si;
            pend.push_back({std::move(ti), off});
        }

        size_t data_base = (r.pos + alignment - 1) & ~(alignment - 1);
        for (auto& item : pend) {
            item.ti.data = mf->ptr + data_base + item.offset;
            tensors[item.ti.name] = std::move(item.ti);
        }
    }
};
