#pragma once

#include "gguf.hpp"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

// Zero-dependency GPT-2 byte-level BPE tokenizer loaded directly from GGUF metadata.
class BPETokenizer {
public:
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int32_t> token_to_id;
    std::unordered_map<std::string, int32_t> special_to_id;
    std::vector<std::string> special_tokens_sorted; // longest-first for greedy match
    std::unordered_map<std::string, int32_t> merge_ranks;

    // GPT-2 byte <-> unicode UTF-8 string tables
    std::string byte_to_utf8[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte;

    int32_t eos_id = 248046;
    int32_t im_start_id = -1;
    int32_t im_end_id = -1;

    void init(const GGUFFile& gguf) {
        build_byte_tables();
        id_to_token = gguf.vocab_tokens;
        eos_id = gguf.cfg.eos_token_id;

        token_to_id.reserve(id_to_token.size() * 2);
        for (int32_t i = 0; i < (int32_t)id_to_token.size(); ++i) {
            const auto& tok = id_to_token[i];
            token_to_id[tok] = i;
            bool is_special = (i < (int32_t)gguf.vocab_types.size() && gguf.vocab_types[i] == 3);
            if (is_special || (tok.size() >= 4 && tok.rfind("<|", 0) == 0 && tok.substr(tok.size()-2) == "|>")) {
                special_to_id[tok] = i;
                special_tokens_sorted.push_back(tok);
            }
        }
        std::sort(special_tokens_sorted.begin(), special_tokens_sorted.end(),
                  [](const std::string& a, const std::string& b) { return a.size() > b.size(); });

        if (auto it = token_to_id.find("<|im_start|>"); it != token_to_id.end()) im_start_id = it->second;
        if (auto it = token_to_id.find("<|im_end|>"); it != token_to_id.end()) im_end_id = it->second;

        merge_ranks.reserve(gguf.bpe_merges.size() * 2);
        for (int32_t i = 0; i < (int32_t)gguf.bpe_merges.size(); ++i) {
            merge_ranks[gguf.bpe_merges[i]] = i;
        }
    }

    std::vector<int32_t> encode(const std::string& text) const {
        std::vector<int32_t> out;
        out.reserve(text.size() / 3 + 16);
        std::unordered_map<std::string, std::vector<int32_t>> word_cache;
        word_cache.reserve(4096);
        size_t pos = 0;
        while (pos < text.size()) {
            // 1. Check special tokens
            bool matched_special = false;
            if (text[pos] == '<') {
                for (const auto& sp : special_tokens_sorted) {
                    if (pos + sp.size() <= text.size() && text.compare(pos, sp.size(), sp) == 0) {
                        out.push_back(special_to_id.at(sp));
                        pos += sp.size();
                        matched_special = true;
                        break;
                    }
                }
            }
            if (matched_special) continue;

            // 2. Find next special token boundary
            size_t next_sp = text.size();
            size_t search = pos;
            while (search < text.size()) {
                size_t lt = text.find('<', search);
                if (lt == std::string::npos) break;
                bool is_sp = false;
                for (const auto& sp : special_tokens_sorted) {
                    if (lt + sp.size() <= text.size() && text.compare(lt, sp.size(), sp) == 0) {
                        next_sp = lt;
                        is_sp = true;
                        break;
                    }
                }
                if (is_sp) break;
                search = lt + 1;
            }

            // 3. Qwen4 pre-tokenizer + cached BPE
            encode_plain_chunk(text.substr(pos, next_sp - pos), out, word_cache);
            pos = next_sp;
        }
        return out;
    }

    std::string decode_token(int32_t id) const {
        if (id < 0 || id >= (int32_t)id_to_token.size()) return "";
        const auto& tok = id_to_token[id];
        if (special_to_id.count(tok)) return tok;

        std::string bytes;
        bytes.reserve(tok.size());
        size_t i = 0;
        while (i < tok.size()) {
            unsigned char c = (unsigned char)tok[i];
            size_t clen = 1;
            if ((c & 0xE0) == 0xC0) clen = 2;
            else if ((c & 0xF0) == 0xE0) clen = 3;
            else if ((c & 0xF8) == 0xF0) clen = 4;
            if (i + clen > tok.size()) clen = 1;
            std::string ch = tok.substr(i, clen);
            auto it = utf8_to_byte.find(ch);
            if (it != utf8_to_byte.end()) bytes.push_back((char)it->second);
            else bytes.append(ch);
            i += clen;
        }
        return bytes;
    }

    std::string decode(const std::vector<int32_t>& ids) const {
        std::string res;
        for (int32_t id : ids) res += decode_token(id);
        return res;
    }

    std::string format_chat(const std::string& system_prompt, const std::string& user_prompt, bool enable_thinking = false) const {
        std::string s;
        if (!system_prompt.empty()) {
            s += "<|im_start|>system\n" + system_prompt + "<|im_end|>\n";
        }
        s += "<|im_start|>user\n" + user_prompt + "<|im_end|>\n<|im_start|>assistant\n";
        if (!enable_thinking) {
            s += "<think>\n\n</think>\n\n";
        }
        return s;
    }

private:
    static std::string cp_to_utf8(uint32_t cp) {
        std::string s;
        if (cp < 0x80) {
            s.push_back((char)cp);
        } else if (cp < 0x800) {
            s.push_back((char)(0xC0 | (cp >> 6)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            s.push_back((char)(0xE0 | (cp >> 12)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        }
        return s;
    }

    void build_byte_tables() {
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;

        int n = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? (uint32_t)b : (uint32_t)(256 + n++);
            std::string u = cp_to_utf8(cp);
            byte_to_utf8[b] = u;
            utf8_to_byte[u] = (uint8_t)b;
        }
    }

    static bool is_ascii_alpha(unsigned char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
    }
    static bool is_ascii_digit(unsigned char c) {
        return (c >= '0' && c <= '9');
    }
    static bool is_newline(unsigned char c) {
        return c == '\n' || c == '\r';
    }
    static bool is_ascii_space(unsigned char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
    }
    static bool is_letter_byte(unsigned char c) {
        return is_ascii_alpha(c) || c >= 0x80;
    }
    static bool is_punct_byte(unsigned char c) {
        return !is_ascii_space(c) && !is_letter_byte(c) && !is_ascii_digit(c);
    }
    static size_t utf8_char_len(unsigned char c) {
        if (c < 0x80) return 1;
        if ((c & 0xE0) == 0xC0) return 2;
        if ((c & 0xF0) == 0xE0) return 3;
        if ((c & 0xF8) == 0xF0) return 4;
        return 1;
    }
    static unsigned char to_low(unsigned char c) {
        return (c >= 'A' && c <= 'Z') ? (unsigned char)(c - 'A' + 'a') : c;
    }

    // Faithful Qwen3/Qwen4 cl100k-style pre-tokenizer:
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    void encode_plain_chunk(const std::string& chunk, std::vector<int32_t>& out,
                            std::unordered_map<std::string, std::vector<int32_t>>& cache) const {
        const size_t n = chunk.size();
        size_t i = 0;
        while (i < n) {
            size_t start = i;
            unsigned char c = (unsigned char)chunk[i];

            // 1. English contractions (?i:'s|'t|'re|'ve|'m|'ll|'d)
            bool matched_contr = false;
            if (c == '\'' && i + 1 < n) {
                unsigned char c1 = to_low((unsigned char)chunk[i + 1]);
                unsigned char c2 = (i + 2 < n) ? to_low((unsigned char)chunk[i + 2]) : 0;
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    i += 3; matched_contr = true;
                } else if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    i += 2; matched_contr = true;
                }
            }

            if (!matched_contr) {
                if (is_letter_byte(c)) {
                    // 2a. \p{L}+ (cap UTF-8 run at 24 codepoints so BPE stays fast)
                    int cnt = 0;
                    while (i < n && is_letter_byte((unsigned char)chunk[i]) && cnt < 24) {
                        i = std::min(n, i + utf8_char_len((unsigned char)chunk[i]));
                        ++cnt;
                    }
                } else if (!is_newline(c) && !is_ascii_digit(c) && i + 1 < n && is_letter_byte((unsigned char)chunk[i + 1])) {
                    // 2b. [^\r\n\p{L}\p{N}]\p{L}+ (e.g. " hello", "_var", ".size", "\"name", "/usr")
                    ++i;
                    int cnt = 0;
                    while (i < n && is_letter_byte((unsigned char)chunk[i]) && cnt < 24) {
                        i = std::min(n, i + utf8_char_len((unsigned char)chunk[i]));
                        ++cnt;
                    }
                } else if (is_ascii_digit(c)) {
                    // 3. Single digit \p{N}
                    ++i;
                } else if (is_punct_byte(c) || (c == ' ' && i + 1 < n && is_punct_byte((unsigned char)chunk[i + 1]))) {
                    // 4.  ?[^\s\p{L}\p{N}]+[\r\n]* (merges ":\n", "\",\n", " == ", "->", "},\n" into 1 token!)
                    if (c == ' ') ++i;
                    int pcnt = 0;
                    while (i < n && is_punct_byte((unsigned char)chunk[i]) && pcnt < 32) { ++i; ++pcnt; }
                    while (i < n && is_newline((unsigned char)chunk[i])) ++i;
                } else if (is_ascii_space(c)) {
                    // 5/6. \s*[\r\n]+ | \s+(?!\S) | \s+
                    size_t j = i;
                    while (j < n && is_ascii_space((unsigned char)chunk[j]) && !is_newline((unsigned char)chunk[j])) ++j;
                    if (j < n && is_newline((unsigned char)chunk[j])) {
                        while (j < n && is_newline((unsigned char)chunk[j])) ++j;
                        i = j;
                    } else {
                        // Horizontal spaces only: if followed by non-space and length > 1, leave last space for next token!
                        if (j - i > 1 && j < n) i = j - 1;
                        else i = j;
                    }
                } else {
                    ++i;
                }
            }

            std::string piece = chunk.substr(start, i - start);
            auto it = cache.find(piece);
            if (it != cache.end()) {
                out.insert(out.end(), it->second.begin(), it->second.end());
            } else {
                std::vector<int32_t> tmp;
                bpe_word(piece, tmp);
                out.insert(out.end(), tmp.begin(), tmp.end());
                if (cache.size() < 65536) cache.emplace(std::move(piece), std::move(tmp));
            }
        }
    }

    void bpe_word(const std::string& raw, std::vector<int32_t>& out) const {
        if (raw.empty()) return;
        std::vector<std::string> syms;
        syms.reserve(raw.size());
        for (unsigned char b : raw) syms.push_back(byte_to_utf8[b]);

        while (syms.size() > 1) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            size_t best_idx = (size_t)-1;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                std::string pair = syms[i] + " " + syms[i + 1];
                auto it = merge_ranks.find(pair);
                if (it != merge_ranks.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_idx == (size_t)-1) break;
            syms[best_idx] += syms[best_idx + 1];
            syms.erase(syms.begin() + best_idx + 1);
        }

        for (const auto& s : syms) {
            auto it = token_to_id.find(s);
            if (it != token_to_id.end()) {
                out.push_back(it->second);
            }
        }
    }
};
