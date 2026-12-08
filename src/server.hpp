#pragma once

#include "qwen4.cuh"
#include "tokenizer.hpp"
#include "webui.hpp"

#include <arpa/inet.h>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <netinet/in.h>
#include <random>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

// Zero-dependency OpenAI-compatible HTTP/SSE Server with:
// - Full JSON parser (nested objects/arrays, UTF-16 \uXXXX escapes, chunked HTTP)
// - Native Qwen4 Chat Template & XML Tool-Calling (<tools>, <tool_call><function=...><parameter=...>)
// - OpenAI SSE delta.tool_calls + delta.reasoning_content + stream_options.include_usage
// - Multi-turn Prefix KV + Recurrent State Reuse (ckpt_last / ckpt_sys) for fast pi coding loops!

namespace http_srv {

// ============================================================================
// Minimal Zero-Dependency JSON DOM + Serializer
// ============================================================================

inline size_t utf8_safe_prefix_len(const std::string& s, size_t max_len) {
    size_t n = std::min(max_len, s.size());
    if (n == 0) return 0;
    size_t i = n;
    while (i > 0 && ((uint8_t)s[i - 1] & 0xC0) == 0x80) --i;
    if (i == 0) return 0;
    uint8_t lead = (uint8_t)s[i - 1];
    size_t expected = 1;
    if ((lead & 0x80) == 0x00)      expected = 1;
    else if ((lead & 0xE0) == 0xC0) expected = 2;
    else if ((lead & 0xF0) == 0xE0) expected = 3;
    else if ((lead & 0xF8) == 0xF0) expected = 4;
    else return i - 1;
    if ((i - 1) + expected > n) return i - 1;
    return n;
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

struct JsonVal {
    enum Type { JNull, JBool, JNum, JStr, JArr, JObj } type = JNull;
    bool bval = false;
    double nval = 0.0;
    std::string nraw;
    std::string sval;
    std::vector<JsonVal> aval;
    std::vector<std::pair<std::string, JsonVal>> oval;

    bool is_null() const { return type == JNull; }
    bool is_bool() const { return type == JBool; }
    bool is_num()  const { return type == JNum; }
    bool is_str()  const { return type == JStr; }
    bool is_arr()  const { return type == JArr; }
    bool is_obj()  const { return type == JObj; }

    const JsonVal* get(const std::string& k) const {
        if (type != JObj) return nullptr;
        for (const auto& kv : oval) if (kv.first == k) return &kv.second;
        return nullptr;
    }
    std::string str(const std::string& k, const std::string& def = "") const {
        const auto* v = get(k);
        return (v && v->is_str()) ? v->sval : def;
    }
    double num(const std::string& k, double def = 0.0) const {
        const auto* v = get(k);
        return (v && v->is_num()) ? v->nval : def;
    }
    bool boolean(const std::string& k, bool def = false) const {
        const auto* v = get(k);
        return (v && v->is_bool()) ? v->bval : def;
    }

    std::string dump() const {
        switch (type) {
            case JNull: return "null";
            case JBool: return bval ? "true" : "false";
            case JNum:  return !nraw.empty() ? nraw : std::to_string(nval);
            case JStr:  return "\"" + json_escape(sval) + "\"";
            case JArr: {
                std::string s = "[";
                for (size_t i = 0; i < aval.size(); ++i) {
                    if (i) s.push_back(',');
                    s += aval[i].dump();
                }
                s.push_back(']');
                return s;
            }
            case JObj: {
                std::string s = "{";
                for (size_t i = 0; i < oval.size(); ++i) {
                    if (i) s.push_back(',');
                    s += "\"" + json_escape(oval[i].first) + "\":" + oval[i].second.dump();
                }
                s.push_back('}');
                return s;
            }
        }
        return "null";
    }
};

class JsonParser {
    const std::string& s;
    size_t p = 0;

    void ws() {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
    }
    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) out.push_back((char)cp);
        else if (cp < 0x800) {
            out.push_back((char)(0xC0 | (cp >> 6)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back((char)(0xE0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char)(0xF0 | (cp >> 18)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }
    uint32_t parse_hex4() {
        uint32_t v = 0;
        for (int i = 0; i < 4 && p < s.size(); ++i, ++p) {
            char c = s[p];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(10 + c - 'A');
        }
        return v;
    }
    std::string parse_string() {
        std::string out;
        if (p >= s.size() || s[p] != '\"') return out;
        ++p;
        while (p < s.size()) {
            char c = s[p++];
            if (c == '\"') break;
            if (c == '\\' && p < s.size()) {
                char n = s[p++];
                switch (n) {
                    case '\"': out.push_back('\"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= s.size() && s[p] == '\\' && s[p + 1] == 'u') {
                            p += 2;
                            uint32_t lo = parse_hex4();
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(n); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return out;
    }
public:
    explicit JsonParser(const std::string& src) : s(src) {}
    JsonVal parse() {
        ws();
        JsonVal v;
        if (p >= s.size()) return v;
        char c = s[p];
        if (c == '\"') {
            v.type = JsonVal::JStr;
            v.sval = parse_string();
            return v;
        }
        if (c == '{') {
            v.type = JsonVal::JObj;
            ++p; ws();
            if (p < s.size() && s[p] == '}') { ++p; return v; }
            while (p < s.size()) {
                ws();
                if (p >= s.size() || s[p] != '\"') break;
                std::string k = parse_string();
                ws();
                if (p < s.size() && s[p] == ':') ++p;
                JsonVal val = parse();
                v.oval.emplace_back(std::move(k), std::move(val));
                ws();
                if (p < s.size() && s[p] == ',') { ++p; continue; }
                if (p < s.size() && s[p] == '}') { ++p; break; }
                break;
            }
            return v;
        }
        if (c == '[') {
            v.type = JsonVal::JArr;
            ++p; ws();
            if (p < s.size() && s[p] == ']') { ++p; return v; }
            while (p < s.size()) {
                v.aval.push_back(parse());
                ws();
                if (p < s.size() && s[p] == ',') { ++p; continue; }
                if (p < s.size() && s[p] == ']') { ++p; break; }
                break;
            }
            return v;
        }
        if (s.compare(p, 4, "true") == 0)  { v.type = JsonVal::JBool; v.bval = true;  p += 4; return v; }
        if (s.compare(p, 5, "false") == 0) { v.type = JsonVal::JBool; v.bval = false; p += 5; return v; }
        if (s.compare(p, 4, "null") == 0)  { v.type = JsonVal::JNull; p += 4; return v; }
        // Number
        size_t start = p;
        if (s[p] == '-') ++p;
        while (p < s.size() && (std::isdigit((unsigned char)s[p]) || s[p] == '.' || s[p] == 'e' || s[p] == 'E' || s[p] == '+' || s[p] == '-')) ++p;
        if (p > start) {
            v.type = JsonVal::JNum;
            v.nraw = s.substr(start, p - start);
            v.nval = std::strtod(v.nraw.c_str(), nullptr);
        }
        return v;
    }
};

inline JsonVal parse_json(const std::string& s) {
    JsonParser jp(s);
    return jp.parse();
}

// ============================================================================
// Qwen4 Native Chat Template + XML Tool-Call Renderer & Parser
// ============================================================================

using ParamTypeMap = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

inline std::string trim_str(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) --b;
    return s.substr(a, b - a);
}

inline std::string render_content_val(const JsonVal* c) {
    if (!c || c->is_null()) return "";
    if (c->is_str()) return c->sval;
    if (c->is_arr()) {
        std::string out;
        for (const auto& part : c->aval) {
            if (part.is_str()) out += part.sval;
            else if (part.is_obj()) {
                std::string t = part.str("type");
                if (t == "text" || t == "input_text" || t == "output_text" || t.empty()) {
                    out += part.str("text");
                }
            }
        }
        return out;
    }
    return c->dump();
}

inline std::string render_qwen4_tool_calls(const JsonVal& tcs) {
    if (!tcs.is_arr()) return "";
    std::string out;
    for (const auto& tc : tcs.aval) {
        if (!tc.is_obj()) continue;
        const JsonVal* fn = tc.get("function");
        std::string name = (fn && fn->is_obj()) ? fn->str("name") : tc.str("name");
        const JsonVal* args_v = (fn && fn->is_obj()) ? fn->get("arguments") : tc.get("arguments");

        JsonVal args_obj;
        if (args_v) {
            if (args_v->is_obj()) args_obj = *args_v;
            else if (args_v->is_str() && !trim_str(args_v->sval).empty()) {
                args_obj = parse_json(args_v->sval);
            }
        }

        out += "<tool_call>\n<function=" + name + ">\n";
        if (args_obj.is_obj()) {
            for (const auto& kv : args_obj.oval) {
                out += "<parameter=" + kv.first + ">\n";
                if (kv.second.is_str()) out += kv.second.sval;
                else out += kv.second.dump();
                out += "\n</parameter>\n";
            }
        }
        out += "</function>\n</tool_call>";
    }
    return out;
}

struct BuiltPrompt {
    std::string full_prompt;
    std::string sys_prefix; // system + tools preamble for ckpt_sys caching
    std::string effort;     // "off", "low", "high", "xhigh"
    ParamTypeMap param_types;
};

inline BuiltPrompt build_qwen4_prompt(const JsonVal& req, bool default_thinking) {
    BuiltPrompt bp;
    std::string reff = req.str("reasoning_effort");
    if (reff == "medium") reff = "low";
    const JsonVal* et = req.get("enable_thinking");
    if (!reff.empty()) {
        bp.effort = (reff == "none" || reff == "off" || reff == "minimal") ? "off" : reff;
    } else if (et && et->is_bool()) {
        bp.effort = et->bval ? "high" : "off";
    } else {
        bp.effort = default_thinking ? "high" : "off";
    }

    // Extract tool parameter schemas so we serialize parsed XML args with exact JSON types!
    const JsonVal* tools_v = req.get("tools");
    bool has_tools = (tools_v && tools_v->is_arr() && !tools_v->aval.empty());
    if (has_tools) {
        for (const auto& tool : tools_v->aval) {
            if (!tool.is_obj()) continue;
            const JsonVal* fn = tool.get("function");
            const JsonVal* src = (fn && fn->is_obj()) ? fn : &tool;
            std::string fname = src->str("name");
            const JsonVal* params = src->get("parameters");
            const JsonVal* props = (params && params->is_obj()) ? params->get("properties") : nullptr;
            if (!fname.empty() && props && props->is_obj()) {
                for (const auto& pkv : props->oval) {
                    if (pkv.second.is_obj()) {
                        std::string ptype = pkv.second.str("type");
                        if (!ptype.empty()) bp.param_types[fname][pkv.first] = ptype;
                    }
                }
            }
        }
    }

    // 1. Official Qwen4 system preamble + tools
    std::string s = "<|im_start|>system\nReasoning effort is set to " + bp.effort + ".";
    if (has_tools) {
        s += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
             "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
        for (const auto& tool : tools_v->aval) {
            if (!tool.is_obj()) continue;
            if (tool.str("type") == "function" && tool.get("function")) {
                s += tool.dump() + "\n";
            } else if (tool.get("function")) {
                s += "{\"type\":\"function\",\"function\":" + tool.get("function")->dump() + "}\n";
            } else {
                s += "{\"type\":\"function\",\"function\":" + tool.dump() + "}\n";
            }
        }
        s += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
             "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";
    }
    if (const auto* rf = req.get("response_format")) {
        std::string rft = rf->str("type");
        if (rft == "json_schema") {
            const auto* js = rf->get("json_schema");
            const auto* sch = (js && js->is_obj()) ? js->get("schema") : nullptr;
            if (sch) {
                s += "\n\nRespond ONLY with a single valid JSON object matching this JSON Schema (no markdown fences, no commentary):\n" + sch->dump();
            }
        } else if (rft == "json_object") {
            s += "\n\nRespond ONLY with a single valid JSON object (no markdown fences, no commentary).";
        }
    }
    s += "<|im_end|>\n";

    // 2. Render messages (mapping developer -> system, preserving leading system messages inside sys_prefix!)
    const JsonVal* msgs_v = req.get("messages");
    bool still_in_sys = true;
    if (msgs_v && msgs_v->is_arr()) {
        // Reorder consecutive tool responses to match preceding assistant tool_call_id order
        std::vector<const JsonVal*> ordered;
        std::vector<std::string> last_call_ids;
        std::vector<std::pair<int, const JsonVal*>> pending_tools;
        bool unresolved = false;

        auto flush_tools = [&]() {
            if (pending_tools.empty()) return;
            if (!unresolved) {
                std::stable_sort(pending_tools.begin(), pending_tools.end(),
                                 [](const auto& a, const auto& b) { return a.first < b.first; });
            }
            for (const auto& it : pending_tools) ordered.push_back(it.second);
            pending_tools.clear();
            unresolved = false;
        };

        for (const auto& m : msgs_v->aval) {
            if (!m.is_obj()) continue;
            std::string role = m.str("role");
            if (role != "tool") {
                flush_tools();
                if (role == "assistant") {
                    last_call_ids.clear();
                    const auto* tcs = m.get("tool_calls");
                    if (tcs && tcs->is_arr()) {
                        for (const auto& c : tcs->aval) {
                            std::string cid = c.str("id");
                            if (!cid.empty()) last_call_ids.push_back(cid);
                        }
                    }
                }
                ordered.push_back(&m);
            } else {
                std::string cid = m.str("tool_call_id");
                int pos = -1;
                for (int i = 0; i < (int)last_call_ids.size(); ++i) {
                    if (!cid.empty() && last_call_ids[i] == cid) { pos = i; break; }
                }
                if (pos < 0) unresolved = true;
                pending_tools.emplace_back(pos, &m);
            }
        }
        flush_tools();

        for (const JsonVal* mp : ordered) {
            std::string role = mp->str("role");
            if (role == "developer") role = "system";

            if (role == "system") {
                s += "<|im_start|>system\n" + render_content_val(mp->get("content")) + "<|im_end|>\n";
                continue;
            }
            if (still_in_sys) {
                bp.sys_prefix = s;
                still_in_sys = false;
            }

            if (role == "user") {
                s += "<|im_start|>user\n" + render_content_val(mp->get("content")) + "<|im_end|>\n";
            } else if (role == "assistant") {
                std::string reasoning = trim_str(render_content_val(mp->get("reasoning_content")));
                if (reasoning.empty()) reasoning = trim_str(render_content_val(mp->get("reasoning")));
                std::string content = trim_str(render_content_val(mp->get("content")));
                s += "<|im_start|>assistant\n<think>" + reasoning + "</think>" + content;
                if (const auto* tcs = mp->get("tool_calls")) {
                    s += render_qwen4_tool_calls(*tcs);
                }
                s += "<|im_end|>\n";
            } else if (role == "tool") {
                s += "<|im_start|>tool\n" + render_content_val(mp->get("content")) + "\n<|im_end|>\n";
            }
        }
    }
    if (still_in_sys) bp.sys_prefix = s;

    // 3. Generation prompt
    s += "<|im_start|>assistant\n<think>";
    if (bp.effort == "off") s += "</think>";
    bp.full_prompt = std::move(s);
    return bp;
}

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

inline bool parse_qwen4_tool_call_block(const std::string& inner, const ParamTypeMap& ptypes,
                                        int call_index, ParsedToolCall& out) {
    std::string body = trim_str(inner);
    if (body.empty()) return false;

    // 1. Native Qwen4 XML format: <function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>
    size_t fn_pos = body.find("<function=");
    if (fn_pos != std::string::npos) {
        size_t fn_gt = body.find('>', fn_pos + 10);
        if (fn_gt == std::string::npos) return false;
        out.name = trim_str(body.substr(fn_pos + 10, fn_gt - (fn_pos + 10)));
        out.id = "call_q4_" + std::to_string(call_index);

        size_t fn_end = body.find("</function>", fn_gt + 1);
        if (fn_end == std::string::npos) fn_end = body.size();
        std::string params_str = body.substr(fn_gt + 1, fn_end - (fn_gt + 1));

        std::string args = "{";
        bool first = true;
        size_t cur = 0;
        auto fn_it = ptypes.find(out.name);
        while (true) {
            size_t p_start = params_str.find("<parameter=", cur);
            if (p_start == std::string::npos) break;
            size_t p_gt = params_str.find('>', p_start + 11);
            if (p_gt == std::string::npos) break;
            std::string pname = trim_str(params_str.substr(p_start + 11, p_gt - (p_start + 11)));
            size_t p_end = params_str.find("</parameter>", p_gt + 1);
            if (p_end == std::string::npos) p_end = params_str.size();
            std::string pval = params_str.substr(p_gt + 1, p_end - (p_gt + 1));
            // Strip exact single leading & trailing newline injected by Qwen4 template
            if (!pval.empty() && pval.front() == '\n') pval.erase(0, 1);
            if (!pval.empty() && pval.back() == '\n')  pval.pop_back();

            std::string expected_type = "string";
            if (fn_it != ptypes.end()) {
                auto pit = fn_it->second.find(pname);
                if (pit != fn_it->second.end()) expected_type = pit->second;
            }

            if (!first) args.push_back(',');
            first = false;
            args += "\"" + json_escape(pname) + "\":";

            std::string tv = trim_str(pval);
            if (expected_type == "integer" || expected_type == "number") {
                char* endp = nullptr;
                (void)std::strtod(tv.c_str(), &endp);
                if (!tv.empty() && endp && *endp == '\0') args += tv;
                else args += "\"" + json_escape(pval) + "\"";
            } else if (expected_type == "boolean") {
                if (tv == "true" || tv == "false") args += tv;
                else args += "\"" + json_escape(pval) + "\"";
            } else if (expected_type == "array" || expected_type == "object") {
                if (!tv.empty() && (tv.front() == '[' || tv.front() == '{')) args += tv;
                else args += "\"" + json_escape(pval) + "\"";
            } else {
                args += "\"" + json_escape(pval) + "\"";
            }
            cur = (p_end < params_str.size()) ? (p_end + 12) : params_str.size();
        }
        args.push_back('}');
        out.arguments_json = std::move(args);
        return !out.name.empty();
    }

    // 2. Fallback: JSON inside <tool_call>{"name": "...", "arguments": {...}}</tool_call>
    if (body.front() == '{') {
        JsonVal j = parse_json(body);
        if (j.is_obj() && !j.str("name").empty()) {
            out.id = "call_q4_" + std::to_string(call_index);
            out.name = j.str("name");
            const JsonVal* av = j.get("arguments");
            if (!av) out.arguments_json = "{}";
            else if (av->is_str()) out.arguments_json = av->sval;
            else out.arguments_json = av->dump();
            return true;
        }
    }
    return false;
}

// ============================================================================
// HTTP Helpers (supports Content-Length, Transfer-Encoding: chunked, 100-continue)
// ============================================================================

inline void send_all(int fd, const std::string& data) {
    size_t off = 0;
    while (off < data.size()) {
        ssize_t n = send(fd, data.data() + off, data.size() - off, MSG_NOSIGNAL);
        if (n <= 0) break;
        off += (size_t)n;
    }
}

inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    return s;
}

inline std::string decode_chunked_body(const std::string& raw, bool& complete) {
    complete = false;
    std::string out;
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t rn = raw.find("\r\n", pos);
        if (rn == std::string::npos) return out;
        std::string hex = raw.substr(pos, rn - pos);
        size_t semi = hex.find(';');
        if (semi != std::string::npos) hex = hex.substr(0, semi);
        size_t chunk_sz = (size_t)std::strtoull(hex.c_str(), nullptr, 16);
        pos = rn + 2;
        if (chunk_sz == 0) {
            if (raw.find("\r\n", pos) != std::string::npos) complete = true;
            return out;
        }
        if (pos + chunk_sz + 2 > raw.size()) return out;
        out.append(raw, pos, chunk_sz);
        pos += chunk_sz + 2;
    }
    return out;
}

inline bool read_http_request(int cfd, std::string& method, std::string& path, std::string& body) {
    std::string req;
    char buf[16384];
    size_t content_len = 0;
    bool has_cl = false;
    bool is_chunked = false;
    bool sent_continue = false;
    size_t header_end = std::string::npos;

    while (true) {
        ssize_t n = recv(cfd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        req.append(buf, (size_t)n);
        if (header_end == std::string::npos) {
            header_end = req.find("\r\n\r\n");
            if (header_end != std::string::npos) {
                std::string hdrs_low = to_lower_ascii(req.substr(0, header_end));
                size_t cl = hdrs_low.find("content-length:");
                if (cl != std::string::npos) {
                    has_cl = true;
                    content_len = (size_t)std::strtoull(hdrs_low.c_str() + cl + 15, nullptr, 10);
                }
                if (hdrs_low.find("transfer-encoding:") != std::string::npos &&
                    hdrs_low.find("chunked") != std::string::npos) {
                    is_chunked = true;
                }
                if (!sent_continue && hdrs_low.find("expect: 100-continue") != std::string::npos) {
                    send_all(cfd, "HTTP/1.1 100 Continue\r\n\r\n");
                    sent_continue = true;
                }
            }
        }
        if (header_end != std::string::npos) {
            if (is_chunked) {
                bool done = false;
                body = decode_chunked_body(req.substr(header_end + 4), done);
                if (done) break;
            } else if (has_cl) {
                if (req.size() >= header_end + 4 + content_len) {
                    body = req.substr(header_end + 4, content_len);
                    break;
                }
            } else {
                body = req.substr(header_end + 4);
                break;
            }
        }
    }
    if (req.empty() || header_end == std::string::npos) return false;
    size_t sp1 = req.find(' ');
    size_t sp2 = (sp1 != std::string::npos) ? req.find(' ', sp1 + 1) : std::string::npos;
    method = (sp1 != std::string::npos) ? req.substr(0, sp1) : "";
    path   = (sp2 != std::string::npos) ? req.substr(sp1 + 1, sp2 - sp1 - 1) : "";
    size_t qm = path.find('?');
    if (qm != std::string::npos) path = path.substr(0, qm);
    return true;
}

// ============================================================================
// OpenAI-Compatible Server Loop
// ============================================================================

inline void run_server(Qwen4Engine& engine, const BPETokenizer& tok,
                       const std::string& host, int port, bool default_thinking, int mtp_k) {
    engine.init_json_bitmask(tok);

    int srv_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (srv_fd < 0) { perror("socket"); exit(1); }
    int opt = 1;
    setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, host.c_str(), &addr.sin_addr);

    if (bind(srv_fd, (sockaddr*)&addr, sizeof(addr)) < 0) { perror("bind"); exit(1); }
    if (listen(srv_fd, 16) < 0) { perror("listen"); exit(1); }

    fprintf(stderr, "[Server] OpenAI-compatible API (with Qwen4 Tool Calling & Prefix Reuse) listening on http://%s:%d/v1\n",
            host.c_str(), port);
    std::mt19937 rng((unsigned)std::chrono::steady_clock::now().time_since_epoch().count());

    while (true) {
        int cfd = accept(srv_fd, nullptr, nullptr);
        if (cfd < 0) continue;

        std::string method, path, body;
        if (!read_http_request(cfd, method, path, body)) {
            close(cfd);
            continue;
        }

        const std::string cors =
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n";

        if (method == "OPTIONS") {
            send_all(cfd, "HTTP/1.1 204 No Content\r\n" + cors + "Content-Length: 0\r\nConnection: close\r\n\r\n");
            close(cfd);
            continue;
        }

        if (method == "GET" && (path == "/" || path == "/index.html")) {
            std::string html(WEBUI_HTML);
            send_all(cfd, "HTTP/1.1 200 OK\r\n" + cors + "Content-Type: text/html; charset=utf-8\r\nContent-Length: " +
                          std::to_string(html.size()) + "\r\nConnection: close\r\n\r\n" + html);
            close(cfd);
            continue;
        }

        if (method == "GET" && (path == "/v1/models" || path == "/models" || path == "/health")) {
            std::string json = "{\"object\":\"list\",\"data\":[{\"id\":\"Qwen4-35B-A3B\",\"object\":\"model\",\"owned_by\":\"local\"}]}";
            send_all(cfd, "HTTP/1.1 200 OK\r\n" + cors + "Content-Type: application/json\r\nContent-Length: " +
                          std::to_string(json.size()) + "\r\nConnection: close\r\n\r\n" + json);
            close(cfd);
            continue;
        }

        if (method == "GET" && (path == "/v1/stats" || path == "/stats")) {
            char buf[512];
            snprintf(buf, sizeof(buf),
                     "{\"version\":\"2.0.0\",\"kv_format\":\"%s\",\"max_ctx\":%d,\"active_tokens\":%zu,"
                     "\"kv_pages\":%zu,\"parked_sessions\":%zu,\"expert_cache_hit_pct\":%.1f,"
                     "\"expert_slots_active\":%d,\"dflash2_enabled\":%s,\"dflash2_accept_pct\":%.1f,"
                     "\"lora_enabled\":%s,\"l2_hints_enabled\":%s}",
                     engine.kv_fmt_name(), engine.max_ctx, engine.token_history.size(),
                     engine.h_kv_pages.size(), engine.parked_sessions.size(),
                     engine.expert_cache.hit_rate(), engine.expert_cache.num_slots,
                     engine.dflash.loaded ? "true" : "false", engine.mtp_accept_rate(),
                     engine.lora_rank > 0 ? "true" : "false",
                     engine.l2_hints_enabled ? "true" : "false");
            std::string json(buf);
            send_all(cfd, "HTTP/1.1 200 OK\r\n" + cors + "Content-Type: application/json\r\nContent-Length: " +
                          std::to_string(json.size()) + "\r\nConnection: close\r\n\r\n" + json);
            close(cfd);
            continue;
        }

        if (method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")) {
            JsonVal req = parse_json(body);
            int max_tokens = (int)req.num("max_completion_tokens", req.num("max_tokens", 4096));
            if (max_tokens <= 0) max_tokens = 4096;
            float temp   = (float)req.num("temperature", 0.6);
            float top_p  = (float)req.num("top_p", 0.95);
            int top_k    = (int)req.num("top_k", 20);
            bool stream  = req.boolean("stream", false);
            bool include_usage = true;
            if (const auto* so = req.get("stream_options")) include_usage = so->boolean("include_usage", true);
            bool json_mode = false;
            if (const auto* rf = req.get("response_format")) {
                std::string rft = rf->str("type");
                if (rft == "json_object" || rft == "json_schema") json_mode = true;
            }

            std::vector<std::string> stop_seqs;
            if (const auto* st = req.get("stop")) {
                if (st->is_str() && !st->sval.empty()) stop_seqs.push_back(st->sval);
                else if (st->is_arr()) {
                    for (const auto& sv : st->aval) if (sv.is_str() && !sv.sval.empty()) stop_seqs.push_back(sv.sval);
                }
            }

            BuiltPrompt bp = build_qwen4_prompt(req, default_thinking);
            auto ids = tok.encode(bp.full_prompt);
            int sys_len = bp.sys_prefix.empty() ? 0 : (int)tok.encode(bp.sys_prefix).size();

            if ((int)ids.size() + 4 >= engine.max_ctx) {
                fprintf(stderr, "[API 400] body=%zu B, prompt=%zu chars, tokens=%zu >= max_ctx=%d\n",
                        body.size(), bp.full_prompt.size(), ids.size(), engine.max_ctx);
                std::string err = "{\"error\":{\"message\":\"Prompt exceeds max_ctx (" +
                                  std::to_string(ids.size()) + " >= " + std::to_string(engine.max_ctx) +
                                  ")\",\"type\":\"invalid_request_error\"}}";
                send_all(cfd, "HTTP/1.1 400 Bad Request\r\n" + cors + "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(err.size()) + "\r\nConnection: close\r\n\r\n" + err);
                close(cfd);
                continue;
            }
            max_tokens = std::min(max_tokens, engine.max_ctx - (int)ids.size() - 4);

            auto t0 = std::chrono::steady_clock::now();
            int reused_toks = 0;
            const float* logits = engine.forward_prefill_smart(ids, sys_len, reused_toks);
            auto t1 = std::chrono::steady_clock::now();

            if (stream) {
                send_all(cfd, "HTTP/1.1 200 OK\r\n" + cors +
                              "Content-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
            }

            // Streaming parser state for <think>...</think> and <tool_call>...</tool_call>
            bool in_think = (bp.effort != "off");
            bool in_tool_call = false;
            std::string pending;
            std::string tool_buf;
            std::string full_content;
            std::string full_reasoning;
            std::vector<ParsedToolCall> parsed_tools;
            int gen_count = 0;
            std::string finish_reason = "stop";

            auto emit_sse_delta = [&](const std::string& delta_json) {
                if (!stream) return;
                std::string chunk = "data: {\"id\":\"chatcmpl-local\",\"object\":\"chat.completion.chunk\",\"model\":\"Qwen4-35B-A3B\","
                                    "\"choices\":[{\"index\":0,\"delta\":" + delta_json + ",\"finish_reason\":null}]}\n\n";
                send_all(cfd, chunk);
            };
            auto emit_content = [&](const std::string& txt) {
                if (txt.empty()) return;
                full_content += txt;
                emit_sse_delta("{\"content\":\"" + json_escape(txt) + "\"}");
            };
            auto emit_reasoning = [&](const std::string& txt) {
                if (txt.empty()) return;
                full_reasoning += txt;
                emit_sse_delta("{\"reasoning_content\":\"" + json_escape(txt) + "\"}");
            };
            auto emit_tool_call = [&](const ParsedToolCall& tc, int idx) {
                if (!stream) return;
                std::string dj = "{\"tool_calls\":[{\"index\":" + std::to_string(idx) +
                                 ",\"id\":\"" + json_escape(tc.id) +
                                 "\",\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(tc.name) +
                                 "\",\"arguments\":\"" + json_escape(tc.arguments_json) + "\"}}]}";
                emit_sse_delta(dj);
            };

            auto process_pending = [&](bool flush_all) {
                while (!pending.empty()) {
                    if (in_think) {
                        size_t end_th = pending.find("</think>");
                        if (end_th != std::string::npos) {
                            emit_reasoning(pending.substr(0, end_th));
                            pending.erase(0, end_th + 8);
                            in_think = false;
                            continue;
                        }
                        if (flush_all) {
                            emit_reasoning(pending);
                            pending.clear();
                            break;
                        }
                        // Keep up to 7 trailing chars in case "</think>" is split across tokens, and never split UTF-8!
                        size_t max_safe = (pending.size() > 7) ? (pending.size() - 7) : 0;
                        size_t safe = utf8_safe_prefix_len(pending, max_safe);
                        if (safe > 0) {
                            emit_reasoning(pending.substr(0, safe));
                            pending.erase(0, safe);
                        }
                        break;
                    } else if (in_tool_call) {
                        size_t end_tc = pending.find("</tool_call>");
                        if (end_tc != std::string::npos) {
                            tool_buf += pending.substr(0, end_tc);
                            pending.erase(0, end_tc + 12);
                            in_tool_call = false;
                            ParsedToolCall ptc;
                            if (parse_qwen4_tool_call_block(tool_buf, bp.param_types, (int)parsed_tools.size(), ptc)) {
                                int idx = (int)parsed_tools.size();
                                parsed_tools.push_back(ptc);
                                emit_tool_call(ptc, idx);
                            }
                            tool_buf.clear();
                            continue;
                        }
                        if (flush_all) {
                            tool_buf += pending;
                            pending.clear();
                            ParsedToolCall ptc;
                            if (parse_qwen4_tool_call_block(tool_buf, bp.param_types, (int)parsed_tools.size(), ptc)) {
                                int idx = (int)parsed_tools.size();
                                parsed_tools.push_back(ptc);
                                emit_tool_call(ptc, idx);
                            }
                            tool_buf.clear();
                            break;
                        }
                        size_t safe = (pending.size() > 11) ? (pending.size() - 11) : 0;
                        if (safe > 0) {
                            tool_buf += pending.substr(0, safe);
                            pending.erase(0, safe);
                        }
                        break;
                    } else {
                        size_t st_tc = pending.find("<tool_call>");
                        if (st_tc != std::string::npos) {
                            emit_content(pending.substr(0, st_tc));
                            pending.erase(0, st_tc + 11);
                            in_tool_call = true;
                            tool_buf.clear();
                            continue;
                        }
                        if (flush_all) {
                            emit_content(pending);
                            pending.clear();
                            break;
                        }
                        // Hold back from last '<' if within 10 chars of end (potential "<tool_call>"), and never split UTF-8!
                        size_t lt = pending.rfind('<');
                        size_t max_safe = pending.size();
                        if (lt != std::string::npos && pending.size() - lt < 11) max_safe = lt;
                        size_t safe = utf8_safe_prefix_len(pending, max_safe);
                        if (safe > 0) {
                            emit_content(pending.substr(0, safe));
                            pending.erase(0, safe);
                        }
                        break;
                    }
                }
            };

            int  json_depth = 0;
            bool json_started = false, json_in_str = false, json_esc = false;

            auto emit_tok = [&](int32_t tid) -> bool {
                if (tid == tok.eos_id || tid == tok.im_end_id) return false;
                std::string piece = tok.decode_token(tid);
                gen_count++;
                pending += piece;

                // Check stop sequences
                for (const auto& ss : stop_seqs) {
                    size_t sp = pending.find(ss);
                    if (sp != std::string::npos) {
                        pending.resize(sp);
                        process_pending(true);
                        return false;
                    }
                }
                // JSON structural auto-termination: once top-level {...} or [...] closes, trim any trailing text & stop!
                if (json_mode && !in_think) {
                    size_t cut_pos = std::string::npos;
                    size_t start_scan = pending.size() - piece.size();
                    for (size_t i = start_scan; i < pending.size(); ++i) {
                        char ch = pending[i];
                        if (json_in_str) {
                            if (json_esc) json_esc = false;
                            else if (ch == '\\') json_esc = true;
                            else if (ch == '"') json_in_str = false;
                        } else {
                            if (ch == '"') json_in_str = true;
                            else if (ch == '{' || ch == '[') { json_started = true; json_depth++; }
                            else if (ch == '}' || ch == ']') {
                                if (json_started && --json_depth == 0) { cut_pos = i + 1; break; }
                            }
                        }
                    }
                    if (cut_pos != std::string::npos) {
                        pending.resize(cut_pos);
                        process_pending(true);
                        return false;
                    }
                }
                process_pending(false);
                if (gen_count >= max_tokens) {
                    finish_reason = "length";
                    return false;
                }
                return true;
            };

            std::vector<float> logits_copy;
            const float* sample_ptr = logits;
            if (json_mode && !in_think && logits) {
                logits_copy.assign(logits, logits + engine.cfg.n_vocab);
                engine.mask_logits_for_json_start(logits_copy.data());
                sample_ptr = logits_copy.data();
            }
            int32_t cur_tok = sample_logits_vec(sample_ptr, engine.cfg.n_vocab, temp, top_k, top_p, rng);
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
            process_pending(true);
            if (!parsed_tools.empty()) finish_reason = "tool_calls";

            auto t2 = std::chrono::steady_clock::now();
            // Save checkpoint of this completed turn for near-instant prefix reuse on next turn!
            engine.save_checkpoint(engine.ckpt_last);

            double ps = std::chrono::duration<double>(t1 - t0).count();
            double ds = std::chrono::duration<double>(t2 - t1).count();
            int new_pf = (int)ids.size() - reused_toks;
            fprintf(stderr, "[API] Prefill %d/%zu tok (reused %d, %.1f tok/s) | Decode %d tok (%.1f tok/s) | Tools %zu | Cache %.1f%% | MTP %.1f%%\n",
                    new_pf, ids.size(), reused_toks, new_pf / std::max(ps, 1e-6),
                    gen_count, gen_count / std::max(ds, 1e-6), parsed_tools.size(),
                    engine.expert_cache.hit_rate(), engine.mtp_accept_rate());
            fprintf(stderr, "[Perf] gdn_graph=ON qsa_graph=ON l2_hints=%s kv=%s lora=%s gpu_lru=%s sparse_qsa=%s reuse=%s reused=%d prefilled=%d gen=%d json=%s prefill=%.3fs decode=%.3fs\n",
                    engine.l2_hints_enabled ? "ON" : "OFF", engine.kv_fmt_name(),
                    engine.lora_rank > 0 ? "ON" : "OFF",
                    engine.gpu_lru_mode ? "ON" : "OFF", engine.sparse_qsa ? "ON" : "OFF",
                    engine.last_reuse_mode.c_str(), reused_toks, new_pf, gen_count,
                    json_mode ? "ON" : "OFF", ps, ds);
            static int req_cnt = 0;
            if (++req_cnt % 4 == 0) engine.expert_cache.save_profile();

            std::string usage_json = "{\"prompt_tokens\":" + std::to_string(ids.size()) +
                                     ",\"completion_tokens\":" + std::to_string(gen_count) +
                                     ",\"total_tokens\":" + std::to_string(ids.size() + gen_count) +
                                     ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(reused_toks) + "}}";

            if (stream) {
                send_all(cfd, "data: {\"id\":\"chatcmpl-local\",\"object\":\"chat.completion.chunk\",\"model\":\"Qwen4-35B-A3B\","
                              "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + finish_reason + "\"}]}\n\n");
                if (include_usage) {
                    send_all(cfd, "data: {\"id\":\"chatcmpl-local\",\"object\":\"chat.completion.chunk\",\"model\":\"Qwen4-35B-A3B\","
                                  "\"choices\":[],\"usage\":" + usage_json + "}\n\n");
                }
                send_all(cfd, "data: [DONE]\n\n");
            } else {
                std::string msg = "{\"role\":\"assistant\",\"content\":\"" + json_escape(full_content) + "\"";
                if (!full_reasoning.empty()) msg += ",\"reasoning_content\":\"" + json_escape(full_reasoning) + "\"";
                if (!parsed_tools.empty()) {
                    msg += ",\"tool_calls\":[";
                    for (size_t i = 0; i < parsed_tools.size(); ++i) {
                        if (i) msg.push_back(',');
                        msg += "{\"id\":\"" + json_escape(parsed_tools[i].id) +
                               "\",\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(parsed_tools[i].name) +
                               "\",\"arguments\":\"" + json_escape(parsed_tools[i].arguments_json) + "\"}}";
                    }
                    msg += "]";
                }
                msg += "}";
                std::string json = "{\"id\":\"chatcmpl-local\",\"object\":\"chat.completion\",\"model\":\"Qwen4-35B-A3B\","
                                   "\"choices\":[{\"index\":0,\"message\":" + msg + ",\"finish_reason\":\"" + finish_reason + "\"}],"
                                   "\"usage\":" + usage_json + "}";
                send_all(cfd, "HTTP/1.1 200 OK\r\n" + cors + "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(json.size()) + "\r\nConnection: close\r\n\r\n" + json);
            }
            close(cfd);
            continue;
        }

        std::string err = "{\"error\":\"Not found\"}";
        send_all(cfd, "HTTP/1.1 404 Not Found\r\n" + cors + "Content-Type: application/json\r\nContent-Length: " +
                      std::to_string(err.size()) + "\r\nConnection: close\r\n\r\n" + err);
        close(cfd);
    }
}

} // namespace http_srv
