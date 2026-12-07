#pragma once
// ============================================================================
// SnapMoE Qwen4-35B-A3B LookAtMyQuant OpenAI & Anthropic HTTP/SSE Server
//
// Features:
//   - OpenAI-compatible:  /v1/chat/completions, /v1/models, /models, /health
//   - Anthropic-compatible: /v1/messages, /v1/messages/count_tokens
//   - Shared Claude Code dynamic-parameter normalizer (`claude_prompt_norm.h`)
//   - Exact Qwen4 ChatML template (`<think>\n\n</think>\n\n` or `<think>\n`)
//   - Native Qwen4 `<tool_call>` (JSON & XML `<function=...>`) -> OpenAI
//     `tool_calls` & Anthropic `tool_use` streaming/non-streaming bridge
//   - Hybrid GDN+KV Prefix Reuse: forward extension + System-Prompt Checkpoint
//     (~63 MB recurrent snapshot -> 95%+ KV reuse across turns & new sessions!)
//   - Full LamqDraftPolicy + 2-Branch Tree + Dynamic Vocab + Suffix Lookup
//   - Periodic repetition-loop breaker + instant client-disconnect abort
// ============================================================================
#include "bpe.hpp"
#include "claude_prompt_norm.h"
#include "lamq_spec_policy.h"
#include "qwen4_dflash2.hpp"
#include "qwen4_lamq_engine.h"
#include "speculate.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <cctype>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace lamq {

class LamqHttpServer {
public:
    struct Config {
        std::string host = "127.0.0.1";
        int port = 18081;
        std::string alias = "qwen4-35b-a3b";
        int spec_k = 7;
        int lookup_max_t = 32;
        float draft_conf = 0.50f;
        bool enable_policy = true;
        bool enable_tree = true;
        bool enable_dyn_vocab = true;
        bool default_think = false;
        bool enable_sys_ckpt = true; // ~63 MB recurrent checkpoint for instant multi-session system KV reuse!
        int idle_unload_sec = 300;   // Auto-unload weights + HTP0 DSP after N idle seconds (0 = disable)
        std::function<void()> on_standby_unload;
        std::function<bool()> on_standby_reload;
    };

private:
    Qwen4LamqEngine & eng_;
    qc::BpeTokenizer & tok_;
    qc::ThreadPool & pool_;
    qc::Qwen4Dflash2Drafter * df2_ = nullptr;
    Config cfg_;

    std::mutex mu_;
    std::vector<int32_t> cached_ids_;
    Qwen4LamqEngine::StateCheckpoint sys_ckpt_;
    bool has_sys_ckpt_ = false;
    Qwen4LamqEngine::StateCheckpoint turn_ckpt_; // Rolling pre-assistant checkpoint (~61 MB constant, 0 extra KV RAM!)
    bool has_turn_ckpt_ = false;
    qc::SuffixDrafterV5 suffix_;
    int req_counter_ = 0;

    static size_t read_status_mb(const char * key) {
        std::ifstream f("/proc/self/status");
        std::string line;
        size_t klen = std::strlen(key);
        while (std::getline(f, line)) {
            if (line.compare(0, klen, key) == 0) {
                return static_cast<size_t>(std::strtoull(line.c_str() + klen, nullptr, 10)) / 1024;
            }
        }
        return 0;
    }

    static std::string json_escape(const std::string & s) {
        std::string out;
        out.reserve(s.size() + 16);
        for (unsigned char c : s) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b";  break;
                case '\f': out += "\\f";  break;
                case '\n': out += "\\n";  break;
                case '\r': out += "\\r";  break;
                case '\t': out += "\\t";  break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
            }
        }
        return out;
    }

    // Deterministic JSON serializer (sorted object keys -> 100% stable KV prefix for tool schemas!)
    static std::string json_dump(const JVal & v) {
        switch (v.type) {
            case JVal::J_NULL: return "null";
            case JVal::J_BOOL: return v.b ? "true" : "false";
            case JVal::J_NUM: {
                if (static_cast<double>(v.i64) == v.num) return std::to_string(v.i64);
                std::ostringstream os;
                os << v.num;
                return os.str();
            }
            case JVal::J_STR: return "\"" + json_escape(v.str) + "\"";
            case JVal::J_ARR: {
                std::string s = "[";
                for (size_t i = 0; i < v.arr.size(); ++i) {
                    if (i) s += ",";
                    s += json_dump(v.arr[i]);
                }
                s += "]";
                return s;
            }
            case JVal::J_OBJ: {
                std::vector<std::string> keys;
                keys.reserve(v.obj.size());
                for (const auto & kv : v.obj) keys.push_back(kv.first);
                std::sort(keys.begin(), keys.end());
                std::string s = "{";
                for (size_t i = 0; i < keys.size(); ++i) {
                    if (i) s += ",";
                    s += "\"" + json_escape(keys[i]) + "\":" + json_dump(v.obj.at(keys[i]));
                }
                s += "}";
                return s;
            }
        }
        return "null";
    }

    static bool send_all(int fd, const void * data, size_t len) {
        const char * p = static_cast<const char *>(data);
        size_t sent = 0;
        while (sent < len) {
            ssize_t n = ::send(fd, p + sent, len - sent, MSG_NOSIGNAL);
            if (n <= 0) return false;
            sent += static_cast<size_t>(n);
        }
        return true;
    }
    static bool send_str(int fd, const std::string & s) { return send_all(fd, s.data(), s.size()); }

    static void send_json(int fd, int status, const std::string & body) {
        const char * st = (status == 200) ? "OK" : (status == 400 ? "Bad Request" : (status == 404 ? "Not Found" : "Internal Server Error"));
        std::ostringstream oss;
        oss << "HTTP/1.1 " << status << " " << st << "\r\n"
            << "Content-Type: application/json; charset=utf-8\r\n"
            << "Access-Control-Allow-Origin: *\r\n"
            << "Access-Control-Allow-Headers: *\r\n"
            << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Connection: close\r\n\r\n"
            << body;
        send_str(fd, oss.str());
    }

    static bool read_http_request(int fd, std::string & method, std::string & path, std::string & body) {
        std::string raw;
        char buf[8192];
        size_t hdr_end = std::string::npos;
        while (hdr_end == std::string::npos) {
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) return false;
            raw.append(buf, static_cast<size_t>(n));
            hdr_end = raw.find("\r\n\r\n");
            if (raw.size() > 64 * 1024 * 1024) return false;
        }
        std::string hdr = raw.substr(0, hdr_end);
        body = raw.substr(hdr_end + 4);

        size_t line_end = hdr.find("\r\n");
        std::string req_line = (line_end == std::string::npos) ? hdr : hdr.substr(0, line_end);
        {
            std::istringstream iss(req_line);
            iss >> method >> path;
        }
        size_t qpos = path.find('?');
        if (qpos != std::string::npos) path = path.substr(0, qpos);

        size_t content_len = 0;
        bool chunked = false;
        size_t pos = (line_end == std::string::npos) ? hdr.size() : line_end + 2;
        while (pos < hdr.size()) {
            size_t nxt = hdr.find("\r\n", pos);
            std::string l = (nxt == std::string::npos) ? hdr.substr(pos) : hdr.substr(pos, nxt - pos);
            size_t col = l.find(':');
            if (col != std::string::npos) {
                std::string k = l.substr(0, col);
                for (char & c : k) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                std::string v = claude_norm::trim_ws(l.substr(col + 1));
                if (k == "content-length") content_len = static_cast<size_t>(std::strtoull(v.c_str(), nullptr, 10));
                if (k == "transfer-encoding" && v.find("chunked") != std::string::npos) chunked = true;
            }
            if (nxt == std::string::npos) break;
            pos = nxt + 2;
        }
        while (!chunked && body.size() < content_len) {
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            body.append(buf, static_cast<size_t>(n));
        }
        if (chunked) {
            // Simple chunked decoder
            std::string dec;
            size_t p = 0;
            while (true) {
                while (body.find("\r\n", p) == std::string::npos) {
                    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                    if (n <= 0) break;
                    body.append(buf, static_cast<size_t>(n));
                }
                size_t cr = body.find("\r\n", p);
                if (cr == std::string::npos) break;
                size_t clen = static_cast<size_t>(std::strtoull(body.substr(p, cr - p).c_str(), nullptr, 16));
                p = cr + 2;
                if (clen == 0) break;
                while (body.size() < p + clen + 2) {
                    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                    if (n <= 0) break;
                    body.append(buf, static_cast<size_t>(n));
                }
                dec.append(body, p, std::min(clen, body.size() - p));
                p += clen + 2;
            }
            body = std::move(dec);
        }
        return !method.empty();
    }

    static std::string extract_text(const JVal & c) {
        if (c.type == JVal::J_STR) return c.str;
        if (c.type == JVal::J_ARR) {
            std::string out;
            for (const auto & item : c.arr) {
                if (item.type == JVal::J_STR) {
                    if (!out.empty()) out += "\n";
                    out += item.str;
                } else if (item.type == JVal::J_OBJ) {
                    std::string tp = item.has("type") ? item.at("type").as_str() : "";
                    if ((tp == "text" || tp == "input_text" || tp.empty()) && item.has("text")) {
                        if (!out.empty()) out += "\n";
                        out += item.at("text").as_str();
                    } else if (tp == "tool_result") {
                        std::string tr = item.has("content") ? extract_text(item.at("content")) : "";
                        if (!out.empty()) out += "\n";
                        out += "<tool_response>\n" + tr + "\n</tool_response>";
                    }
                }
            }
            return out;
        }
        return "";
    }

    // Build deterministic Qwen4 ChatML prompt (split into static system prefix + rolling turn prefix + gen suffix!)
    struct FormattedPrompt {
        std::string sys_prefix;  // `<|im_start|>system\n...<|im_end|>\n` (cross-session checkpoint!)
        std::string turn_prefix; // everything before trailing `<|im_start|>assistant\n<think>...` (rolling turn checkpoint!)
        std::string full_prompt;
        bool use_think = false;
        bool has_tools = false;
    };

    FormattedPrompt format_qwen4_prompt(const JVal & req, bool is_anthropic) const {
        FormattedPrompt fp;
        bool use_think = cfg_.default_think;
        if (req.has("reasoning_effort")) {
            std::string eff = req.at("reasoning_effort").as_str();
            use_think = !(eff == "none" || eff == "off" || eff == "0" || eff == "false");
        } else if (req.has("thinking") && req.at("thinking").type == JVal::J_OBJ) {
            const auto & th = req.at("thinking");
            if (th.has("type")) use_think = (th.at("type").as_str() == "enabled");
        }
        fp.use_think = use_think;

        const JVal * msgs = (req.has("messages") && req.at("messages").type == JVal::J_ARR) ? &req.at("messages") : nullptr;
        int first_user_idx = -1;
        if (msgs) {
            for (int i = 0; i < static_cast<int>(msgs->arr.size()); ++i) {
                const auto & m = msgs->arr[i];
                std::string role = m.has("role") ? m.at("role").as_str() : "";
                if (role == "user") { first_user_idx = i; break; }
            }
        }
        const bool can_defer = (first_user_idx >= 0);

        // 1. Deterministic Tools block (sorted by tool name -> never busts KV cache!)
        std::string tools_block;
        if (req.has("tools") && req.at("tools").type == JVal::J_ARR && !req.at("tools").arr.empty()) {
            std::vector<std::pair<std::string, std::string>> tdefs;
            for (const auto & t : req.at("tools").arr) {
                if (t.type != JVal::J_OBJ) continue;
                std::string name, schema_json;
                if (t.has("function") && t.at("function").type == JVal::J_OBJ) {
                    const auto & fn = t.at("function");
                    name = fn.has("name") ? fn.at("name").as_str() : "";
                    schema_json = json_dump(t);
                } else if (t.has("name")) {
                    // Anthropic tool format -> normalize to OpenAI function wrapper for Qwen4
                    name = t.at("name").as_str();
                    JVal norm;
                    norm.type = JVal::J_OBJ;
                    JVal tp; tp.type = JVal::J_STR; tp.str = "function";
                    norm.obj["type"] = tp;
                    JVal fn; fn.type = JVal::J_OBJ;
                    fn.obj["name"] = t.at("name");
                    if (t.has("description")) fn.obj["description"] = t.at("description");
                    if (t.has("input_schema")) fn.obj["parameters"] = t.at("input_schema");
                    norm.obj["function"] = fn;
                    schema_json = json_dump(norm);
                }
                if (!name.empty()) tdefs.emplace_back(name, schema_json);
            }
            if (!tdefs.empty()) {
                fp.has_tools = true;
                std::sort(tdefs.begin(), tdefs.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
                tools_block = "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                              "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
                for (const auto & td : tdefs) tools_block += td.second + "\n";
                tools_block += "</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
                               "<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";
            }
        }

        // 2. Static-first system normalization (shared claude_prompt_norm.h!)
        std::string static_sys, deferred_sys;
        if (req.has("system")) {
            const auto & sv = req.at("system");
            if (sv.type == JVal::J_ARR) {
                bool any_cached = false;
                for (const auto & b : sv.arr) if (b.type == JVal::J_OBJ && b.has("cache_control")) { any_cached = true; break; }
                for (const auto & b : sv.arr) {
                    std::string raw = (b.type == JVal::J_STR) ? b.str : (b.has("text") ? b.at("text").as_str() : "");
                    if (raw.empty()) continue;
                    bool has_cc = (b.type == JVal::J_OBJ && b.has("cache_control"));
                    std::string cleaned = claude_norm::normalize_sys_text(raw, deferred_sys, can_defer);
                    if (cleaned.empty()) continue;
                    if (can_defer && !has_cc && (any_cached || claude_norm::is_volatile_sys_block(cleaned))) {
                        if (!deferred_sys.empty()) deferred_sys += "\n\n";
                        deferred_sys += cleaned;
                    } else {
                        if (!static_sys.empty()) static_sys += "\n\n";
                        static_sys += cleaned;
                    }
                }
            } else {
                static_sys = claude_norm::normalize_sys_text(extract_text(sv), deferred_sys, can_defer);
            }
        }

        size_t start_idx = 0;
        if (msgs && !msgs->arr.empty()) {
            const auto & m0 = msgs->arr[0];
            std::string rs0 = m0.has("role") ? m0.at("role").as_str() : "";
            if (rs0 == "system" || rs0 == "developer") {
                std::string raw = m0.has("content") ? extract_text(m0.at("content")) : "";
                std::string cleaned = claude_norm::normalize_sys_text(raw, deferred_sys, can_defer);
                if (!cleaned.empty()) {
                    if (!static_sys.empty()) static_sys += "\n\n";
                    static_sys += cleaned;
                }
                start_idx = 1;
            }
        }

        std::string full_sys = static_sys + tools_block;
        if (!can_defer && !deferred_sys.empty()) {
            if (!full_sys.empty()) full_sys += "\n\n";
            full_sys += deferred_sys;
        }
        if (!full_sys.empty()) {
            fp.sys_prefix = "<|im_start|>system\n" + full_sys + "<|im_end|>\n";
        }
        std::string prompt = fp.sys_prefix;

        // 3. Conversation messages
        if (msgs) {
            for (size_t i = start_idx; i < msgs->arr.size(); ++i) {
                const auto & m = msgs->arr[i];
                std::string role = m.has("role") ? m.at("role").as_str() : "user";
                std::string text = m.has("content") ? extract_text(m.at("content")) : "";

                if (role == "system" || role == "developer") {
                    std::string dummy;
                    text = claude_norm::normalize_sys_text(text, dummy, false);
                    if (text.empty()) continue;
                    prompt += "<|im_start|>system\n" + text + "<|im_end|>\n";
                } else if (role == "tool") {
                    prompt += "<|im_start|>user\n<tool_response>\n" + text + "\n</tool_response><|im_end|>\n";
                } else if (role == "assistant") {
                    std::string body = text;
                    // OpenAI assistant tool_calls
                    if (m.has("tool_calls") && m.at("tool_calls").type == JVal::J_ARR) {
                        for (const auto & tc : m.at("tool_calls").arr) {
                            if (tc.type != JVal::J_OBJ || !tc.has("function")) continue;
                            const auto & fn = tc.at("function");
                            std::string fname = fn.has("name") ? fn.at("name").as_str() : "";
                            std::string fargs = fn.has("arguments") ? fn.at("arguments").as_str() : "{}";
                            if (!body.empty()) body += "\n";
                            body += "<tool_call>\n{\"name\": \"" + json_escape(fname) + "\", \"arguments\": " + fargs + "}\n</tool_call>";
                        }
                    }
                    // Anthropic assistant tool_use blocks
                    if (is_anthropic && m.has("content") && m.at("content").type == JVal::J_ARR) {
                        for (const auto & blk : m.at("content").arr) {
                            if (blk.type == JVal::J_OBJ && blk.has("type") && blk.at("type").as_str() == "tool_use") {
                                std::string fname = blk.has("name") ? blk.at("name").as_str() : "";
                                std::string fargs = blk.has("input") ? json_dump(blk.at("input")) : "{}";
                                if (!body.empty()) body += "\n";
                                body += "<tool_call>\n{\"name\": \"" + json_escape(fname) + "\", \"arguments\": " + fargs + "}\n</tool_call>";
                            }
                        }
                    }
                    prompt += "<|im_start|>assistant\n" + body + "<|im_end|>\n";
                } else {
                    if (static_cast<int>(i) == first_user_idx && !deferred_sys.empty()) {
                        text = deferred_sys + "\n\n" + text;
                    }
                    prompt += "<|im_start|>user\n" + text + "<|im_end|>\n";
                }
            }
        }

        fp.turn_prefix = prompt;
        // Exact Qwen4 generation prefix!
        if (use_think) prompt += "<|im_start|>assistant\n<think>\n";
        else           prompt += "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        fp.full_prompt = std::move(prompt);
        return fp;
    }

    struct ParsedToolCall {
        std::string id;
        std::string name;
        std::string args_json;
    };

    // Parse Qwen4 `<tool_call>...</tool_call>` (both JSON and XML `<function=name><parameter=k>v</parameter></function>`)
    static std::string parse_tool_calls(const std::string & text, std::vector<ParsedToolCall> & out_calls, int req_id) {
        std::string clean;
        size_t pos = 0;
        int idx = 0;
        while (pos < text.size()) {
            size_t s = text.find("<tool_call>", pos);
            if (s == std::string::npos) {
                clean.append(text, pos, text.size() - pos);
                break;
            }
            clean.append(text, pos, s - pos);
            size_t e = text.find("</tool_call>", s + 11);
            if (e == std::string::npos) {
                clean.append(text, s, text.size() - s);
                break;
            }
            std::string inner = claude_norm::trim_ws(text.substr(s + 11, e - (s + 11)));
            pos = e + 12;

            ParsedToolCall tc;
            tc.id = "call_q4_" + std::to_string(req_id) + "_" + std::to_string(idx++);
            bool parsed = false;

            // Format A: JSON `{"name": "...", "arguments": {...}}`
            if (!inner.empty() && inner[0] == '{') {
                try {
                    JVal j = JsonParser::parse(inner.data(), inner.size());
                    if (j.type == JVal::J_OBJ && j.has("name")) {
                        tc.name = j.at("name").as_str();
                        if (j.has("arguments")) {
                            const auto & a = j.at("arguments");
                            tc.args_json = (a.type == JVal::J_STR) ? a.str : json_dump(a);
                        } else {
                            tc.args_json = "{}";
                        }
                        parsed = !tc.name.empty();
                    }
                } catch (...) {}
            }
            // Format B: Qwen XML `<function=bash><parameter=command>...</parameter></function>`
            if (!parsed) {
                size_t fn_pos = inner.find("<function=");
                if (fn_pos != std::string::npos) {
                    size_t fn_end = inner.find('>', fn_pos + 10);
                    if (fn_end != std::string::npos) {
                        tc.name = claude_norm::trim_ws(inner.substr(fn_pos + 10, fn_end - (fn_pos + 10)));
                        std::map<std::string, std::string> params;
                        size_t pp = fn_end + 1;
                        while (true) {
                            size_t ps = inner.find("<parameter=", pp);
                            if (ps == std::string::npos) break;
                            size_t pe = inner.find('>', ps + 11);
                            if (pe == std::string::npos) break;
                            std::string pk = claude_norm::trim_ws(inner.substr(ps + 11, pe - (ps + 11)));
                            size_t vend = inner.find("</parameter>", pe + 1);
                            if (vend == std::string::npos) break;
                            std::string pv = inner.substr(pe + 1, vend - (pe + 1));
                            if (!pv.empty() && pv.front() == '\n') pv.erase(pv.begin());
                            if (!pv.empty() && pv.back() == '\n') pv.pop_back();
                            params[pk] = pv;
                            pp = vend + 12;
                        }
                        std::string a = "{";
                        bool first = true;
                        for (const auto & kv : params) {
                            if (!first) a += ",";
                            first = false;
                            a += "\"" + json_escape(kv.first) + "\":\"" + json_escape(kv.second) + "\"";
                        }
                        a += "}";
                        tc.args_json = a;
                        parsed = !tc.name.empty();
                    }
                }
            }
            if (parsed) out_calls.push_back(std::move(tc));
            else clean.append(text, s, (e + 12) - s);
        }
        return claude_norm::trim_ws(clean);
    }

    // Exact periodic repetition-loop detector (1..128 token cycles repeated >= 4 times)
    static bool has_repetition_loop(const std::vector<int32_t> & gen) {
        const int n = static_cast<int>(gen.size());
        if (n < 32) return false;
        for (int p = 1; p <= 128; ++p) {
            const int reps = (p <= 8) ? 6 : 4;
            if (n < p * reps) continue;
            bool match = true;
            const int tail = n - p;
            for (int r = 1; r < reps && match; ++r) {
                const int off = tail - r * p;
                for (int i = 0; i < p; ++i) {
                    if (gen[off + i] != gen[tail + i]) { match = false; break; }
                }
            }
            if (match) return true;
        }
        return false;
    }

    static std::string flush_valid_utf8(std::string & pending) {
        size_t n = pending.size();
        if (n == 0) return "";
        size_t keep = 0;
        for (size_t back = 1; back <= std::min<size_t>(3, n); ++back) {
            unsigned char c = static_cast<unsigned char>(pending[n - back]);
            if ((c & 0xC0) == 0x80) continue;
            size_t need = 1;
            if ((c & 0xE0) == 0xC0) need = 2;
            else if ((c & 0xF0) == 0xE0) need = 3;
            else if ((c & 0xF8) == 0xF0) need = 4;
            if (back < need) keep = back;
            break;
        }
        size_t emit = n - keep;
        std::string out = pending.substr(0, emit);
        pending.erase(0, emit);
        return out;
    }

    struct GenResult {
        std::string content;
        std::string reasoning;
        std::vector<ParsedToolCall> tool_calls;
        std::string finish_reason = "stop";
        int prompt_tokens = 0;
        int cache_n = 0;
        int predicted_n = 0;
        int spec_drafted = 0;
        int spec_accepted = 0;
        double prompt_ms = 0.0;
        double gen_ms = 0.0;
        bool aborted = false;
    };

    GenResult run_generation(
        const FormattedPrompt & fp,
        int max_tokens,
        int req_id,
        const std::function<bool(const std::string & delta, bool is_reasoning)> & on_delta
    ) {
        GenResult res;
        using Clock = std::chrono::steady_clock;

        std::vector<int32_t> prompt_ids = tok_.encode(fp.full_prompt);
        std::vector<int32_t> sys_ids = fp.sys_prefix.empty() ? std::vector<int32_t>{} : tok_.encode(fp.sys_prefix);
        std::vector<int32_t> turn_ids = fp.turn_prefix.empty() ? std::vector<int32_t>{} : tok_.encode(fp.turn_prefix);
        if (prompt_ids.empty()) prompt_ids = {785, 3974, 13876};
        res.prompt_tokens = static_cast<int>(prompt_ids.size());

        const int max_ctx = eng_.opt.max_ctx;
        if (res.prompt_tokens >= max_ctx - 8) {
            res.finish_reason = "length";
            return res;
        }
        max_tokens = std::min(max_tokens, max_ctx - 4 - res.prompt_tokens);

        // 1. Exact Prefix Reuse:
        //    Level 1A: Exact live forward hit (`cached_ids_`)
        //    Level 1B: Rolling Pre-Assistant Turn Checkpoint (`turn_ckpt_`, ~61 MB GDN-only, reuses live append-only KV!)
        //    Level 2 : Static System-Prompt Checkpoint (`sys_ckpt_`, cross-session reuse!)
        //    Level 3 : Cold Reset
        int cache_n = 0;
        bool exact_fwd = !cached_ids_.empty() &&
                         eng_.pos() == static_cast<int>(cached_ids_.size()) &&
                         prompt_ids.size() > cached_ids_.size() &&
                         std::equal(cached_ids_.begin(), cached_ids_.end(), prompt_ids.begin());
        bool turn_hit = !exact_fwd && cfg_.enable_sys_ckpt && has_turn_ckpt_ &&
                        !turn_ckpt_.tokens.empty() &&
                        eng_.pos() >= turn_ckpt_.pos &&
                        prompt_ids.size() > turn_ckpt_.tokens.size() &&
                        std::equal(turn_ckpt_.tokens.begin(), turn_ckpt_.tokens.end(), prompt_ids.begin());
        if (exact_fwd) {
            cache_n = static_cast<int>(cached_ids_.size());
        } else if (turn_hit) {
            eng_.restore_checkpoint(turn_ckpt_);
            cached_ids_ = turn_ckpt_.tokens;
            cache_n = turn_ckpt_.pos;
            if (df2_ && df2_->loaded()) df2_->truncate(cache_n);
        } else if (cfg_.enable_sys_ckpt && has_sys_ckpt_ && !sys_ids.empty() &&
                   sys_ckpt_.tokens == sys_ids &&
                   prompt_ids.size() > sys_ids.size() &&
                   std::equal(sys_ids.begin(), sys_ids.end(), prompt_ids.begin())) {
            eng_.restore_checkpoint(sys_ckpt_);
            has_turn_ckpt_ = false;
            turn_ckpt_ = Qwen4LamqEngine::StateCheckpoint{};
            cached_ids_ = sys_ids;
            cache_n = static_cast<int>(sys_ids.size());
            if (df2_ && df2_->loaded()) df2_->truncate(cache_n);
        } else {
            eng_.reset_state();
            has_turn_ckpt_ = false;
            turn_ckpt_ = Qwen4LamqEngine::StateCheckpoint{};
            has_sys_ckpt_ = false;
            sys_ckpt_ = Qwen4LamqEngine::StateCheckpoint{};
            cached_ids_.clear();
            suffix_.reset();
            if (df2_ && df2_->loaded()) {
                df2_->reset();
                df2_->clear_dynamic_tokens();
            }
            cache_n = 0;
        }
        res.cache_n = cache_n;

        auto tp0 = Clock::now();
        // If we don't have a checkpoint for this static system prefix yet (and system prefix >= 64 tok),
        // prefill sys_ids first, save the 61 MB checkpoint, then prefill the remaining user prompt!
        const bool want_new_ckpt = cfg_.enable_sys_ckpt &&
                                   cache_n == 0 &&
                                   sys_ids.size() >= 64 &&
                                   prompt_ids.size() > sys_ids.size() &&
                                   std::equal(sys_ids.begin(), sys_ids.end(), prompt_ids.begin());
        if (want_new_ckpt) {
            const int S = static_cast<int>(sys_ids.size());
            eng_.step_batch(prompt_ids.data(), S, /*logits_from=*/S); // skip LM head for system prefix!
            if (df2_ && df2_->loaded()) {
                if (cfg_.enable_dyn_vocab) df2_->add_dynamic_tokens(prompt_ids.data(), S);
                pool_.begin_active();
                df2_->update_context(eng_.batch_taps().data(), S, 0);
                pool_.end_active();
            }
            eng_.save_checkpoint(sys_ckpt_, sys_ids);
            has_sys_ckpt_ = true;
            cached_ids_ = sys_ids;
            cache_n = S;
        }

        // Rolling Pre-Assistant Turn Checkpoint:
        // Prefill up to right BEFORE `<|im_start|>assistant\n<think>...` and snapshot ~61 MB GDN state!
        // Next turn (tool response or user follow-up) reuses 100% of conversation history up to here even
        // when assistant `<think>` / `<tool_call>` formatting differs on replay!
        const bool want_turn_ckpt = cfg_.enable_sys_ckpt &&
                                    turn_ids.size() > static_cast<size_t>(cache_n) &&
                                    turn_ids.size() < prompt_ids.size() &&
                                    std::equal(turn_ids.begin(), turn_ids.end(), prompt_ids.begin());
        if (want_turn_ckpt) {
            const int T = static_cast<int>(turn_ids.size());
            const int dT = T - cache_n;
            eng_.step_batch(prompt_ids.data() + cache_n, dT, /*logits_from=*/dT); // skip LM head!
            if (df2_ && df2_->loaded()) {
                if (cfg_.enable_dyn_vocab) df2_->add_dynamic_tokens(prompt_ids.data() + cache_n, dT);
                pool_.begin_active();
                df2_->update_context(eng_.batch_taps().data(), dT, cache_n);
                pool_.end_active();
            }
            eng_.save_checkpoint(turn_ckpt_, turn_ids);
            has_turn_ckpt_ = true;
            cached_ids_.insert(cached_ids_.end(), prompt_ids.begin() + cache_n, prompt_ids.begin() + T);
            cache_n = T;
        }

        const int rem_p = res.prompt_tokens - cache_n;
        if (rem_p > 0) {
            eng_.step_batch(prompt_ids.data() + cache_n, rem_p, /*logits_from=*/rem_p - 1);
            if (df2_ && df2_->loaded()) {
                if (cfg_.enable_dyn_vocab) df2_->add_dynamic_tokens(prompt_ids.data() + cache_n, rem_p);
                pool_.begin_active();
                df2_->update_context(eng_.batch_taps().data(), rem_p, cache_n);
                pool_.end_active();
            }
            cached_ids_.insert(cached_ids_.end(), prompt_ids.begin() + cache_n, prompt_ids.end());
        }
        res.prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();

        int32_t next_id = eng_.batch_argmax()[rem_p - 1];
        const int32_t id_im_end   = tok_.find_token("<|im_end|>");
        const int32_t id_q_think  = tok_.find_token("<think>");
        const int32_t id_q_ethink = tok_.find_token("</think>");
        auto is_eos = [&](int32_t id) {
            return id == eng_.cfg.eos_id || id == 248044 || id == 248046 || id == 151645 || (id_im_end >= 0 && id == id_im_end);
        };

        bool in_thinking = fp.use_think;
        bool in_tool_tag = false;
        std::string pending_utf8;
        std::string raw_text;
        std::vector<int32_t> gen_toks;
        std::vector<int32_t> hist = cached_ids_;

        const bool has_df2 = (df2_ && df2_->loaded());
        const bool use_spec = (cfg_.spec_k > 0) && (has_df2 || cfg_.lookup_max_t > 0);
        const bool use_policy = cfg_.enable_policy && has_df2;
        LamqDraftPolicy policy(eng_.opt.cold_cache_mb, cfg_.enable_tree && has_df2,
                               std::max(8, std::min(LamqDraftPolicy::kMaxT, cfg_.lookup_max_t + 1)));
        if (cfg_.enable_dyn_vocab && has_df2) df2_->add_dynamic_tokens(&next_id, 1);

        auto emit_token = [&](int32_t tid, bool & stop_now) -> bool {
            stop_now = false;
            if (is_eos(tid)) { stop_now = true; return false; }
            res.predicted_n++;
            gen_toks.push_back(tid);
            if (id_q_think >= 0 && tid == id_q_think) { in_thinking = true; return true; }
            if (id_q_ethink >= 0 && tid == id_q_ethink) { in_thinking = false; return true; }

            std::string piece = tok_.decode_piece(tid);
            pending_utf8 += piece;
            std::string valid = flush_valid_utf8(pending_utf8);
            if (!valid.empty()) {
                if (in_thinking) {
                    res.reasoning += valid;
                    if (on_delta && !on_delta(valid, true)) { res.aborted = true; return false; }
                } else {
                    raw_text += valid;
                    // Suppress streaming raw `<tool_call>` XML to client when tools are enabled
                    if (fp.has_tools && !in_tool_tag && raw_text.find("<tool_call>") != std::string::npos) {
                        in_tool_tag = true;
                    }
                    if (!in_tool_tag && on_delta) {
                        if (!on_delta(valid, false)) { res.aborted = true; return false; }
                    }
                }
            }
            if (has_repetition_loop(gen_toks)) {
                stop_now = true;
                return false;
            }
            return true;
        };

        auto tg0 = Clock::now();
        while (res.predicted_n < max_tokens && !res.aborted) {
            bool stop_now = false;
            if (!emit_token(next_id, stop_now)) {
                if (!res.aborted && stop_now && is_eos(next_id) && eng_.pos() < max_ctx - 2) {
                    // Advance KV/GDN with <|im_end|> so next turn can extend seamlessly!
                    eng_.step_batch(&next_id, 1, 1);
                    if (has_df2) { pool_.begin_active(); df2_->update_context(eng_.batch_taps().data(), 1, eng_.pos() - 1); pool_.end_active(); }
                    cached_ids_.push_back(next_id);
                }
                break;
            }
            if (res.predicted_n >= max_tokens || eng_.pos() >= max_ctx - 2) {
                res.finish_reason = "length";
                break;
            }

            const int base_pos = eng_.pos();
            const int rem = std::min(max_tokens - res.predicted_n, max_ctx - 3 - base_pos);
            if (!use_spec || rem <= 1) {
                eng_.step_batch(&next_id, 1, 0);
                if (has_df2) { pool_.begin_active(); df2_->update_context(eng_.batch_taps().data(), 1, base_pos); pool_.end_active(); }
                cached_ids_.push_back(next_id);
                hist.push_back(next_id);
                next_id = eng_.batch_argmax()[0];
                if (cfg_.enable_dyn_vocab && has_df2) df2_->add_dynamic_tokens(&next_id, 1);
                continue;
            }

            eng_.prefetch_early_layers();
            int32_t cand[65];
            cand[0] = next_id;
            int n_draft = 0, tree_split = 0, lk_mlen = 0;
            bool used_suffix = false;
            double step_draft_ms = 0.0;
            qc::Qwen4Dflash2Drafter::TreeProposal tp;
            LamqDraftPolicy::Decision dec;

            if (use_policy) {
                int32_t lk_buf[64];
                int s_n = 0;
                if (cfg_.lookup_max_t > 0) {
                    const int max_lk = std::min({LamqDraftPolicy::kMaxT - 1, cfg_.lookup_max_t, rem - 1});
                    s_n = suffix_.propose(hist, next_id, max_lk, lk_buf, &lk_mlen, 3);
                }
                const bool strong_lk = (s_n >= 6 && lk_mlen >= 12);
                const int k_try = std::min({df2_->max_drafts(), cfg_.spec_k, rem - 1});
                if (!strong_lk && k_try > 0) {
                    auto td0 = Clock::now();
                    pool_.begin_active();
                    df2_->draft_tree(next_id, base_pos, k_try, tp, cfg_.enable_tree ? 3 : 0);
                    pool_.end_active();
                    step_draft_ms = std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
                }
                const int max_df2_B = std::min({df2_->max_drafts() + 1, cfg_.spec_k + 1, rem, 8});
                dec = policy.choose(strong_lk ? nullptr : tp.probs_a, strong_lk ? 0 : tp.n_a,
                                    strong_lk ? nullptr : tp.probs_b, strong_lk ? 0 : tp.n_b,
                                    s_n, lk_mlen, max_df2_B);
                if (dec.mode == LamqDraftPolicy::Mode::Lookup && dec.n_a > 0) {
                    n_draft = dec.n_a;
                    for (int i = 0; i < n_draft; ++i) cand[1 + i] = lk_buf[i];
                    used_suffix = true;
                } else if (dec.mode == LamqDraftPolicy::Mode::Df2Chain && dec.n_a > 0) {
                    n_draft = dec.n_a;
                    for (int i = 0; i < n_draft; ++i) cand[1 + i] = tp.toks_a[i];
                } else if (dec.mode == LamqDraftPolicy::Mode::Df2Tree && dec.n_a > 0 && dec.n_b > 0) {
                    tree_split = 1 + dec.n_a;
                    n_draft = dec.n_a + dec.n_b;
                    for (int i = 0; i < dec.n_a; ++i) cand[1 + i] = tp.toks_a[i];
                    for (int i = 0; i < dec.n_b; ++i) cand[tree_split + i] = tp.toks_b[i];
                }
            } else {
                if (cfg_.lookup_max_t > 0) {
                    const int max_lk = std::min({63, cfg_.lookup_max_t, rem - 1});
                    int mlen = 0;
                    const int s_n = suffix_.propose(hist, next_id, max_lk, cand + 1, &mlen, 3);
                    if (s_n > 0 && (!has_df2 || (mlen >= 4 && s_n >= 4))) { n_draft = s_n; used_suffix = true; lk_mlen = mlen; }
                }
                if (n_draft == 0 && has_df2) {
                    const int k_try = std::min({df2_->max_drafts(), cfg_.spec_k, rem - 1});
                    pool_.begin_active();
                    n_draft = df2_->draft(next_id, base_pos, k_try, cand + 1, nullptr, cfg_.draft_conf);
                    pool_.end_active();
                }
            }

            if (n_draft <= 0) {
                auto tp1 = Clock::now();
                eng_.step_batch(&next_id, 1, 0);
                double pms = std::chrono::duration<double, std::milli>(Clock::now() - tp1).count();
                if (use_policy) policy.observe_cost(1, pms, 0.0);
                if (has_df2) { pool_.begin_active(); df2_->update_context(eng_.batch_taps().data(), 1, base_pos); pool_.end_active(); }
                cached_ids_.push_back(next_id);
                hist.push_back(next_id);
                next_id = eng_.batch_argmax()[0];
                if (cfg_.enable_dyn_vocab && has_df2) df2_->add_dynamic_tokens(&next_id, 1);
                continue;
            }

            const int B = 1 + n_draft;
            res.spec_drafted += n_draft;
            auto tv0 = Clock::now();
            eng_.begin_spec_verify(B, tree_split);
            eng_.step_batch(cand, B, 0);
            double vms = std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();
            cached_ids_.push_back(next_id);
            hist.push_back(next_id);

            int path_idx[65];
            int path_len = 0;
            path_idx[path_len++] = 0;
            int n_acc = 0;
            int32_t bonus = -1;
            bool ended = false;
            bool won_b = false;

            const int32_t pred0 = eng_.batch_argmax()[0];
            if (tree_split > 0 && pred0 == cand[tree_split]) {
                won_b = true;
                const int n_b = B - tree_split;
                for (int j = 0; j < n_b; ++j) {
                    int32_t tok_acc = cand[tree_split + j];
                    n_acc++;
                    res.spec_accepted++;
                    path_idx[path_len++] = tree_split + j;
                    cached_ids_.push_back(tok_acc);
                    hist.push_back(tok_acc);
                    if (cfg_.enable_dyn_vocab && has_df2) df2_->add_dynamic_tokens(&tok_acc, 1);
                    bool d_stop = false;
                    if (!emit_token(tok_acc, d_stop)) { ended = true; break; }
                    if (res.predicted_n >= max_tokens || eng_.pos() >= max_ctx - 2) { res.finish_reason = "length"; ended = true; break; }
                    int32_t pnext = eng_.batch_argmax()[tree_split + j];
                    if (j + 1 < n_b && pnext == cand[tree_split + j + 1]) continue;
                    bonus = pnext;
                    break;
                }
            } else {
                const int n_main = (tree_split > 0) ? (tree_split - 1) : n_draft;
                for (int j = 0; j < n_main; ++j) {
                    int32_t pred = eng_.batch_argmax()[j];
                    if (pred == cand[j + 1]) {
                        n_acc++;
                        res.spec_accepted++;
                        path_idx[path_len++] = j + 1;
                        cached_ids_.push_back(pred);
                        hist.push_back(pred);
                        if (cfg_.enable_dyn_vocab && has_df2) df2_->add_dynamic_tokens(&pred, 1);
                        bool d_stop = false;
                        if (!emit_token(pred, d_stop)) { ended = true; break; }
                        if (res.predicted_n >= max_tokens || eng_.pos() >= max_ctx - 2) { res.finish_reason = "length"; ended = true; break; }
                    } else {
                        bonus = pred;
                        break;
                    }
                }
                if (!ended && bonus < 0) bonus = eng_.batch_argmax()[n_main];
            }

            eng_.commit_spec_verify_path(path_idx, path_len);
            if (has_df2) {
                if (won_b) {
                    const size_t tap_stride = eng_.batch_taps().size() / static_cast<size_t>(B);
                    std::vector<float> taps_keep(static_cast<size_t>(path_len) * tap_stride);
                    for (int k = 0; k < path_len; ++k) {
                        std::memcpy(taps_keep.data() + static_cast<size_t>(k) * tap_stride,
                                    eng_.batch_taps().data() + static_cast<size_t>(path_idx[k]) * tap_stride,
                                    tap_stride * sizeof(float));
                    }
                    pool_.begin_active();
                    df2_->update_context(taps_keep.data(), path_len, base_pos);
                    pool_.end_active();
                } else {
                    pool_.begin_active();
                    df2_->update_context(eng_.batch_taps().data(), path_len, base_pos);
                    pool_.end_active();
                }
            }
            if (use_policy) {
                if (dec.mode == LamqDraftPolicy::Mode::Df2Tree)
                    policy.observe_df2_tree(tp.probs_a, dec.n_a, tp.probs_b, dec.n_b, won_b, n_acc, vms, step_draft_ms);
                else if (dec.mode == LamqDraftPolicy::Mode::Df2Chain)
                    policy.observe_df2_chain(tp.probs_a, dec.n_a, n_acc, vms, step_draft_ms);
                else if (dec.mode == LamqDraftPolicy::Mode::Lookup)
                    policy.observe_lookup(dec.n_a, lk_mlen, n_acc, vms);
            }
            suffix_.note_accept(used_suffix ? n_acc : 0);
            if (ended) break;
            next_id = bonus;
            if (cfg_.enable_dyn_vocab && has_df2) df2_->add_dynamic_tokens(&next_id, 1);
        }

        res.gen_ms = std::chrono::duration<double, std::milli>(Clock::now() - tg0).count();
        if (fp.has_tools) {
            res.content = parse_tool_calls(raw_text, res.tool_calls, req_id);
            if (!res.tool_calls.empty()) res.finish_reason = "tool_calls";
        } else {
            res.content = raw_text;
        }
        return res;
    }

    void handle_openai_chat(int fd, const std::string & body) {
        JVal req;
        try { req = JsonParser::parse(body.data(), body.size()); }
        catch (...) { send_json(fd, 400, R"({"error":{"message":"Invalid JSON"}})"); return; }

        const bool stream = req.has("stream") ? req.at("stream").as_bool(false) : false;
        int max_tokens = 4096;
        if (req.has("max_completion_tokens")) max_tokens = req.at("max_completion_tokens").as_int(4096);
        else if (req.has("max_tokens"))       max_tokens = req.at("max_tokens").as_int(4096);
        if (max_tokens < 1) max_tokens = 1;

        std::lock_guard<std::mutex> lk(mu_);
        const int rid = ++req_counter_;
        FormattedPrompt fp = format_qwen4_prompt(req, false);

        if (stream) {
            send_str(fd,
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Connection: close\r\n\r\n");
            std::ostringstream role_ev;
            role_ev << "data: {\"id\":\"chatcmpl-lamq-" << rid << "\",\"object\":\"chat.completion.chunk\",\"model\":\""
                    << json_escape(cfg_.alias) << "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
            if (!send_str(fd, role_ev.str())) return;
        }

        auto on_delta = [&](const std::string & delta, bool is_reasoning) -> bool {
            if (!stream) return true;
            std::ostringstream ev;
            ev << "data: {\"id\":\"chatcmpl-lamq-" << rid << "\",\"object\":\"chat.completion.chunk\",\"model\":\""
               << json_escape(cfg_.alias) << "\",\"choices\":[{\"index\":0,\"delta\":{\""
               << (is_reasoning ? "reasoning_content" : "content") << "\":\"" << json_escape(delta)
               << "\"},\"finish_reason\":null}]}\n\n";
            return send_str(fd, ev.str());
        };

        GenResult r = run_generation(fp, max_tokens, rid, on_delta);
        const int pp_n = r.prompt_tokens - r.cache_n;
        const double pp_tps = (r.prompt_ms > 0.0) ? (pp_n * 1000.0 / r.prompt_ms) : 0.0;
        const double dec_tps = (r.gen_ms > 0.0) ? (r.predicted_n * 1000.0 / r.gen_ms) : 0.0;
        const size_t rss = read_status_mb("VmRSS:");
        const double dsp = eng_.htp.dsp_total_bytes / 1048576.0;
        std::printf("[http] POST /v1/chat/completions | in=%d (reuse=%d, pp=%d @ %.1f t/s) | out=%d @ %.1f t/s | spec=%d/%d | tools=%zu | finish=%s | VmRSS=%zuMB TotalPhys=%.0fMB\n",
                    r.prompt_tokens, r.cache_n, pp_n, pp_tps, r.predicted_n, dec_tps,
                    r.spec_accepted, r.spec_drafted, r.tool_calls.size(),
                    r.aborted ? "aborted" : r.finish_reason.c_str(), rss, rss + dsp);
        std::fflush(stdout);
        if (r.aborted) return;

        if (stream) {
            // Emit parsed OpenAI tool_calls chunk if any
            if (!r.tool_calls.empty()) {
                for (size_t i = 0; i < r.tool_calls.size(); ++i) {
                    const auto & tc = r.tool_calls[i];
                    std::ostringstream tev;
                    tev << "data: {\"id\":\"chatcmpl-lamq-" << rid << "\",\"object\":\"chat.completion.chunk\",\"model\":\""
                        << json_escape(cfg_.alias) << "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" << i
                        << ",\"id\":\"" << json_escape(tc.id) << "\",\"type\":\"function\",\"function\":{\"name\":\""
                        << json_escape(tc.name) << "\",\"arguments\":\"" << json_escape(tc.args_json)
                        << "\"}}]},\"finish_reason\":null}]}\n\n";
                    if (!send_str(fd, tev.str())) return;
                }
            }
            std::ostringstream fin;
            fin << "data: {\"id\":\"chatcmpl-lamq-" << rid << "\",\"object\":\"chat.completion.chunk\",\"model\":\""
                << json_escape(cfg_.alias) << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\""
                << r.finish_reason << "\"}],\"usage\":{\"prompt_tokens\":" << r.prompt_tokens
                << ",\"completion_tokens\":" << r.predicted_n << ",\"total_tokens\":" << (r.prompt_tokens + r.predicted_n)
                << ",\"prompt_tokens_details\":{\"cached_tokens\":" << r.cache_n << "}}}\n\n"
                << "data: [DONE]\n\n";
            send_str(fd, fin.str());
        } else {
            std::ostringstream resp;
            resp << "{\"id\":\"chatcmpl-lamq-" << rid << "\",\"object\":\"chat.completion\",\"model\":\""
                 << json_escape(cfg_.alias) << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":"
                 << (r.content.empty() && !r.tool_calls.empty() ? "null" : ("\"" + json_escape(r.content) + "\""));
            if (!r.reasoning.empty()) resp << ",\"reasoning_content\":\"" << json_escape(r.reasoning) << "\"";
            if (!r.tool_calls.empty()) {
                resp << ",\"tool_calls\":[";
                for (size_t i = 0; i < r.tool_calls.size(); ++i) {
                    if (i) resp << ",";
                    const auto & tc = r.tool_calls[i];
                    resp << "{\"id\":\"" << json_escape(tc.id) << "\",\"type\":\"function\",\"function\":{\"name\":\""
                         << json_escape(tc.name) << "\",\"arguments\":\"" << json_escape(tc.args_json) << "\"}}";
                }
                resp << "]";
            }
            resp << "},\"finish_reason\":\"" << r.finish_reason << "\"}],"
                 << "\"usage\":{\"prompt_tokens\":" << r.prompt_tokens << ",\"completion_tokens\":" << r.predicted_n
                 << ",\"total_tokens\":" << (r.prompt_tokens + r.predicted_n)
                 << ",\"prompt_tokens_details\":{\"cached_tokens\":" << r.cache_n << "}}}";
            send_json(fd, 200, resp.str());
        }
    }

    void handle_anthropic_messages(int fd, const std::string & body) {
        JVal req;
        try { req = JsonParser::parse(body.data(), body.size()); }
        catch (...) { send_json(fd, 400, R"({"type":"error","error":{"type":"invalid_request_error","message":"Invalid JSON"}})"); return; }

        const bool stream = req.has("stream") ? req.at("stream").as_bool(false) : false;
        int max_tokens = req.has("max_tokens") ? req.at("max_tokens").as_int(4096) : 4096;
        if (max_tokens < 1) max_tokens = 1;

        std::lock_guard<std::mutex> lk(mu_);
        const int rid = ++req_counter_;
        FormattedPrompt fp = format_qwen4_prompt(req, true);

        bool text_block_open = false;
        int block_idx = 0;
        if (stream) {
            send_str(fd,
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Connection: close\r\n\r\n");
            std::ostringstream ms;
            ms << "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_lamq_" << rid
               << "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" << json_escape(cfg_.alias)
               << "\",\"content\":[],\"stop_reason\":null,\"usage\":{\"input_tokens\":0,\"output_tokens\":0}}}\n\n";
            if (!send_str(fd, ms.str())) return;
        }

        auto on_delta = [&](const std::string & delta, bool is_reasoning) -> bool {
            if (!stream || is_reasoning) return true;
            if (!text_block_open) {
                std::ostringstream bs;
                bs << "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" << block_idx
                   << ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n";
                if (!send_str(fd, bs.str())) return false;
                text_block_open = true;
            }
            std::ostringstream bd;
            bd << "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" << block_idx
               << ",\"delta\":{\"type\":\"text_delta\",\"text\":\"" << json_escape(delta) << "\"}}\n\n";
            return send_str(fd, bd.str());
        };

        GenResult r = run_generation(fp, max_tokens, rid, on_delta);
        const int pp_n = r.prompt_tokens - r.cache_n;
        const double pp_tps = (r.prompt_ms > 0.0) ? (pp_n * 1000.0 / r.prompt_ms) : 0.0;
        const double dec_tps = (r.gen_ms > 0.0) ? (r.predicted_n * 1000.0 / r.gen_ms) : 0.0;
        const size_t rss = read_status_mb("VmRSS:");
        const double dsp = eng_.htp.dsp_total_bytes / 1048576.0;
        std::printf("[http] POST /v1/messages | in=%d (reuse=%d, pp=%d @ %.1f t/s) | out=%d @ %.1f t/s | spec=%d/%d | tools=%zu | finish=%s | VmRSS=%zuMB TotalPhys=%.0fMB\n",
                    r.prompt_tokens, r.cache_n, pp_n, pp_tps, r.predicted_n, dec_tps,
                    r.spec_accepted, r.spec_drafted, r.tool_calls.size(),
                    r.aborted ? "aborted" : r.finish_reason.c_str(), rss, rss + dsp);
        std::fflush(stdout);
        if (r.aborted) return;

        const char * stop_reason = (r.finish_reason == "tool_calls") ? "tool_use"
                                 : (r.finish_reason == "length" ? "max_tokens" : "end_turn");
        if (stream) {
            if (text_block_open) {
                std::ostringstream be;
                be << "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" << block_idx++ << "}\n\n";
                send_str(fd, be.str());
            }
            for (const auto & tc : r.tool_calls) {
                std::ostringstream ts;
                ts << "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" << block_idx
                   << ",\"content_block\":{\"type\":\"tool_use\",\"id\":\"" << json_escape(tc.id)
                   << "\",\"name\":\"" << json_escape(tc.name) << "\",\"input\":{}}}\n\n"
                   << "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" << block_idx
                   << ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"" << json_escape(tc.args_json) << "\"}}\n\n"
                   << "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" << block_idx++ << "}\n\n";
                send_str(fd, ts.str());
            }
            std::ostringstream md;
            md << "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"" << stop_reason
               << "\"},\"usage\":{\"output_tokens\":" << r.predicted_n << "}}\n\n"
               << "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
            send_str(fd, md.str());
        } else {
            std::ostringstream resp;
            resp << "{\"id\":\"msg_lamq_" << rid << "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\""
                 << json_escape(cfg_.alias) << "\",\"content\":[";
            bool first = true;
            if (!r.content.empty()) {
                resp << "{\"type\":\"text\",\"text\":\"" << json_escape(r.content) << "\"}";
                first = false;
            }
            for (const auto & tc : r.tool_calls) {
                if (!first) resp << ",";
                first = false;
                resp << "{\"type\":\"tool_use\",\"id\":\"" << json_escape(tc.id) << "\",\"name\":\""
                     << json_escape(tc.name) << "\",\"input\":" << tc.args_json << "}";
            }
            resp << "],\"stop_reason\":\"" << stop_reason << "\",\"usage\":{\"input_tokens\":" << r.prompt_tokens
                 << ",\"cache_read_input_tokens\":" << r.cache_n << ",\"output_tokens\":" << r.predicted_n << "}}";
            send_json(fd, 200, resp.str());
        }
    }

public:
    LamqHttpServer(Qwen4LamqEngine & eng, qc::BpeTokenizer & tok, qc::ThreadPool & pool,
                   qc::Qwen4Dflash2Drafter * df2, Config cfg)
        : eng_(eng), tok_(tok), pool_(pool), df2_(df2), cfg_(std::move(cfg)) {}

    int run() {
        ::signal(SIGPIPE, SIG_IGN);
        int srv = ::socket(AF_INET, SOCK_STREAM, 0);
        if (srv < 0) { std::perror("socket"); return 1; }
        int one = 1;
        ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(cfg_.port));
        if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) <= 0) {
            addr.sin_addr.s_addr = INADDR_ANY;
        }
        if (::bind(srv, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
            std::perror("bind"); ::close(srv); return 1;
        }
        if (::listen(srv, 16) < 0) {
            std::perror("listen"); ::close(srv); return 1;
        }
        std::printf("[lamq-http] Listening on http://%s:%d (alias=%s ctx=%d sys_ckpt=%d policy=%d tree=%d idle_unload=%ds)\n",
                    cfg_.host.c_str(), cfg_.port, cfg_.alias.c_str(), eng_.opt.max_ctx,
                    cfg_.enable_sys_ckpt ? 1 : 0, cfg_.enable_policy ? 1 : 0, cfg_.enable_tree ? 1 : 0,
                    cfg_.idle_unload_sec);
        std::fflush(stdout);

        auto now_s = []() {
            struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
            return ts.tv_sec + ts.tv_nsec * 1e-9;
        };
        double last_active_s = now_s();

        auto enter_standby = [&]() {
            if (!eng_.is_loaded()) return;
            double t0 = now_s();
            sys_ckpt_ = Qwen4LamqEngine::StateCheckpoint{};
            has_sys_ckpt_ = false;
            turn_ckpt_ = Qwen4LamqEngine::StateCheckpoint{};
            has_turn_ckpt_ = false;
            cached_ids_.clear();
            cached_ids_.shrink_to_fit();
            suffix_.reset();
            eng_.unload_to_standby();
            if (cfg_.on_standby_unload) cfg_.on_standby_unload();
            size_t rss = read_status_mb("VmRSS:");
            std::printf("[lamq-http] Idle standby after %ds (freed in %.0fms) | VmRSS=%zuMB DSP=0MB\n",
                        cfg_.idle_unload_sec, (now_s() - t0) * 1000.0, rss);
            std::fflush(stdout);
        };

        auto ensure_awake = [&]() -> bool {
            if (eng_.is_loaded()) return true;
            double t0 = now_s();
            std::printf("[lamq-http] Waking engine from idle standby...\n");
            std::fflush(stdout);
            if (!eng_.ensure_loaded()) return false;
            if (cfg_.on_standby_reload) cfg_.on_standby_reload();
            size_t rss = read_status_mb("VmRSS:");
            double dsp = eng_.htp.dsp_total_bytes / 1048576.0;
            std::printf("[lamq-http] Awake in %.2fs | VmRSS=%zuMB DSP=%.0fMB TotalPhys=%.0fMB\n",
                        now_s() - t0, rss, dsp, rss + dsp);
            std::fflush(stdout);
            return true;
        };

        while (true) {
            if (cfg_.idle_unload_sec > 0 && eng_.is_loaded()) {
                struct pollfd pfd{};
                pfd.fd = srv;
                pfd.events = POLLIN;
                int pr = ::poll(&pfd, 1, 5000);
                if (pr == 0) {
                    if ((now_s() - last_active_s) >= static_cast<double>(cfg_.idle_unload_sec)) {
                        enter_standby();
                    }
                    continue;
                }
                if (pr < 0) continue;
            }
            sockaddr_in cli{};
            socklen_t clen = sizeof(cli);
            int fd = ::accept(srv, reinterpret_cast<sockaddr *>(&cli), &clen);
            if (fd < 0) continue;
            int nd = 1;
            ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof(nd));

            std::string method, path, body;
            if (read_http_request(fd, method, path, body)) {
                if (method == "OPTIONS") {
                    send_json(fd, 200, "{}");
                } else if (method == "GET" && (path == "/health" || path == "/v1/health")) {
                    std::ostringstream h;
                    h << "{\"status\":\"ok\",\"loaded\":" << (eng_.is_loaded() ? "true" : "false")
                      << ",\"idle_unload_sec\":" << cfg_.idle_unload_sec
                      << ",\"model\":\"" << json_escape(cfg_.alias)
                      << "\",\"ctx\":" << eng_.opt.max_ctx << ",\"pos\":" << eng_.pos() << "}";
                    send_json(fd, 200, h.str());
                } else if (method == "GET" && (path == "/v1/models" || path == "/models")) {
                    std::ostringstream m;
                    m << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(cfg_.alias)
                      << "\",\"object\":\"model\",\"owned_by\":\"snapmoe-lamq\"}]}";
                    send_json(fd, 200, m.str());
                } else if (method == "POST" && path == "/v1/messages/count_tokens") {
                    int n_tok = 0;
                    try {
                        JVal req = JsonParser::parse(body.data(), body.size());
                        FormattedPrompt fp = format_qwen4_prompt(req, true);
                        n_tok = static_cast<int>(tok_.encode(fp.full_prompt).size());
                    } catch (...) {}
                    send_json(fd, 200, "{\"input_tokens\":" + std::to_string(n_tok) + "}");
                } else if (method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")) {
                    if (!ensure_awake()) send_json(fd, 503, R"({"error":{"message":"Engine reload failed"}})");
                    else { handle_openai_chat(fd, body); last_active_s = now_s(); }
                } else if (method == "POST" && (path == "/v1/messages" || path == "/messages")) {
                    if (!ensure_awake()) send_json(fd, 503, R"({"error":{"message":"Engine reload failed"}})");
                    else { handle_anthropic_messages(fd, body); last_active_s = now_s(); }
                } else {
                    send_json(fd, 404, R"({"error":{"message":"Not found"}})");
                }
            }
            ::close(fd);
        }
        ::close(srv);
        return 0;
    }
};

} // namespace lamq
