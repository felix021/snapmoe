#pragma once
// ============================================================================
// MC5 Minimal Zero-Dependency OpenAI + Anthropic Compatible HTTP/1.1 Server
//
// Supported endpoints (ready for Claude Code & Pi Agent):
//   GET  /health
//   GET  /v1/models
//   POST /v1/chat/completions       (OpenAI streaming & non-streaming + tools)
//   POST /v1/messages               (Anthropic streaming & non-streaming + tools)
//   POST /v1/messages/count_tokens  (Anthropic token counting for Claude Code)
//
// Features:
//   - Native MiniCPM5 chat template + XML <function>/<param> tool-call parser
//   - Live UTF-8-safe token streaming with <think> & <function> state machine
//   - Automatic KV-cache prefix reuse across multi-turn agentic sessions
//   - Greedy & temperature/top-p/top-k sampling + custom stop sequences
// ============================================================================

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <csignal>
#include <ctime>
#include <string>
#include <vector>
#include <map>
#include <algorithm>
#include <functional>
#include <unistd.h>
#include <poll.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>

namespace mc5_json {

struct Value {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    double n = 0.0;
    std::string s;
    std::vector<Value> a;
    std::vector<std::pair<std::string, Value>> o;

    static Value make_null() { return Value{}; }
    static Value make_bool(bool v) { Value r; r.type = BOOL; r.b = v; return r; }
    static Value make_num(double v) { Value r; r.type = NUM; r.n = v; return r; }
    static Value make_str(const std::string &v) { Value r; r.type = STR; r.s = v; return r; }
    static Value make_arr() { Value r; r.type = ARR; return r; }
    static Value make_obj() { Value r; r.type = OBJ; return r; }

    bool is_null() const { return type == NUL; }
    bool is_bool() const { return type == BOOL; }
    bool is_num()  const { return type == NUM; }
    bool is_str()  const { return type == STR; }
    bool is_arr()  const { return type == ARR; }
    bool is_obj()  const { return type == OBJ; }

    const Value *get(const std::string &k) const {
        if (type != OBJ) return nullptr;
        for (const auto &kv : o) if (kv.first == k) return &kv.second;
        return nullptr;
    }
    std::string get_str(const std::string &k, const std::string &def = "") const {
        const Value *v = get(k); return (v && v->type == STR) ? v->s : def;
    }
    double get_num(const std::string &k, double def = 0.0) const {
        const Value *v = get(k); return (v && v->type == NUM) ? v->n : def;
    }
    bool get_bool(const std::string &k, bool def = false) const {
        const Value *v = get(k); return (v && v->type == BOOL) ? v->b : def;
    }
    void set(const std::string &k, Value v) {
        type = OBJ;
        for (auto &kv : o) if (kv.first == k) { kv.second = std::move(v); return; }
        o.push_back({k, std::move(v)});
    }
    void push(Value v) { type = ARR; a.push_back(std::move(v)); }
};

static inline std::string escape_str(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 8);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8]; snprintf(buf, sizeof(buf), "\\u%04x", c); out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    out.push_back('"');
    return out;
}

static inline std::string dump(const Value &v) {
    switch (v.type) {
        case Value::NUL:  return "null";
        case Value::BOOL: return v.b ? "true" : "false";
        case Value::NUM: {
            char buf[64];
            if (std::isfinite(v.n) && std::floor(v.n) == v.n && std::fabs(v.n) < 1e15)
                snprintf(buf, sizeof(buf), "%lld", (long long)v.n);
            else if (std::isfinite(v.n))
                snprintf(buf, sizeof(buf), "%.10g", v.n);
            else
                return "null";
            return buf;
        }
        case Value::STR: return escape_str(v.s);
        case Value::ARR: {
            std::string out = "[";
            for (size_t i = 0; i < v.a.size(); i++) {
                if (i) out.push_back(',');
                out += dump(v.a[i]);
            }
            out.push_back(']');
            return out;
        }
        case Value::OBJ: {
            std::string out = "{";
            for (size_t i = 0; i < v.o.size(); i++) {
                if (i) out.push_back(',');
                out += escape_str(v.o[i].first);
                out.push_back(':');
                out += dump(v.o[i].second);
            }
            out.push_back('}');
            return out;
        }
    }
    return "null";
}

struct Parser {
    const char *p, *end;
    void skip_ws() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++; }

    static void append_utf8(std::string &out, uint32_t cp) {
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

    uint32_t parse_hex4(bool &ok) {
        if (end - p < 4) { ok = false; return 0; }
        uint32_t v = 0;
        for (int i = 0; i < 4; i++) {
            char c = *p++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(10 + c - 'A');
            else { ok = false; return 0; }
        }
        return v;
    }

    bool parse_str(std::string &out) {
        if (p >= end || *p != '"') return false;
        p++;
        out.clear();
        while (p < end) {
            char c = *p++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= end) return false;
                char e = *p++;
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        bool ok = true;
                        uint32_t u1 = parse_hex4(ok);
                        if (!ok) return false;
                        if (u1 >= 0xD800 && u1 <= 0xDBFF && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                            p += 2;
                            uint32_t u2 = parse_hex4(ok);
                            if (!ok) return false;
                            if (u2 >= 0xDC00 && u2 <= 0xDFFF)
                                u1 = 0x10000 + (((u1 - 0xD800) << 10) | (u2 - 0xDC00));
                        }
                        append_utf8(out, u1);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_val(Value &v, int depth = 0) {
        if (depth > 64) return false;
        skip_ws();
        if (p >= end) return false;
        char c = *p;
        if (c == '"') { v.type = Value::STR; return parse_str(v.s); }
        if (c == '{') {
            p++; v = Value::make_obj();
            skip_ws();
            if (p < end && *p == '}') { p++; return true; }
            while (p < end) {
                skip_ws();
                std::string key;
                if (!parse_str(key)) return false;
                skip_ws();
                if (p >= end || *p != ':') return false;
                p++;
                Value val;
                if (!parse_val(val, depth + 1)) return false;
                v.o.push_back({std::move(key), std::move(val)});
                skip_ws();
                if (p < end && *p == ',') { p++; continue; }
                if (p < end && *p == '}') { p++; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            p++; v = Value::make_arr();
            skip_ws();
            if (p < end && *p == ']') { p++; return true; }
            while (p < end) {
                Value item;
                if (!parse_val(item, depth + 1)) return false;
                v.a.push_back(std::move(item));
                skip_ws();
                if (p < end && *p == ',') { p++; continue; }
                if (p < end && *p == ']') { p++; return true; }
                return false;
            }
            return false;
        }
        if (c == 't' && end - p >= 4 && memcmp(p, "true", 4) == 0)  { p += 4; v = Value::make_bool(true);  return true; }
        if (c == 'f' && end - p >= 5 && memcmp(p, "false", 5) == 0) { p += 5; v = Value::make_bool(false); return true; }
        if (c == 'n' && end - p >= 4 && memcmp(p, "null", 4) == 0)  { p += 4; v = Value::make_null();      return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            char *ep = nullptr;
            std::string tmp(p, std::min<size_t>(64, (size_t)(end - p)));
            double num = strtod(tmp.c_str(), &ep);
            if (ep == tmp.c_str()) return false;
            p += (ep - tmp.c_str());
            v = Value::make_num(num);
            return true;
        }
        return false;
    }
};

static inline bool parse(const std::string &s, Value &out) {
    Parser pr{s.data(), s.data() + s.size()};
    if (!pr.parse_val(out)) return false;
    pr.skip_ws();
    return pr.p == pr.end;
}

} // namespace mc5_json

// ============================================================================
// MiniCPM5 Tool-Call XML Formatters & Parsers + Sampling + HTTP Server
// ============================================================================
namespace mc5_srv {

using mc5_json::Value;

struct ParsedToolCall {
    std::string id;
    std::string name;
    Value arguments; // JSON object
};

struct ParsedOutput {
    std::string thinking;
    std::string text;
    std::vector<ParsedToolCall> tool_calls;
};

static inline std::string format_tool_xml(const std::string &name, const Value &args) {
    std::string out = "<function name=\"" + name + "\">";
    if (args.is_obj()) {
        for (const auto &kv : args.o) {
            out += "<param name=\"" + kv.first + "\">";
            std::string pv = kv.second.is_str() ? kv.second.s : mc5_json::dump(kv.second);
            if (pv.find('<') != std::string::npos || pv.find('&') != std::string::npos || pv.find('\n') != std::string::npos)
                out += "<![CDATA[" + pv + "]]>";
            else
                out += pv;
            out += "</param>";
        }
    }
    out += "</function>";
    return out;
}

static inline std::string trim_ws(const std::string &s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) a++;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) b--;
    return s.substr(a, b - a);
}

static inline std::string extract_text_content(const Value *cv) {
    if (!cv) return "";
    if (cv->is_str()) return cv->s;
    if (cv->is_arr()) {
        std::string out;
        for (const auto &blk : cv->a) {
            if (blk.is_str()) out += blk.s;
            else if (blk.is_obj()) {
                std::string ty = blk.get_str("type");
                if (ty == "text" || ty.empty()) {
                    if (!out.empty()) out.push_back('\n');
                    out += blk.get_str("text");
                }
            }
        }
        return out;
    }
    return "";
}

static inline std::string build_tool_defs_block(const std::vector<Value> &tools_openai) {
    if (tools_openai.empty()) return "";
    std::string td = "# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";
    for (const auto &t : tools_openai) {
        td += "\n" + mc5_json::dump(t);
    }
    td += "\n</tools>\n\nTool usage guidelines:\n"
          "- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n"
          "- When calling a function, return an XML object within <function ... </function> using:\n"
          "<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n"
          "- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>";
    return td;
}

static inline bool is_volatile_sys_line(const std::string &line) {
    return line.find("Current time:") != std::string::npos ||
           line.find("current local time is:") != std::string::npos ||
           line.find("Today's date is") != std::string::npos ||
           line.find("currentDate") != std::string::npos;
}

static inline bool is_volatile_sys_block(const std::string &s) {
    return s.find("<system-reminder>") != std::string::npos ||
           s.find("gitStatus") != std::string::npos ||
           s.find("Current time:") != std::string::npos ||
           s.find("current local time is:") != std::string::npos ||
           s.find("Today's date is") != std::string::npos ||
           s.find("currentDate") != std::string::npos;
}

// Strip rotating billing headers (e.g. Claude Code's `x-anthropic-billing-header: ... cch=XXXXX;`)
// and optionally split volatile per-turn lines into `deferred_out` so the static KV prefix stays 100% intact!
static inline std::string normalize_sys_text(const std::string &in, std::string &deferred_out, bool allow_defer) {
    std::string out;
    size_t pos = 0;
    while (pos < in.size()) {
        size_t nl = in.find('\n', pos);
        size_t end = (nl == std::string::npos) ? in.size() : nl;
        std::string line = in.substr(pos, end - pos);
        std::string tline = trim_ws(line);
        // Drop Claude Code billing header completely (local engine never needs billing hash!)
        if (tline.rfind("x-anthropic-billing-header:", 0) == 0) {
            pos = (nl == std::string::npos) ? in.size() : nl + 1;
            continue;
        }
        if (allow_defer && is_volatile_sys_line(tline)) {
            if (!deferred_out.empty()) deferred_out.push_back('\n');
            deferred_out += line;
            pos = (nl == std::string::npos) ? in.size() : nl + 1;
            continue;
        }
        if (!out.empty()) out.push_back('\n');
        out += line;
        pos = (nl == std::string::npos) ? in.size() : nl + 1;
    }
    return trim_ws(out);
}

// Convert OpenAI or Anthropic request JSON into native MiniCPM5 prompt string
// Static-first layout maximizes KV prefix reuse across Claude Code / Pi Agent turns:
//   1. Deterministically sorted <tools> first (15K-20K static tokens)
//   2. Static system blocks (billing headers stripped; Anthropic cache_control blocks prioritized)
//   3. Conversation history messages[0..N-2]
//   4. Volatile/dynamic system reminders deferred to the latest user turn so 0..N-2 stays bit-for-bit cached!
static inline std::string build_minicpm5_prompt(const Value &req, bool is_anthropic, bool default_thinking) {
    bool enable_thinking = default_thinking;
    if (const Value *th = req.get("thinking")) {
        if (th->is_obj() && th->get_str("type") == "enabled") enable_thinking = true;
        else if (th->is_obj() && th->get_str("type") == "disabled") enable_thinking = false;
    }
    if (const Value *et = req.get("enable_thinking")) {
        if (et->is_bool()) enable_thinking = et->b;
    }

    // 1. Collect tools in OpenAI format and sort deterministically by function name
    std::vector<Value> tools_openai;
    if (const Value *tv = req.get("tools"); tv && tv->is_arr()) {
        for (const auto &t : tv->a) {
            if (!t.is_obj()) continue;
            if (is_anthropic || !t.get("function")) {
                Value fn = Value::make_obj();
                fn.set("name", Value::make_str(t.get_str("name")));
                if (t.get("description")) fn.set("description", Value::make_str(t.get_str("description")));
                if (const Value *is = t.get("input_schema")) fn.set("parameters", *is);
                else if (const Value *ps = t.get("parameters")) fn.set("parameters", *ps);
                Value wrap = Value::make_obj();
                wrap.set("type", Value::make_str("function"));
                wrap.set("function", std::move(fn));
                tools_openai.push_back(std::move(wrap));
            } else {
                tools_openai.push_back(t);
            }
        }
    }
    std::stable_sort(tools_openai.begin(), tools_openai.end(), [](const Value &a, const Value &b) {
        const Value *fa = a.get("function"), *fb = b.get("function");
        return (fa ? fa->get_str("name") : "") < (fb ? fb->get_str("name") : "");
    });
    std::string tool_defs = build_tool_defs_block(tools_openai);

    const Value *msgs = req.get("messages");
    int last_user_idx = -1;
    if (msgs && msgs->is_arr()) {
        for (int i = (int)msgs->a.size() - 1; i >= 0; i--) {
            if (msgs->a[i].get_str("role") == "user") { last_user_idx = i; break; }
        }
    }
    bool can_defer = (last_user_idx >= 0);

    // 2. Collect system prompt with billing-header stripping & cache_control-aware static/dynamic split
    std::string static_sys, deferred_sys;
    if (is_anthropic) {
        const Value *sv = req.get("system");
        if (sv && sv->is_arr()) {
            bool any_cached = false;
            for (const auto &b : sv->a) if (b.is_obj() && b.get("cache_control")) { any_cached = true; break; }
            for (const auto &b : sv->a) {
                std::string raw = b.is_str() ? b.s : (b.is_obj() ? b.get_str("text") : "");
                if (raw.empty()) continue;
                bool has_cc = (b.is_obj() && b.get("cache_control") != nullptr);
                std::string cleaned = normalize_sys_text(raw, deferred_sys, can_defer);
                if (cleaned.empty()) continue;
                // Defer uncached volatile blocks when static cached blocks exist (keeps 20K+ prefix + history cached!)
                if (can_defer && !has_cc && (any_cached || is_volatile_sys_block(cleaned))) {
                    if (!deferred_sys.empty()) deferred_sys += "\n\n";
                    deferred_sys += cleaned;
                } else {
                    if (!static_sys.empty()) static_sys += "\n\n";
                    static_sys += cleaned;
                }
            }
        } else if (sv) {
            static_sys = normalize_sys_text(extract_text_content(sv), deferred_sys, can_defer);
        }
    }
    size_t start_idx = 0;
    if (!is_anthropic && msgs && msgs->is_arr() && !msgs->a.empty()) {
        std::string r0 = msgs->a[0].get_str("role");
        if (r0 == "system" || r0 == "developer") {
            static_sys = normalize_sys_text(extract_text_content(msgs->a[0].get("content")), deferred_sys, can_defer);
            start_idx = 1;
        }
    }

    // Static-first <system>: sorted tool_defs FIRST, then static_sys!
    std::string prompt;
    if (!tool_defs.empty() || !static_sys.empty()) {
        prompt += "<|im_start|>system\n";
        if (!tool_defs.empty() && !static_sys.empty()) prompt += tool_defs + "\n\n" + static_sys;
        else if (!tool_defs.empty()) prompt += tool_defs;
        else prompt += static_sys;
        if (!can_defer && !deferred_sys.empty()) prompt += "\n\n" + deferred_sys;
        prompt += "<|im_end|>\n";
    }

    // 3. Emit messages (attach deferred dynamic system context to the latest user turn!)
    if (msgs && msgs->is_arr()) {
        for (size_t i = start_idx; i < msgs->a.size(); i++) {
            const Value &m = msgs->a[i];
            std::string role = m.get_str("role");
            const Value *cv = m.get("content");

            if (role == "system" || role == "developer") {
                std::string s_extra;
                std::string s_clean = normalize_sys_text(extract_text_content(cv), s_extra, false);
                if (!s_clean.empty()) prompt += "<|im_start|>system\n" + s_clean + "<|im_end|>\n";
            } else if (role == "user") {
                std::string body;
                if (cv && cv->is_arr()) {
                    for (const auto &blk : cv->a) {
                        if (blk.is_str()) { body += blk.s; continue; }
                        if (!blk.is_obj()) continue;
                        std::string ty = blk.get_str("type");
                        if (ty == "tool_result") {
                            std::string tr = extract_text_content(blk.get("content"));
                            if (!body.empty() && body.back() != '\n') body.push_back('\n');
                            body += "<tool_response>\n" + tr + "\n</tool_response>";
                        } else if (ty == "text") {
                            if (!body.empty() && body.back() != '\n') body.push_back('\n');
                            body += blk.get_str("text");
                        }
                    }
                } else {
                    body = extract_text_content(cv);
                }
                if ((int)i == last_user_idx && !deferred_sys.empty()) {
                    if (!body.empty() && body.back() != '\n') body.push_back('\n');
                    body += "<system-reminder>\n" + deferred_sys + "\n</system-reminder>";
                }
                prompt += "<|im_start|>user\n" + body + "<|im_end|>\n";
            } else if (role == "tool") {
                // OpenAI tool role: wrap consecutive tool messages in <|im_start|>user ... <|im_end|>
                bool prev_tool = (i > start_idx && msgs->a[i - 1].get_str("role") == "tool");
                bool next_tool = (i + 1 < msgs->a.size() && msgs->a[i + 1].get_str("role") == "tool");
                if (!prev_tool) prompt += "<|im_start|>user";
                prompt += "\n<tool_response>\n" + extract_text_content(cv) + "\n</tool_response>";
                if (!next_tool) prompt += "<|im_end|>\n";
            } else if (role == "assistant") {
                std::string reasoning = m.get_str("reasoning_content");
                std::string text;
                std::string txml;
                if (cv && cv->is_arr()) {
                    for (const auto &blk : cv->a) {
                        if (!blk.is_obj()) continue;
                        std::string ty = blk.get_str("type");
                        if (ty == "thinking") reasoning += blk.get_str("thinking");
                        else if (ty == "text") text += blk.get_str("text");
                        else if (ty == "tool_use") {
                            if (!txml.empty()) txml.push_back('\n');
                            const Value *inp = blk.get("input");
                            txml += format_tool_xml(blk.get_str("name"), inp ? *inp : Value::make_obj());
                        }
                    }
                } else {
                    text = extract_text_content(cv);
                }
                if (const Value *tcs = m.get("tool_calls"); tcs && tcs->is_arr()) {
                    for (const auto &tc : tcs->a) {
                        const Value *fn = tc.get("function") ? tc.get("function") : &tc;
                        std::string fname = fn->get_str("name");
                        Value args = Value::make_obj();
                        if (const Value *av = fn->get("arguments")) {
                            if (av->is_str()) mc5_json::parse(av->s, args);
                            else if (av->is_obj()) args = *av;
                        }
                        if (!txml.empty()) txml.push_back('\n');
                        txml += format_tool_xml(fname, args);
                    }
                }
                prompt += "<|im_start|>assistant\n<think>\n" + reasoning + "\n</think>\n\n";
                prompt += text;
                if (!txml.empty()) {
                    if (!text.empty() && text.back() != '\n') prompt.push_back('\n');
                    prompt += txml;
                }
                prompt += "<|im_end|>\n";
            }
        }
    }

    // Check if the final user message is a tool_result / role=="tool"
    bool last_is_tool_res = false;
    if (msgs && msgs->is_arr() && !msgs->a.empty()) {
        const Value &lm = msgs->a.back();
        if (lm.get_str("role") == "tool") last_is_tool_res = true;
        else if (const Value *cv = lm.get("content"); cv && cv->is_arr()) {
            for (const auto &blk : cv->a) if (blk.is_obj() && blk.get_str("type") == "tool_result") last_is_tool_res = true;
        }
    }
    prompt += "<|im_start|>assistant\n";
    bool explicit_think_off = false;
    if (const Value *th = req.get("thinking")) {
        if (th->is_obj() && th->get_str("type") == "disabled") explicit_think_off = true;
    }
    if (const Value *et = req.get("enable_thinking")) {
        if (et->is_bool() && !et->b) explicit_think_off = true;
    }
    if (enable_thinking) prompt += "<think>\n";
    else if (last_is_tool_res && !explicit_think_off) prompt += "<think>\n";
    else                 prompt += "<think>\n\n</think>\n\n";
    return prompt;
}

// Parse MiniCPM5 raw generated text -> (thinking, text, tool_calls)
static inline ParsedOutput parse_model_output(const std::string &raw, bool started_in_think) {
    ParsedOutput out;
    std::string s = raw;
    if (started_in_think) {
        size_t end_th = s.find("</think>");
        if (end_th != std::string::npos) {
            out.thinking = trim_ws(s.substr(0, end_th));
            s = s.substr(end_th + 8);
            while (!s.empty() && (s[0] == '\n' || s[0] == '\r')) s.erase(s.begin());
        } else {
            out.thinking = trim_ws(s);
            return out;
        }
    } else {
        size_t st = s.find("<think>");
        size_t en = s.find("</think>");
        if (st != std::string::npos && en != std::string::npos && en > st) {
            out.thinking = trim_ws(s.substr(st + 7, en - st - 7));
            s = s.substr(0, st) + s.substr(en + 8);
        } else if (st != std::string::npos) {
            out.thinking = trim_ws(s.substr(st + 7));
            s = s.substr(0, st);
        }
    }

    // Extract all <function name="...">...</function> blocks
    size_t pos = 0;
    int tc_idx = 0;
    while (pos < s.size()) {
        size_t fstart = s.find("<function", pos);
        if (fstart == std::string::npos) {
            out.text += s.substr(pos);
            break;
        }
        out.text += s.substr(pos, fstart - pos);
        size_t tag_end = s.find('>', fstart);
        size_t fend = s.find("</function>", fstart);
        if (tag_end == std::string::npos || fend == std::string::npos) {
            out.text += s.substr(fstart);
            break;
        }
        std::string header = s.substr(fstart, tag_end - fstart);
        std::string fname;
        size_t np = header.find("name=\"");
        if (np != std::string::npos) {
            size_t ne = header.find('"', np + 6);
            if (ne != std::string::npos) fname = header.substr(np + 6, ne - (np + 6));
        }
        std::string body = s.substr(tag_end + 1, fend - (tag_end + 1));
        Value args = Value::make_obj();
        size_t ppos = 0;
        while (ppos < body.size()) {
            size_t ps = body.find("<param", ppos);
            if (ps == std::string::npos) break;
            size_t pte = body.find('>', ps);
            size_t pe = body.find("</param>", ps);
            if (pte == std::string::npos || pe == std::string::npos) break;
            std::string phdr = body.substr(ps, pte - ps);
            std::string pname;
            size_t pnp = phdr.find("name=\"");
            if (pnp != std::string::npos) {
                size_t pne = phdr.find('"', pnp + 6);
                if (pne != std::string::npos) pname = phdr.substr(pnp + 6, pne - (pnp + 6));
            }
            std::string pval = body.substr(pte + 1, pe - (pte + 1));
            if (pval.size() >= 12 && pval.compare(0, 9, "<![CDATA[") == 0 && pval.compare(pval.size() - 3, 3, "]]>") == 0) {
                pval = pval.substr(9, pval.size() - 12);
                args.set(pname, Value::make_str(pval));
            } else {
                // Coerce JSON object/array/bool/number if cleanly structured, else string
                Value parsed;
                std::string tv = trim_ws(pval);
                if (!tv.empty() && (tv[0] == '{' || tv[0] == '[' || tv == "true" || tv == "false" || tv == "null") && mc5_json::parse(tv, parsed))
                    args.set(pname, std::move(parsed));
                else
                    args.set(pname, Value::make_str(pval));
            }
            ppos = pe + 8;
        }
        char idbuf[64];
        snprintf(idbuf, sizeof(idbuf), "call_mc5_%u_%d", (unsigned)(time(nullptr) & 0xFFFFF), tc_idx++);
        out.tool_calls.push_back({idbuf, fname, std::move(args)});
        pos = fend + 11;
    }
    out.text = trim_ws(out.text);
    return out;
}

// Check how many bytes at the end of `s` form an incomplete UTF-8 sequence (0..3)
static inline size_t utf8_valid_prefix(const std::string &s) {
    size_t n = s.size();
    if (n == 0) return 0;
    size_t check = std::min<size_t>(4, n);
    for (size_t back = 1; back <= check; back++) {
        unsigned char c = (unsigned char)s[n - back];
        if ((c & 0x80) == 0) return n; // ASCII
        if ((c & 0xC0) == 0xC0) {      // Leading byte
            size_t need = ((c & 0xE0) == 0xC0) ? 2 : (((c & 0xF0) == 0xE0) ? 3 : 4);
            return (back >= need) ? n : (n - back);
        }
    }
    return n;
}

static inline bool send_all(int fd, const char *data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = send(fd, data + off, len - off, MSG_NOSIGNAL);
        if (w <= 0) return false;
        off += (size_t)w;
    }
    return true;
}

static inline bool send_str(int fd, const std::string &s) { return send_all(fd, s.data(), s.size()); }

static inline void send_http_json(int fd, int code, const char *status, const std::string &body) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n", code, status, body.size());
    send_all(fd, hdr, (size_t)n);
    send_str(fd, body);
}

static inline void send_sse_headers(int fd) {
    const char *hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: *\r\n"
        "Connection: close\r\n\r\n";
    send_all(fd, hdr, strlen(hdr));
}

struct HttpRequest {
    std::string method, path, body;
    std::map<std::string, std::string> headers;
};

static inline bool read_http_request(int fd, HttpRequest &req) {
    std::string buf;
    char tmp[8192];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        ssize_t r = recv(fd, tmp, sizeof(tmp), 0);
        if (r <= 0) return false;
        buf.append(tmp, (size_t)r);
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > 65536 && hdr_end == std::string::npos) return false;
    }
    std::string hstr = buf.substr(0, hdr_end);
    size_t line_end = hstr.find("\r\n");
    std::string rline = (line_end == std::string::npos) ? hstr : hstr.substr(0, line_end);
    size_t sp1 = rline.find(' '), sp2 = (sp1 == std::string::npos) ? std::string::npos : rline.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    req.method = rline.substr(0, sp1);
    req.path = rline.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path = req.path.substr(0, qpos);

    size_t pos = (line_end == std::string::npos) ? hstr.size() : line_end + 2;
    size_t content_len = 0;
    bool chunked = false;
    while (pos < hstr.size()) {
        size_t ne = hstr.find("\r\n", pos);
        if (ne == std::string::npos) ne = hstr.size();
        std::string line = hstr.substr(pos, ne - pos);
        size_t col = line.find(':');
        if (col != std::string::npos) {
            std::string k = line.substr(0, col);
            for (char &c : k) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            std::string v = trim_ws(line.substr(col + 1));
            req.headers[k] = v;
            if (k == "content-length") content_len = (size_t)strtoull(v.c_str(), nullptr, 10);
            if (k == "transfer-encoding" && v.find("chunked") != std::string::npos) chunked = true;
        }
        pos = ne + 2;
    }

    std::string rest = buf.substr(hdr_end + 4);
    if (chunked) {
        std::string decoded;
        while (true) {
            size_t crlf = rest.find("\r\n");
            while (crlf == std::string::npos) {
                ssize_t r = recv(fd, tmp, sizeof(tmp), 0);
                if (r <= 0) return false;
                rest.append(tmp, (size_t)r);
                crlf = rest.find("\r\n");
            }
            size_t csz = (size_t)strtoull(rest.substr(0, crlf).c_str(), nullptr, 16);
            rest.erase(0, crlf + 2);
            if (csz == 0) break;
            while (rest.size() < csz + 2) {
                ssize_t r = recv(fd, tmp, sizeof(tmp), 0);
                if (r <= 0) return false;
                rest.append(tmp, (size_t)r);
            }
            decoded.append(rest, 0, csz);
            rest.erase(0, csz + 2);
            if (decoded.size() > 16 * 1024 * 1024) return false;
        }
        req.body = std::move(decoded);
    } else {
        if (content_len > 16 * 1024 * 1024) return false;
        while (rest.size() < content_len) {
            ssize_t r = recv(fd, tmp, sizeof(tmp), 0);
            if (r <= 0) break;
            rest.append(tmp, (size_t)r);
        }
        req.body = rest.substr(0, content_len);
    }
    return true;
}

// Temperature + Top-K + Top-P sampler (zero <random> overhead)
static inline double fast_rand01(uint64_t &st) {
    st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
    return ((st * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
}

static inline int sample_logits(
    const float *logits, int V, float temperature, float top_p, int top_k, uint64_t &rng
) {
    if (temperature <= 1e-4f) {
        int best = 0; float bv = logits[0];
        for (int i = 1; i < V; i++) if (logits[i] > bv) { bv = logits[i]; best = i; }
        return best;
    }
    int k = (top_k > 0 && top_k < V) ? top_k : 64;
    std::vector<std::pair<float, int>> cand;
    cand.reserve(V);
    float mx = -1e30f;
    for (int i = 0; i < V; i++) if (logits[i] > mx) mx = logits[i];
    float cutoff = mx - 18.0f * temperature;
    for (int i = 0; i < V; i++) if (logits[i] >= cutoff) cand.push_back({logits[i], i});
    if ((int)cand.size() > k) {
        std::nth_element(cand.begin(), cand.begin() + k, cand.end(),
                         [](const auto &a, const auto &b) { return a.first > b.first; });
        cand.resize(k);
    }
    std::sort(cand.begin(), cand.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
    double sum = 0.0;
    for (auto &c : cand) { c.first = expf((c.first - mx) / temperature); sum += c.first; }
    double cum = 0.0, lim = std::max(0.01, std::min(1.0, (double)top_p)) * sum;
    size_t keep = 0;
    for (; keep < cand.size(); keep++) { cum += cand[keep].first; if (cum >= lim) { keep++; break; } }
    double r = fast_rand01(rng) * cum, acc = 0.0;
    for (size_t i = 0; i < keep; i++) { acc += cand[i].first; if (acc >= r) return cand[i].second; }
    return cand[0].second;
}

// Exact periodic repetition-loop detector (zero logit distortion, catches runaway loops before burning 8192 tokens!)
static inline int detect_rep_loop(const std::vector<int> &gen) {
    int n = (int)gen.size();
    if (n < 24) return 0;
    auto check_range = [&](int pmin, int pmax, int min_reps) -> int {
        for (int p = pmin; p <= pmax; p++) {
            int need = p * min_reps;
            if (n < need) continue;
            bool rep = true;
            for (int i = 0; i < need - p; i++) {
                if (gen[n - 1 - i] != gen[n - 1 - i - p]) { rep = false; break; }
            }
            if (rep) return p;
        }
        return 0;
    };
    if (int p = check_range(1, 4, 12))   return p; // 12 consecutive repeats of 1..4 tokens
    if (int p = check_range(5, 24, 6))   return p; // 6 consecutive repeats of 5..24 tokens
    if (int p = check_range(25, 128, 4)) return p; // 4 consecutive repeats of 25..128 tokens
    return 0;
}

static inline double srv_now_s() {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

template <typename Engine>
static void run_http_server(
    Engine &eng, const std::string &host, int port, const std::string &model_name,
    bool default_thinking, const std::string &spec_mode, int draft_k, int idle_unload_sec = 0
) {
    signal(SIGPIPE, SIG_IGN);
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { perror("socket"); exit(1); }
    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    addr.sin_addr.s_addr = (host == "0.0.0.0" || host.empty()) ? INADDR_ANY : inet_addr(host.c_str());
    if (bind(srv, (sockaddr *)&addr, sizeof(addr)) < 0) { perror("bind"); exit(1); }
    if (listen(srv, 16) < 0) { perror("listen"); exit(1); }

    printf("[mc5-http] Listening on http://%s:%d (model=%s, ctx=%d, top-k=%d, idle-unload=%ds)\n",
           host.c_str(), port, model_name.c_str(), eng.max_ctx, eng.active_topk, idle_unload_sec);
    printf("[mc5-http] OpenAI    : http://%s:%d/v1/chat/completions\n", host.c_str(), port);
    printf("[mc5-http] Anthropic : http://%s:%d/v1/messages  (export ANTHROPIC_BASE_URL=http://127.0.0.1:%d)\n",
           host.c_str(), port, port);
    fflush(stdout);

    int stop_tok = -1;
    auto sit = eng.tok.tok2id.find("<|im_end|>");
    if (sit != eng.tok.tok2id.end()) stop_tok = sit->second;
    auto is_stop_tok = [&](int t) { return t == (int)eng.hdr.eos_token_id || (stop_tok >= 0 && t == stop_tok); };

    uint64_t rng = (uint64_t)time(nullptr) ^ 0x9E3779B97F4A7C15ULL;
    uint64_t req_counter = 0;
    double last_active_s = srv_now_s();

    while (true) {
        if (idle_unload_sec > 0 && eng.is_loaded()) {
            struct pollfd pfd{}; pfd.fd = srv; pfd.events = POLLIN;
            int pr = poll(&pfd, 1, 5000);
            if (pr == 0) {
                if ((srv_now_s() - last_active_s) >= (double)idle_unload_sec) {
                    eng.unload();
                }
                continue;
            }
            if (pr < 0) continue;
        }
        sockaddr_in caddr{}; socklen_t clen = sizeof(caddr);
        int cfd = accept(srv, (sockaddr *)&caddr, &clen);
        if (cfd < 0) continue;
        int nd = 1; setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof(nd));

        HttpRequest req;
        if (!read_http_request(cfd, req)) { close(cfd); continue; }

        if (req.method == "OPTIONS") {
            send_http_json(cfd, 200, "OK", "{}");
            close(cfd); continue;
        }
        if (req.method == "GET" && (req.path == "/health" || req.path == "/")) {
            Value r = Value::make_obj();
            r.set("status", Value::make_str("ok"));
            r.set("model", Value::make_str(model_name));
            r.set("loaded", Value::make_bool(eng.is_loaded()));
            r.set("kv_slots", Value::make_num((double)eng.kv_slot_count()));
            r.set("kv_used_mb", Value::make_num(round(eng.kv_used_mb() * 10.0) / 10.0));
            r.set("kv_max_mb", Value::make_num(round(eng.kv_max_pool_mb())));
            send_http_json(cfd, 200, "OK", mc5_json::dump(r));
            close(cfd); continue;
        }
        if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
            Value m = Value::make_obj();
            m.set("id", Value::make_str(model_name));
            m.set("object", Value::make_str("model"));
            m.set("created", Value::make_num((double)time(nullptr)));
            m.set("owned_by", Value::make_str("mc5-engine"));
            Value data = Value::make_arr(); data.push(std::move(m));
            Value r = Value::make_obj();
            r.set("object", Value::make_str("list"));
            r.set("data", std::move(data));
            send_http_json(cfd, 200, "OK", mc5_json::dump(r));
            close(cfd); continue;
        }

        bool is_openai    = (req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/chat/completions"));
        bool is_anthropic = (req.method == "POST" && (req.path == "/v1/messages" || req.path == "/messages"));
        bool is_count     = (req.method == "POST" && req.path == "/v1/messages/count_tokens");
        if (!is_openai && !is_anthropic && !is_count) {
            send_http_json(cfd, 404, "Not Found", "{\"error\":{\"message\":\"Not found\"}}");
            close(cfd); continue;
        }

        Value jreq;
        if (!mc5_json::parse(req.body, jreq) || !jreq.is_obj()) {
            send_http_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON\"}}");
            close(cfd); continue;
        }

        std::string prompt = build_minicpm5_prompt(jreq, is_anthropic || is_count, default_thinking);
        std::vector<int> tokens = eng.tok.encode(prompt);
        if (tokens.empty() || tokens[0] != (int)eng.hdr.bos_token_id)
            tokens.insert(tokens.begin(), (int)eng.hdr.bos_token_id);

        if (is_count) {
            Value r = Value::make_obj();
            r.set("input_tokens", Value::make_num((double)tokens.size()));
            send_http_json(cfd, 200, "OK", mc5_json::dump(r));
            close(cfd); continue;
        }

        std::string req_model = jreq.get_str("model", model_name);
        bool stream = jreq.get_bool("stream", false);
        int max_tokens = (int)jreq.get_num("max_tokens", jreq.get_num("max_completion_tokens", 1024));
        float temperature = (float)jreq.get_num("temperature", 0.0);
        float top_p = (float)jreq.get_num("top_p", 0.95);
        int top_k = (int)jreq.get_num("top_k", 40);
        std::vector<std::string> stop_seqs;
        auto collect_stops = [&](const char *key) {
            if (const Value *sv = jreq.get(key)) {
                if (sv->is_str() && !sv->s.empty()) stop_seqs.push_back(sv->s);
                else if (sv->is_arr()) for (const auto &it : sv->a) if (it.is_str() && !it.s.empty()) stop_seqs.push_back(it.s);
            }
        };
        collect_stops("stop");
        collect_stops("stop_sequences");

        bool started_in_think = (prompt.size() >= 8 && prompt.compare(prompt.size() - 8, 8, "<think>\n") == 0);
        bool has_tools = (jreq.get("tools") && jreq.get("tools")->is_arr() && !jreq.get("tools")->a.empty());

        // Truncate prompt if near ctx_len
        int max_p = eng.max_ctx - 32;
        if ((int)tokens.size() > max_p) {
            tokens.erase(tokens.begin() + 1, tokens.begin() + 1 + ((int)tokens.size() - max_p));
        }
        max_tokens = std::min(max_tokens, std::max(1, eng.max_ctx - (int)tokens.size() - 2));

        // Ensure weights & HTP0 NPU are loaded (transparently wakes up from zero-power idle standby!)
        if (!eng.is_loaded()) {
            eng.ensure_loaded();
        }
        last_active_s = srv_now_s();

        // Select best prefix-matching KV slot (dynamically allocates on-demand up to kv_max_slots & kv_max_mb!)
        auto slot_sel = eng.select_kv_slot(tokens);
        int slot_idx = slot_sel.first;
        int common = slot_sel.second;
        std::vector<int> &kv_tokens = eng.active_kv_tokens();

        struct timespec ts0, ts1, ts2;
        clock_gettime(CLOCK_MONOTONIC, &ts0);
        int n_prefill = (int)tokens.size() - common;
        for (int off = common; off < (int)tokens.size(); ) {
            int b = eng.safe_prefill_chunk(off, (int)tokens.size() - off);
            eng.forward(tokens.data() + off, b, off, (off + b == (int)tokens.size()) ? 1 : 0);
            off += b;
        }
        clock_gettime(CLOCK_MONOTONIC, &ts1);
        double pp_s = (ts1.tv_sec - ts0.tv_sec) + (ts1.tv_nsec - ts0.tv_nsec) * 1e-9;

        char req_id[64];
        snprintf(req_id, sizeof(req_id), "%s_%llu", is_anthropic ? "msg_mc5" : "chatcmpl-mc5",
                 (unsigned long long)(++req_counter));

        // Stream headers immediately if streaming (note: when tools are enabled, we still stream text live
        // until '<function' is detected, then emit structured tool_use / tool_calls blocks cleanly!)
        bool sse_started = false;
        bool sse_text_block_open = false;
        bool sse_suppress_stream = false; // switches true once '<function' or '<think>' buffering starts
        int  sse_block_idx = 0;
        std::string utf8_pend;

        auto ensure_sse_open = [&]() {
            if (!stream || sse_started) return;
            send_sse_headers(cfd);
            sse_started = true;
            if (is_anthropic) {
                Value usage = Value::make_obj();
                usage.set("input_tokens", Value::make_num((double)tokens.size()));
                usage.set("output_tokens", Value::make_num(0));
                Value msg = Value::make_obj();
                msg.set("id", Value::make_str(req_id));
                msg.set("type", Value::make_str("message"));
                msg.set("role", Value::make_str("assistant"));
                msg.set("content", Value::make_arr());
                msg.set("model", Value::make_str(req_model));
                msg.set("stop_reason", Value::make_null());
                msg.set("stop_sequence", Value::make_null());
                msg.set("usage", std::move(usage));
                Value ev = Value::make_obj();
                ev.set("type", Value::make_str("message_start"));
                ev.set("message", std::move(msg));
                send_str(cfd, "event: message_start\ndata: " + mc5_json::dump(ev) + "\n\n");
            }
        };

        bool client_gone = false;
        auto emit_stream_text = [&](const std::string &chunk) {
            if (!stream || chunk.empty() || client_gone) return;
            ensure_sse_open();
            if (is_anthropic) {
                if (!sse_text_block_open) {
                    Value cb = Value::make_obj();
                    cb.set("type", Value::make_str("text"));
                    cb.set("text", Value::make_str(""));
                    Value ev = Value::make_obj();
                    ev.set("type", Value::make_str("content_block_start"));
                    ev.set("index", Value::make_num(sse_block_idx));
                    ev.set("content_block", std::move(cb));
                    if (!send_str(cfd, "event: content_block_start\ndata: " + mc5_json::dump(ev) + "\n\n")) { client_gone = true; return; }
                    sse_text_block_open = true;
                }
                Value delta = Value::make_obj();
                delta.set("type", Value::make_str("text_delta"));
                delta.set("text", Value::make_str(chunk));
                Value ev = Value::make_obj();
                ev.set("type", Value::make_str("content_block_delta"));
                ev.set("index", Value::make_num(sse_block_idx));
                ev.set("delta", std::move(delta));
                if (!send_str(cfd, "event: content_block_delta\ndata: " + mc5_json::dump(ev) + "\n\n")) client_gone = true;
            } else {
                Value delta = Value::make_obj();
                delta.set("role", Value::make_str("assistant"));
                delta.set("content", Value::make_str(chunk));
                Value ch = Value::make_obj();
                ch.set("index", Value::make_num(0));
                ch.set("delta", std::move(delta));
                ch.set("finish_reason", Value::make_null());
                Value choices = Value::make_arr(); choices.push(std::move(ch));
                Value ev = Value::make_obj();
                ev.set("id", Value::make_str(req_id));
                ev.set("object", Value::make_str("chat.completion.chunk"));
                ev.set("created", Value::make_num((double)time(nullptr)));
                ev.set("model", Value::make_str(req_model));
                ev.set("choices", std::move(choices));
                if (!send_str(cfd, "data: " + mc5_json::dump(ev) + "\n\n")) client_gone = true;
            }
        };

        // Decode loop
        kv_tokens = tokens;
        int cur_pos = (int)tokens.size();
        int next_tok = sample_logits(eng.act_logits.data(), (int)eng.hdr.vocab_size, temperature, top_p, top_k, rng);
        std::string raw_out;
        std::string streamed_prefix;
        std::vector<int> gen_ids;
        int gen_toks = 0;
        bool hit_max = false;
        bool hit_stop_seq = false;
        int rep_loop_period = 0;

        if (stream && (started_in_think || has_tools)) {
            // Buffer lightly if inside <think> or watch for '<function' when tools are active
            if (started_in_think) sse_suppress_stream = true;
        }
        if (stream) ensure_sse_open();

        auto push_generated = [&](int tok_id) -> bool {
            if (is_stop_tok(tok_id)) return false;
            std::string piece = eng.tok.decode_token(tok_id);
            raw_out += piece;
            gen_ids.push_back(tok_id);
            gen_toks++;

            // Catch runaway periodic repetition loops (prevents burning 8192 tokens & overheating!)
            if (gen_toks >= 24) {
                int lp = detect_rep_loop(gen_ids);
                if (lp > 0) {
                    rep_loop_period = lp;
                    hit_stop_seq = true;
                    return false;
                }
            }

            // Check custom stop sequences
            for (const auto &ss : stop_seqs) {
                size_t p = raw_out.find(ss);
                if (p != std::string::npos) {
                    raw_out.resize(p);
                    hit_stop_seq = true;
                    return false;
                }
            }

            if (stream && !sse_suppress_stream) {
                utf8_pend += piece;
                if (has_tools && utf8_pend.find('<') != std::string::npos) {
                    // Hold back from '<' onwards in case it's '<function'
                    size_t lt = utf8_pend.find('<');
                    if (lt > 0) {
                        std::string safe = utf8_pend.substr(0, lt);
                        size_t vp = utf8_valid_prefix(safe);
                        if (vp > 0) { emit_stream_text(safe.substr(0, vp)); streamed_prefix += safe.substr(0, vp); }
                        utf8_pend.erase(0, vp);
                    }
                    if (utf8_pend.find("<function") != std::string::npos || utf8_pend.find("<think") != std::string::npos) {
                        sse_suppress_stream = true;
                    } else if (utf8_pend.size() >= 10) {
                        // Not <function, flush safe UTF-8
                        size_t vp = utf8_valid_prefix(utf8_pend);
                        if (vp > 0) { emit_stream_text(utf8_pend.substr(0, vp)); streamed_prefix += utf8_pend.substr(0, vp); utf8_pend.erase(0, vp); }
                    }
                } else {
                    size_t vp = utf8_valid_prefix(utf8_pend);
                    if (vp > 0) {
                        emit_stream_text(utf8_pend.substr(0, vp));
                        streamed_prefix += utf8_pend.substr(0, vp);
                        utf8_pend.erase(0, vp);
                    }
                }
            }
            if (client_gone) return false;
            return gen_toks < max_tokens;
        };

        bool keep_going = push_generated(next_tok);
        int cur_k = std::min(draft_k, 8);
        while (keep_going && cur_pos < eng.max_ctx - 2) {
            // Adaptive m>=2 N-gram speculative decode when greedy & enabled
            if ((spec_mode == "ngram" || spec_mode == "self") && temperature <= 1e-4f && cur_pos < eng.max_ctx - draft_k - 2) {
                std::vector<int> dtoks;
                int hn = (int)kv_tokens.size();
                // Require m >= 2 (strong m>=3 uses cur_k up to 15; weak m==2 caps at 4)
                for (int m = std::min(6, hn); m >= 2 && dtoks.empty(); m--) {
                    int lim_k = (m >= 3) ? cur_k : std::min(cur_k, 4);
                    for (int pos = hn - m; pos >= 0; pos--) {
                        bool eq = true;
                        for (int j = 0; j < m - 1; j++) if (kv_tokens[pos + j] != kv_tokens[hn - m + 1 + j]) { eq = false; break; }
                        if (eq && kv_tokens[pos + m - 1] == next_tok) {
                            for (int k = 0; k < lim_k && (pos + m + k) < hn; k++) dtoks.push_back(kv_tokens[pos + m + k]);
                            break;
                        }
                    }
                }
                if (!dtoks.empty()) {
                    int K = (int)dtoks.size();
                    std::vector<int> batch(K + 1); batch[0] = next_tok;
                    for (int i = 0; i < K; i++) batch[i + 1] = dtoks[i];
                    eng.forward(batch.data(), K + 1, cur_pos, K + 1);
                    kv_tokens.push_back(next_tok); cur_pos++;
                    bool matched_all = true;
                    int acc = 0;
                    for (int i = 0; i < K; i++) {
                        int pred = eng.argmax_logits(i);
                        if (pred == dtoks[i]) {
                            acc++;
                            kv_tokens.push_back(pred); cur_pos++;
                            keep_going = push_generated(pred);
                            if (!keep_going) { matched_all = false; break; }
                        } else {
                            next_tok = pred;
                            keep_going = push_generated(next_tok);
                            cur_k = std::max(4, std::min(draft_k, acc + 3));
                            matched_all = false;
                            break;
                        }
                    }
                    if (matched_all) {
                        cur_k = std::min(draft_k, cur_k + 4);
                        next_tok = eng.argmax_logits(K);
                        keep_going = push_generated(next_tok);
                    }
                    continue;
                }
            }
            eng.forward(&next_tok, 1, cur_pos, 1);
            kv_tokens.push_back(next_tok);
            cur_pos++;
            next_tok = sample_logits(eng.act_logits.data(), (int)eng.hdr.vocab_size, temperature, top_p, top_k, rng);
            keep_going = push_generated(next_tok);
        }
        if (gen_toks >= max_tokens && !is_stop_tok(next_tok) && !hit_stop_seq) hit_max = true;

        clock_gettime(CLOCK_MONOTONIC, &ts2);
        double dec_s = (ts2.tv_sec - ts1.tv_sec) + (ts2.tv_nsec - ts1.tv_nsec) * 1e-9;

        ParsedOutput parsed = parse_model_output(raw_out, started_in_think);
        bool has_tc = !parsed.tool_calls.empty();

        last_active_s = srv_now_s();
        printf("[http] %s %s | slot=%d/%d kv=%.1f/%.0fMB | in=%zu (reuse=%d, pp=%d @ %.1f t/s) | out=%d @ %.1f t/s | tools=%zu%s%s\n",
               req.method.c_str(), req.path.c_str(), slot_idx, eng.kv_slot_count(), eng.kv_used_mb(), eng.kv_max_pool_mb(),
               tokens.size(), common, n_prefill,
               n_prefill / std::max(1e-6, pp_s), gen_toks, std::max(1, gen_toks - 1) / std::max(1e-6, dec_s),
               parsed.tool_calls.size(),
               rep_loop_period ? " [REP-LOOP-STOP]" : "",
               client_gone ? " [CLIENT-ABORT]" : "");
        fflush(stdout);

        if (stream) {
            if (!sse_suppress_stream && !utf8_pend.empty()) {
                emit_stream_text(utf8_pend);
                streamed_prefix += utf8_pend;
                utf8_pend.clear();
            }
            if (is_anthropic) {
                if (sse_suppress_stream) {
                    // Emit thinking block if present
                    if (!parsed.thinking.empty()) {
                        Value cb = Value::make_obj(); cb.set("type", Value::make_str("thinking")); cb.set("thinking", Value::make_str(""));
                        Value ev1 = Value::make_obj(); ev1.set("type", Value::make_str("content_block_start")); ev1.set("index", Value::make_num(sse_block_idx)); ev1.set("content_block", std::move(cb));
                        send_str(cfd, "event: content_block_start\ndata: " + mc5_json::dump(ev1) + "\n\n");
                        Value d = Value::make_obj(); d.set("type", Value::make_str("thinking_delta")); d.set("thinking", Value::make_str(parsed.thinking));
                        Value ev2 = Value::make_obj(); ev2.set("type", Value::make_str("content_block_delta")); ev2.set("index", Value::make_num(sse_block_idx)); ev2.set("delta", std::move(d));
                        send_str(cfd, "event: content_block_delta\ndata: " + mc5_json::dump(ev2) + "\n\n");
                        Value ev3 = Value::make_obj(); ev3.set("type", Value::make_str("content_block_stop")); ev3.set("index", Value::make_num(sse_block_idx));
                        send_str(cfd, "event: content_block_stop\ndata: " + mc5_json::dump(ev3) + "\n\n");
                        sse_block_idx++;
                    }
                    // Emit any unstreamed text remainder
                    if (parsed.text.size() > streamed_prefix.size()) {
                        emit_stream_text(parsed.text.substr(streamed_prefix.size()));
                    }
                }
                if (sse_text_block_open) {
                    Value ev = Value::make_obj();
                    ev.set("type", Value::make_str("content_block_stop"));
                    ev.set("index", Value::make_num(sse_block_idx++));
                    send_str(cfd, "event: content_block_stop\ndata: " + mc5_json::dump(ev) + "\n\n");
                    sse_text_block_open = false;
                }
                // Emit tool_use blocks
                for (const auto &tc : parsed.tool_calls) {
                    Value cb = Value::make_obj();
                    cb.set("type", Value::make_str("tool_use"));
                    cb.set("id", Value::make_str(tc.id));
                    cb.set("name", Value::make_str(tc.name));
                    cb.set("input", Value::make_obj());
                    Value ev1 = Value::make_obj();
                    ev1.set("type", Value::make_str("content_block_start"));
                    ev1.set("index", Value::make_num(sse_block_idx));
                    ev1.set("content_block", std::move(cb));
                    send_str(cfd, "event: content_block_start\ndata: " + mc5_json::dump(ev1) + "\n\n");

                    Value d = Value::make_obj();
                    d.set("type", Value::make_str("input_json_delta"));
                    d.set("partial_json", Value::make_str(mc5_json::dump(tc.arguments)));
                    Value ev2 = Value::make_obj();
                    ev2.set("type", Value::make_str("content_block_delta"));
                    ev2.set("index", Value::make_num(sse_block_idx));
                    ev2.set("delta", std::move(d));
                    send_str(cfd, "event: content_block_delta\ndata: " + mc5_json::dump(ev2) + "\n\n");

                    Value ev3 = Value::make_obj();
                    ev3.set("type", Value::make_str("content_block_stop"));
                    ev3.set("index", Value::make_num(sse_block_idx++));
                    send_str(cfd, "event: content_block_stop\ndata: " + mc5_json::dump(ev3) + "\n\n");
                }
                // message_delta + message_stop
                Value md = Value::make_obj();
                md.set("stop_reason", Value::make_str(has_tc ? "tool_use" : (hit_max ? "max_tokens" : "end_turn")));
                md.set("stop_sequence", Value::make_null());
                Value us = Value::make_obj();
                us.set("output_tokens", Value::make_num(gen_toks));
                Value ev = Value::make_obj();
                ev.set("type", Value::make_str("message_delta"));
                ev.set("delta", std::move(md));
                ev.set("usage", std::move(us));
                send_str(cfd, "event: message_delta\ndata: " + mc5_json::dump(ev) + "\n\n");
                send_str(cfd, "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
            } else {
                // OpenAI streaming finish
                if (sse_suppress_stream) {
                    if (!parsed.thinking.empty()) {
                        Value d = Value::make_obj(); d.set("reasoning_content", Value::make_str(parsed.thinking));
                        Value ch = Value::make_obj(); ch.set("index", Value::make_num(0)); ch.set("delta", std::move(d)); ch.set("finish_reason", Value::make_null());
                        Value chs = Value::make_arr(); chs.push(std::move(ch));
                        Value ev = Value::make_obj(); ev.set("id", Value::make_str(req_id)); ev.set("object", Value::make_str("chat.completion.chunk"));
                        ev.set("created", Value::make_num((double)time(nullptr))); ev.set("model", Value::make_str(req_model)); ev.set("choices", std::move(chs));
                        send_str(cfd, "data: " + mc5_json::dump(ev) + "\n\n");
                    }
                    if (parsed.text.size() > streamed_prefix.size())
                        emit_stream_text(parsed.text.substr(streamed_prefix.size()));
                }
                if (has_tc) {
                    Value tcs = Value::make_arr();
                    for (size_t i = 0; i < parsed.tool_calls.size(); i++) {
                        Value fn = Value::make_obj();
                        fn.set("name", Value::make_str(parsed.tool_calls[i].name));
                        fn.set("arguments", Value::make_str(mc5_json::dump(parsed.tool_calls[i].arguments)));
                        Value tc = Value::make_obj();
                        tc.set("index", Value::make_num((double)i));
                        tc.set("id", Value::make_str(parsed.tool_calls[i].id));
                        tc.set("type", Value::make_str("function"));
                        tc.set("function", std::move(fn));
                        tcs.push(std::move(tc));
                    }
                    Value d = Value::make_obj(); d.set("tool_calls", std::move(tcs));
                    Value ch = Value::make_obj(); ch.set("index", Value::make_num(0)); ch.set("delta", std::move(d)); ch.set("finish_reason", Value::make_null());
                    Value chs = Value::make_arr(); chs.push(std::move(ch));
                    Value ev = Value::make_obj(); ev.set("id", Value::make_str(req_id)); ev.set("object", Value::make_str("chat.completion.chunk"));
                    ev.set("created", Value::make_num((double)time(nullptr))); ev.set("model", Value::make_str(req_model)); ev.set("choices", std::move(chs));
                    send_str(cfd, "data: " + mc5_json::dump(ev) + "\n\n");
                }
                Value ch = Value::make_obj();
                ch.set("index", Value::make_num(0));
                ch.set("delta", Value::make_obj());
                ch.set("finish_reason", Value::make_str(has_tc ? "tool_calls" : (hit_max ? "length" : "stop")));
                Value chs = Value::make_arr(); chs.push(std::move(ch));
                Value us = Value::make_obj();
                us.set("prompt_tokens", Value::make_num((double)tokens.size()));
                us.set("completion_tokens", Value::make_num(gen_toks));
                us.set("total_tokens", Value::make_num((double)tokens.size() + gen_toks));
                Value ev = Value::make_obj();
                ev.set("id", Value::make_str(req_id));
                ev.set("object", Value::make_str("chat.completion.chunk"));
                ev.set("created", Value::make_num((double)time(nullptr)));
                ev.set("model", Value::make_str(req_model));
                ev.set("choices", std::move(chs));
                ev.set("usage", std::move(us));
                send_str(cfd, "data: " + mc5_json::dump(ev) + "\n\n");
                send_str(cfd, "data: [DONE]\n\n");
            }
        } else if (is_anthropic) {
            Value content = Value::make_arr();
            if (!parsed.thinking.empty()) {
                Value b = Value::make_obj(); b.set("type", Value::make_str("thinking")); b.set("thinking", Value::make_str(parsed.thinking));
                content.push(std::move(b));
            }
            if (!parsed.text.empty() || parsed.tool_calls.empty()) {
                Value b = Value::make_obj(); b.set("type", Value::make_str("text")); b.set("text", Value::make_str(parsed.text));
                content.push(std::move(b));
            }
            for (const auto &tc : parsed.tool_calls) {
                Value b = Value::make_obj();
                b.set("type", Value::make_str("tool_use"));
                b.set("id", Value::make_str(tc.id));
                b.set("name", Value::make_str(tc.name));
                b.set("input", tc.arguments);
                content.push(std::move(b));
            }
            Value usage = Value::make_obj();
            usage.set("input_tokens", Value::make_num((double)tokens.size()));
            usage.set("output_tokens", Value::make_num(gen_toks));
            Value resp = Value::make_obj();
            resp.set("id", Value::make_str(req_id));
            resp.set("type", Value::make_str("message"));
            resp.set("role", Value::make_str("assistant"));
            resp.set("model", Value::make_str(req_model));
            resp.set("content", std::move(content));
            resp.set("stop_reason", Value::make_str(has_tc ? "tool_use" : (hit_max ? "max_tokens" : "end_turn")));
            resp.set("stop_sequence", Value::make_null());
            resp.set("usage", std::move(usage));
            send_http_json(cfd, 200, "OK", mc5_json::dump(resp));
        } else {
            // OpenAI non-streaming
            Value msg = Value::make_obj();
            msg.set("role", Value::make_str("assistant"));
            msg.set("content", parsed.text.empty() && has_tc ? Value::make_null() : Value::make_str(parsed.text));
            if (!parsed.thinking.empty()) msg.set("reasoning_content", Value::make_str(parsed.thinking));
            if (has_tc) {
                Value tcs = Value::make_arr();
                for (const auto &tc : parsed.tool_calls) {
                    Value fn = Value::make_obj();
                    fn.set("name", Value::make_str(tc.name));
                    fn.set("arguments", Value::make_str(mc5_json::dump(tc.arguments)));
                    Value o = Value::make_obj();
                    o.set("id", Value::make_str(tc.id));
                    o.set("type", Value::make_str("function"));
                    o.set("function", std::move(fn));
                    tcs.push(std::move(o));
                }
                msg.set("tool_calls", std::move(tcs));
            }
            Value ch = Value::make_obj();
            ch.set("index", Value::make_num(0));
            ch.set("message", std::move(msg));
            ch.set("finish_reason", Value::make_str(has_tc ? "tool_calls" : (hit_max ? "length" : "stop")));
            Value choices = Value::make_arr(); choices.push(std::move(ch));
            Value usage = Value::make_obj();
            usage.set("prompt_tokens", Value::make_num((double)tokens.size()));
            usage.set("completion_tokens", Value::make_num(gen_toks));
            usage.set("total_tokens", Value::make_num((double)tokens.size() + gen_toks));
            Value resp = Value::make_obj();
            resp.set("id", Value::make_str(req_id));
            resp.set("object", Value::make_str("chat.completion"));
            resp.set("created", Value::make_num((double)time(nullptr)));
            resp.set("model", Value::make_str(req_model));
            resp.set("choices", std::move(choices));
            resp.set("usage", std::move(usage));
            send_http_json(cfd, 200, "OK", mc5_json::dump(resp));
        }

        close(cfd);
    }
}

} // namespace mc5_srv
