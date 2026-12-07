#pragma once
// ============================================================================
// Shared Claude Code / Agent Dynamic-Parameter & KV-Prefix Normalizer
//
// Used across MiniCPM5 (`mc5_server.h`) and Qwen4 (`qwen4_http_server.hpp`) so
// every local engine shares the exact same KV-cache-preserving fixes:
//   1. Strips rotating billing headers (`x-anthropic-billing-header: ... cch=XXXXX;`)
//   2. Detects volatile per-turn lines/blocks (timestamps, `currentDate`,
//      `gitStatus`, `<system-reminder>`) and defers them to the latest user turn
//      so the static `<tools> + system + history[0..N-2]` prefix stays 100% cached!
//   3. Supports Anthropic `cache_control`-aware static vs dynamic system block split.
// ============================================================================
#include <string>

namespace claude_norm {

static inline std::string trim_ws(const std::string & s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

static inline bool is_billing_header_line(const std::string & trimmed_line) {
    return trimmed_line.rfind("x-anthropic-billing-header:", 0) == 0;
}

static inline bool is_volatile_sys_line(const std::string & line) {
    return line.find("Current time:") != std::string::npos ||
           line.find("current local time is:") != std::string::npos ||
           line.find("Today's date is") != std::string::npos ||
           line.find("currentDate") != std::string::npos;
}

static inline bool is_volatile_sys_block(const std::string & s) {
    return s.find("<system-reminder>") != std::string::npos ||
           s.find("gitStatus") != std::string::npos ||
           is_volatile_sys_line(s);
}

// Strip rotating billing headers and optionally split volatile per-turn lines
// into `deferred_out` so the static KV prefix stays 100% intact across turns.
static inline std::string normalize_sys_text(
    const std::string & in,
    std::string & deferred_out,
    bool allow_defer
) {
    std::string out;
    size_t pos = 0;
    while (pos < in.size()) {
        size_t nl = in.find('\n', pos);
        size_t end = (nl == std::string::npos) ? in.size() : nl;
        std::string line = in.substr(pos, end - pos);
        std::string tline = trim_ws(line);
        if (is_billing_header_line(tline)) {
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

} // namespace claude_norm
