#pragma once

#include "bpe.hpp"
#include "inkling2.hpp"
#include "qwen4_dflash2.hpp"
#include "qwen4_mtp.hpp"
#include "qwen4_engine_hybrid.h"
#include "claude_prompt_norm.h"
#include "speculate.hpp"
#include <type_traits>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <netinet/in.h>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <cctype>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace qc {

// ============================================================================
// Minimal Zero-Dependency JSON Parser & Escaper
// ============================================================================

struct Json {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<Json> arr;
    std::map<std::string, Json> obj;

    const Json * get(const std::string & k) const {
        if (type != Object) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
    std::string as_str(const std::string & def = "") const { return type == String ? str : def; }
    double as_num(double def = 0.0) const { return type == Number ? num : def; }
    bool as_bool(bool def = false) const { return type == Bool ? b : def; }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view s) : s_(s) {}
    bool parse(Json & out) {
        skip_ws();
        return parse_val(out);
    }
private:
    std::string_view s_;
    size_t i_ = 0;

    void skip_ws() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\r' || s_[i_] == '\n')) ++i_;
    }
    bool parse_val(Json & out) {
        skip_ws();
        if (i_ >= s_.size()) return false;
        char c = s_[i_];
        if (c == '{') return parse_obj(out);
        if (c == '[') return parse_arr(out);
        if (c == '"') { out.type = Json::String; return parse_str(out.str); }
        if (c == 't' && s_.compare(i_, 4, "true") == 0) { i_ += 4; out.type = Json::Bool; out.b = true; return true; }
        if (c == 'f' && s_.compare(i_, 5, "false") == 0) { i_ += 5; out.type = Json::Bool; out.b = false; return true; }
        if (c == 'n' && s_.compare(i_, 4, "null") == 0) { i_ += 4; out.type = Json::Null; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            size_t end_i = i_;
            while (end_i < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[end_i])) ||
                   s_[end_i] == '-' || s_[end_i] == '+' || s_[end_i] == '.' || s_[end_i] == 'e' || s_[end_i] == 'E')) {
                ++end_i;
            }
            std::string tmp(s_.substr(i_, end_i - i_));
            char * end = nullptr;
            out.num = std::strtod(tmp.c_str(), &end);
            if (end == tmp.c_str()) return false;
            i_ += static_cast<size_t>(end - tmp.c_str());
            out.type = Json::Number;
            return true;
        }
        return false;
    }
    static void append_utf8(std::string & out, uint32_t cp) {
        if (cp < 0x80) out.push_back(static_cast<char>(cp));
        else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    bool parse_hex4(uint32_t & v) {
        if (i_ + 4 > s_.size()) return false;
        v = 0;
        for (int k = 0; k < 4; ++k) {
            char h = s_[i_++];
            v <<= 4;
            if (h >= '0' && h <= '9') v |= static_cast<uint32_t>(h - '0');
            else if (h >= 'a' && h <= 'f') v |= static_cast<uint32_t>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') v |= static_cast<uint32_t>(h - 'A' + 10);
            else return false;
        }
        return true;
    }
    bool parse_str(std::string & out) {
        if (i_ >= s_.size() || s_[i_] != '"') return false;
        ++i_;
        out.clear();
        while (i_ < s_.size()) {
            char c = s_[i_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i_ >= s_.size()) return false;
                char e = s_[i_++];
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
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF && i_ + 6 <= s_.size() && s_[i_] == '\\' && s_[i_ + 1] == 'u') {
                            i_ += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo)) return false;
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        }
                        append_utf8(out, cp);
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
    bool parse_arr(Json & out) {
        out.type = Json::Array;
        out.arr.clear();
        ++i_;
        skip_ws();
        if (i_ < s_.size() && s_[i_] == ']') { ++i_; return true; }
        while (i_ < s_.size()) {
            Json elem;
            if (!parse_val(elem)) return false;
            out.arr.push_back(std::move(elem));
            skip_ws();
            if (i_ < s_.size() && s_[i_] == ',') { ++i_; continue; }
            if (i_ < s_.size() && s_[i_] == ']') { ++i_; return true; }
            return false;
        }
        return false;
    }
    bool parse_obj(Json & out) {
        out.type = Json::Object;
        out.obj.clear();
        ++i_;
        skip_ws();
        if (i_ < s_.size() && s_[i_] == '}') { ++i_; return true; }
        while (i_ < s_.size()) {
            skip_ws();
            std::string key;
            if (!parse_str(key)) return false;
            skip_ws();
            if (i_ >= s_.size() || s_[i_] != ':') return false;
            ++i_;
            Json val;
            if (!parse_val(val)) return false;
            out.obj[std::move(key)] = std::move(val);
            skip_ws();
            if (i_ < s_.size() && s_[i_] == ',') { ++i_; continue; }
            if (i_ < s_.size() && s_[i_] == '}') { ++i_; return true; }
            return false;
        }
        return false;
    }
};

inline std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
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

// ============================================================================
// Minimal Loopback OpenAI HTTP/1.1 + SSE Server for Quanta
// ============================================================================

template <typename EngineT = Inkling2Engine>
class QuantaHttpServer {
public:
    QuantaHttpServer(EngineT & engine, const BpeTokenizer & tok,
                     std::string alias, int max_ctx, std::string api_key,
                     std::string slot_save_path = "",
                     Eagle3Drafter * eagle = nullptr,
                     ThreadPool * pool = nullptr,
                     int spec_k = 4,
                     float spec_min_p = 0.50f,
                     Qwen4MtpDrafter * q4_mtp = nullptr,
                     int lookup_max_t = 32,
                     Qwen4Dflash2Drafter * q4_df2 = nullptr,
                     float draft_conf = 0.35f)
        : engine_(engine), tok_(tok), alias_(std::move(alias)),
          max_ctx_(max_ctx), api_key_(std::move(api_key)),
          slot_save_path_(std::move(slot_save_path)),
          eagle_(eagle), pool_(pool), spec_k_(spec_k), spec_min_p_(spec_min_p),
          q4_mtp_(q4_mtp), q4_df2_(q4_df2), draft_conf_(draft_conf), lookup_max_t_(lookup_max_t),
          rng_(std::random_device{}()) {}

    int run(const std::string & host, int port) {
        std::signal(SIGPIPE, SIG_IGN);
        int srv = ::socket(AF_INET, SOCK_STREAM, 0);
        if (srv < 0) { std::perror("socket"); return 1; }
        int opt = 1;
        ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr {};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        addr.sin_addr.s_addr = (host == "0.0.0.0") ? htonl(INADDR_ANY) : htonl(INADDR_LOOPBACK);

        if (::bind(srv, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
            std::perror("bind");
            ::close(srv);
            return 1;
        }
        if (::listen(srv, 8) < 0) {
            std::perror("listen");
            ::close(srv);
            return 1;
        }
        std::printf("quanta_core server listening on http://%s:%d (alias=%s ctx=%d)\n",
                    host.c_str(), port, alias_.c_str(), max_ctx_);
        std::fflush(stdout);

        while (true) {
            int client = ::accept(srv, nullptr, nullptr);
            if (client < 0) continue;
            handle_client(client);
            ::close(client);
        }
        ::close(srv);
        return 0;
    }

private:
    EngineT & engine_;
    const BpeTokenizer & tok_;
    std::string alias_;
    int max_ctx_;
    std::string api_key_;
    std::string slot_save_path_;
    Eagle3Drafter * eagle_ = nullptr;
    ThreadPool * pool_ = nullptr;
    int spec_k_ = 4;
    float spec_min_p_ = 0.50f;
    Qwen4MtpDrafter * q4_mtp_ = nullptr;
    Qwen4Dflash2Drafter * q4_df2_ = nullptr;
    float draft_conf_ = 0.35f;
    int lookup_max_t_ = 32;
    SuffixDrafterV5 suffix_;
    std::mt19937_64 rng_;
    std::vector<int32_t> cached_ids_;

    static bool is_safe_filename(const std::string & name) {
        if (name.empty() || name.size() > 200) return false;
        if (name == "." || name == "..") return false;
        for (char c : name) {
            if (c == '/' || c == '\\' || c == '\0') return false;
        }
        return name.find("..") == std::string::npos;
    }

    static bool send_all(int fd, const char * data, size_t len) {
        size_t sent = 0;
        while (sent < len) {
            ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
            if (n <= 0) return false;
            sent += static_cast<size_t>(n);
        }
        return true;
    }
    static bool send_str(int fd, const std::string & s) {
        return send_all(fd, s.data(), s.size());
    }
    static void send_json(int fd, int status, const std::string & body) {
        const char * reason = status == 200 ? "OK" : (status == 401 ? "Unauthorized" : (status == 404 ? "Not Found" : "Bad Request"));
        std::ostringstream oss;
        oss << "HTTP/1.1 " << status << " " << reason << "\r\n"
            << "Content-Type: application/json; charset=utf-8\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Connection: close\r\n\r\n"
            << body;
        send_str(fd, oss.str());
    }

    static bool read_http_request(int fd, std::string & method, std::string & target,
                                  std::map<std::string, std::string> & headers, std::string & body) {
        std::string raw;
        char buf[4096];
        size_t hdr_end = std::string::npos;
        while (hdr_end == std::string::npos) {
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) return false;
            raw.append(buf, static_cast<size_t>(n));
            hdr_end = raw.find("\r\n\r\n");
            if (raw.size() > 1024 * 1024) return false;
        }
        std::istringstream iss(raw.substr(0, hdr_end));
        std::string line;
        if (!std::getline(iss, line)) return false;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        {
            std::istringstream ls(line);
            ls >> method >> target;
        }
        size_t content_len = 0;
        while (std::getline(iss, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            auto colon = line.find(':');
            if (colon == std::string::npos) continue;
            std::string k = line.substr(0, colon);
            for (char & ch : k) if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
            std::string v = line.substr(colon + 1);
            size_t vs = v.find_first_not_of(" \t");
            v = (vs == std::string::npos) ? "" : v.substr(vs);
            headers[k] = v;
            if (k == "content-length") content_len = static_cast<size_t>(std::strtoull(v.c_str(), nullptr, 10));
        }
        body = raw.substr(hdr_end + 4);
        while (body.size() < content_len) {
            ssize_t n = ::recv(fd, buf, std::min(sizeof(buf), content_len - body.size()), 0);
            if (n <= 0) return false;
            body.append(buf, static_cast<size_t>(n));
        }
        return true;
    }

    bool authorized(const std::map<std::string, std::string> & headers) const {
        if (api_key_.empty()) return true;
        auto it = headers.find("authorization");
        if (it == headers.end()) return false;
        return it->second == ("Bearer " + api_key_);
    }

    static std::string effort_to_num(const std::string & eff) {
        if (eff == "none" || eff == "0" || eff == "0.0") return "0";
        if (eff == "minimal") return "0.1";
        if (eff == "low") return "0.2";
        if (eff == "medium") return "0.7";
        if (eff == "high") return "0.9";
        if (eff == "xhigh" || eff == "max") return "0.99";
        return "0.7";
    }

    static std::string extract_content_text(const Json & content) {
        if (content.type == Json::String) return content.str;
        if (content.type == Json::Array) {
            std::string out;
            for (const auto & part : content.arr) {
                if (part.type == Json::String) out += part.str;
                else if (part.type == Json::Object) {
                    if (const auto * t = part.get("text")) out += t->as_str();
                }
            }
            return out;
        }
        return "";
    }

    std::string format_inkling_prompt(const Json & req, bool & prefilled_text) const {
        std::string eff = "none";
        if (const auto * kw = req.get("chat_template_kwargs")) {
            if (const auto * re = kw->get("reasoning_effort")) eff = re->as_str(eff);
        }
        if (const auto * re = req.get("reasoning_effort")) {
            if (re->type == Json::String && !re->str.empty()) eff = re->str;
        }
        const std::string eff_num = effort_to_num(eff);
        const bool zero_effort = (eff_num == "0");
        const bool is_qwen_chat = (tok_.find_token("<|im_start|>") >= 0 &&
                                   tok_.find_token("<|im_end|>") >= 0 &&
                                   tok_.find_token("<|message_user|>") < 0);

        std::string prompt;
        if (is_qwen_chat) {
            // Use shared Claude Code normalizer (strips x-anthropic-billing-header & defers volatile system lines
            // to the latest user turn so the static KV prefix stays bit-for-bit cached across turns!)
            const auto * msgs = req.get("messages");
            int last_user_idx = -1;
            if (msgs && msgs->type == Json::Array) {
                for (int i = static_cast<int>(msgs->arr.size()) - 1; i >= 0; --i) {
                    const auto * r = msgs->arr[i].get("role");
                    if (r && r->as_str() == "user") { last_user_idx = i; break; }
                }
            }
            const bool can_defer = (last_user_idx >= 0);
            std::string static_sys, deferred_sys;
            if (const auto * sv = req.get("system")) {
                if (sv->type == Json::Array) {
                    bool any_cached = false;
                    for (const auto & b : sv->arr) if (b.type == Json::Object && b.get("cache_control")) { any_cached = true; break; }
                    for (const auto & b : sv->arr) {
                        std::string raw = (b.type == Json::String) ? b.str : (b.get("text") ? b.get("text")->as_str() : "");
                        if (raw.empty()) continue;
                        bool has_cc = (b.type == Json::Object && b.get("cache_control") != nullptr);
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
                    static_sys = claude_norm::normalize_sys_text(extract_content_text(*sv), deferred_sys, can_defer);
                }
            }
            size_t start_idx = 0;
            if (msgs && msgs->type == Json::Array && !msgs->arr.empty()) {
                const auto * r0 = msgs->arr[0].get("role");
                const std::string rs0 = r0 ? r0->as_str() : "";
                if (rs0 == "system" || rs0 == "developer") {
                    const auto * c0 = msgs->arr[0].get("content");
                    std::string s0 = claude_norm::normalize_sys_text(c0 ? extract_content_text(*c0) : "", deferred_sys, can_defer);
                    if (!s0.empty()) {
                        if (!static_sys.empty()) static_sys += "\n\n";
                        static_sys += s0;
                    }
                    start_idx = 1;
                }
            }
            if (!static_sys.empty()) {
                prompt += "<|im_start|>system\n" + static_sys;
                if (!can_defer && !deferred_sys.empty()) prompt += "\n\n" + deferred_sys;
                prompt += "<|im_end|>\n";
            }
            if (msgs && msgs->type == Json::Array) {
                for (size_t i = start_idx; i < msgs->arr.size(); ++i) {
                    const auto & m = msgs->arr[i];
                    const auto * r = m.get("role");
                    const std::string role = r ? r->as_str() : "user";
                    const auto * c = m.get("content");
                    std::string text = c ? extract_content_text(*c) : "";
                    if (role == "system" || role == "developer") {
                        std::string dummy;
                        text = claude_norm::normalize_sys_text(text, dummy, false);
                        if (text.empty()) continue;
                    }
                    if (static_cast<int>(i) == last_user_idx && !deferred_sys.empty()) {
                        text = deferred_sys + "\n\n" + text;
                    }
                    prompt += "<|im_start|>" + role + "\n" + text + "<|im_end|>\n";
                }
            }
            prompt += "<|im_start|>assistant\n<think>";
            if (zero_effort) {
                prompt += "</think>";
                prefilled_text = true;
            } else {
                prefilled_text = false;
            }
            return prompt;
        }

        bool effort_emitted = false;
        auto emit_effort = [&]() {
            prompt += "<|message_system|><|content_text|>Thinking effort level: ";
            prompt += eff_num;
            prompt += "<|end_message|>";
            effort_emitted = true;
        };

        if (const auto * msgs = req.get("messages"); msgs && msgs->type == Json::Array) {
            for (const auto & m : msgs->arr) {
                const auto * r = m.get("role");
                const std::string role = r ? r->as_str() : "user";
                if (!effort_emitted && role != "system") emit_effort();
                std::string rtok = "<|message_user|>";
                if (role == "assistant") rtok = "<|message_model|>";
                else if (role == "system") rtok = "<|message_system|>";
                else if (role == "tool") rtok = "<|message_tool|>";

                if (role == "assistant") {
                    if (const auto * rc = m.get("reasoning_content"); rc && rc->type == Json::String && !rc->str.empty()) {
                        prompt += rtok + "<|content_thinking|>" + rc->str + "<|end_message|>";
                    }
                }
                const auto * c = m.get("content");
                std::string text = c ? extract_content_text(*c) : "";
                prompt += rtok + "<|content_text|>" + text + "<|end_message|>";
                if (role == "assistant") {
                    prompt += "<|content_model_end_sampling|>";
                }
            }
        }
        if (!effort_emitted) emit_effort();
        prefilled_text = zero_effort;
        if (zero_effort) {
            prompt += "<|message_model|><|content_text|>";
        }
        return prompt;
    }

    int32_t sample_from(const std::vector<float> & logits, float temperature, float top_p,
                        const std::map<int32_t, float> & bias) {
        const int V = engine_.config().n_vocab;

        if (temperature <= 1e-5f) {
            int32_t best = 0;
            float best_v = -1e30f;
            for (int32_t i = 0; i < V; ++i) {
                float v = logits[i];
                if (!bias.empty()) {
                    auto it = bias.find(i);
                    if (it != bias.end()) v += it->second;
                }
                if (v > best_v) { best_v = v; best = i; }
            }
            return best;
        }

        // Top-K=64 pre-filter then temperature + top-p nucleus sampling
        constexpr int K_TOP = 64;
        std::vector<std::pair<float, int32_t>> cand;
        cand.reserve(K_TOP + 1);
        float min_kept = -1e30f;
        for (int32_t i = 0; i < V; ++i) {
            float v = logits[i];
            if (!bias.empty()) {
                auto it = bias.find(i);
                if (it != bias.end()) v += it->second;
            }
            if (static_cast<int>(cand.size()) < K_TOP || v > min_kept) {
                cand.emplace_back(v, i);
                if (static_cast<int>(cand.size()) > K_TOP) {
                    std::sort(cand.begin(), cand.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
                    cand.resize(K_TOP);
                    min_kept = cand.back().first;
                }
            }
        }
        std::sort(cand.begin(), cand.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
        const float max_l = cand[0].first;
        const float inv_t = 1.0f / temperature;
        float sum = 0.0f;
        for (auto & [v, id] : cand) {
            v = std::exp((v - max_l) * inv_t);
            sum += v;
        }
        float cum = 0.0f;
        size_t keep = cand.size();
        for (size_t i = 0; i < cand.size(); ++i) {
            cand[i].first /= sum;
            cum += cand[i].first;
            if (cum >= top_p && i > 0) { keep = i + 1; break; }
        }
        cand.resize(keep);
        float new_sum = 0.0f;
        for (const auto & [p, id] : cand) new_sum += p;
        std::uniform_real_distribution<float> dist(0.0f, new_sum);
        float r = dist(rng_);
        float acc = 0.0f;
        for (const auto & [p, id] : cand) {
            acc += p;
            if (r <= acc) return id;
        }
        return cand.front().second;
    }

    int32_t sample_token(float temperature, float top_p, const std::map<int32_t, float> & bias) {
        return sample_from(engine_.logits(), temperature, top_p, bias);
    }

    // Split complete UTF-8 prefix from any trailing incomplete multi-byte sequence
    static std::string extract_valid_utf8(std::string & pending) {
        size_t n = pending.size();
        if (n == 0) return "";
        size_t cut = n;
        // Check last up to 3 bytes for an incomplete UTF-8 lead byte
        for (size_t back = 1; back <= 3 && back <= n; ++back) {
            unsigned char b = static_cast<unsigned char>(pending[n - back]);
            if ((b & 0xC0) == 0x80) continue; // continuation byte
            size_t expected = 1;
            if ((b & 0xE0) == 0xC0) expected = 2;
            else if ((b & 0xF0) == 0xE0) expected = 3;
            else if ((b & 0xF8) == 0xF0) expected = 4;
            if (back < expected) cut = n - back;
            break;
        }
        std::string ready = pending.substr(0, cut);
        pending.erase(0, cut);
        return ready;
    }

    void handle_completion(int fd, const std::string & body) {
        Json req;
        JsonParser parser(body);
        if (!parser.parse(req) || req.type != Json::Object) {
            send_json(fd, 400, R"({"error":{"message":"Invalid JSON body"}})");
            return;
        }

        std::vector<int32_t> prompt_ids;
        if (const auto * p = req.get("prompt")) {
            if (p->type == Json::Array) {
                prompt_ids.reserve(p->arr.size());
                for (const auto & item : p->arr) {
                    prompt_ids.push_back(static_cast<int32_t>(item.as_num(0)));
                }
            } else if (p->type == Json::String) {
                prompt_ids = tok_.encode(p->str, true);
            }
        }
        if (prompt_ids.empty()) {
            send_json(fd, 400, R"({"error":{"message":"Empty prompt"}})");
            return;
        }

        int n_predict = static_cast<int>(req.get("n_predict")
            ? req.get("n_predict")->as_num(64)
            : (req.get("max_tokens") ? req.get("max_tokens")->as_num(64) : 64));
        if (n_predict < 1) n_predict = 1;
        const bool cache_prompt = req.get("cache_prompt") ? req.get("cache_prompt")->as_bool(true) : true;
        const bool ignore_eos = req.get("ignore_eos") ? req.get("ignore_eos")->as_bool(false) : false;
        const float temperature = static_cast<float>(req.get("temperature") ? req.get("temperature")->as_num(0.0) : 0.0);
        const float top_p = static_cast<float>(req.get("top_p") ? req.get("top_p")->as_num(0.95) : 0.95);

        if (static_cast<int>(prompt_ids.size()) + n_predict > max_ctx_) {
            send_json(fd, 400, R"({"error":{"message":"Prompt + n_predict exceeds loaded context size"}})");
            return;
        }

        size_t cache_n = 0;
        if (cache_prompt &&
            !cached_ids_.empty() &&
            engine_.pos() == static_cast<int>(cached_ids_.size()) &&
            prompt_ids.size() > cached_ids_.size() &&
            std::equal(cached_ids_.begin(), cached_ids_.end(), prompt_ids.begin())) {
            cache_n = cached_ids_.size();
        } else {
            engine_.reset_state();
            cached_ids_.clear();
            suffix_.reset();
            if (eagle_) eagle_->reset();
        }

        using Clock = std::chrono::steady_clock;
        auto tp0 = Clock::now();
        const size_t total_prompt = prompt_ids.size();
        constexpr size_t kPrefillChunk = 64;
        for (size_t i = cache_n; i < total_prompt; ) {
            const size_t chunk = std::min(kPrefillChunk, total_prompt - i);
            const bool is_last_chunk = (i + chunk == total_prompt);
            engine_.step_batch(prompt_ids.data() + i, static_cast<int>(chunk),
                               is_last_chunk ? static_cast<int>(chunk - 1) : static_cast<int>(chunk));
            for (size_t j = 0; j < chunk; ++j) cached_ids_.push_back(prompt_ids[i + j]);
            i += chunk;
        }
        auto tp1 = Clock::now();
        const double prompt_ms = std::max(0.001, std::chrono::duration<double, std::milli>(tp1 - tp0).count());
        const size_t prompt_eval_n = total_prompt - cache_n;
        const double prompt_tps = (prompt_eval_n > 0) ? (prompt_eval_n / (prompt_ms / 1000.0)) : 0.0;

        const std::map<int32_t, float> no_bias;
        const int32_t eos_id = tok_.eos_id();
        const int32_t end_msg = tok_.find_token("<|end_message|>");
        std::string content;
        int predicted_n = 0;

        auto tg0 = Clock::now();
        int32_t next_id = sample_token(temperature, top_p, no_bias);
        while (predicted_n < n_predict && engine_.pos() < max_ctx_ - 1) {
            if (!ignore_eos && (next_id == eos_id || (end_msg >= 0 && next_id == end_msg))) {
                break;
            }
            ++predicted_n;
            content += tok_.decode_piece(next_id);
            if (predicted_n >= n_predict || engine_.pos() >= max_ctx_ - 1) break;
            engine_.step(next_id, true);
            cached_ids_.push_back(next_id);
            next_id = sample_token(temperature, top_p, no_bias);
        }
        auto tg1 = Clock::now();
        const double predicted_ms = std::max(0.001, std::chrono::duration<double, std::milli>(tg1 - tg0).count());
        const double predicted_tps = (predicted_n > 0) ? (predicted_n / (predicted_ms / 1000.0)) : 0.0;

        if (!cache_prompt) {
            engine_.reset_state();
            cached_ids_.clear();
            suffix_.reset();
            if (eagle_) eagle_->reset();
        }

        std::ostringstream oss;
        oss << "{\"content\":\"" << json_escape(content) << "\","
            << "\"timings\":{"
            << "\"prompt_n\":" << prompt_eval_n << ","
            << "\"prompt_ms\":" << prompt_ms << ","
            << "\"prompt_per_second\":" << prompt_tps << ","
            << "\"cache_n\":" << cache_n << ","
            << "\"predicted_n\":" << predicted_n << ","
            << "\"predicted_ms\":" << predicted_ms << ","
            << "\"predicted_per_second\":" << predicted_tps
            << "}}";
        send_json(fd, 200, oss.str());
    }

    void handle_chat_completions(int fd, const std::string & body) {
        Json req;
        JsonParser parser(body);
        if (!parser.parse(req) || req.type != Json::Object) {
            send_json(fd, 400, R"({"error":{"message":"Invalid JSON body"}})");
            return;
        }

        const bool stream = req.get("stream") ? req.get("stream")->as_bool(false) : false;
        const bool return_progress = req.get("return_progress") ? req.get("return_progress")->as_bool(false) : false;
        const float temperature = static_cast<float>(req.get("temperature") ? req.get("temperature")->as_num(0.7) : 0.7);
        const float top_p = static_cast<float>(req.get("top_p") ? req.get("top_p")->as_num(0.95) : 0.95);
        int max_tokens = 4096;
        if (const auto * mt = req.get("max_completion_tokens")) max_tokens = static_cast<int>(mt->as_num(4096));
        else if (const auto * mt = req.get("max_tokens"))       max_tokens = static_cast<int>(mt->as_num(4096));
        if (max_tokens < 1) max_tokens = 1;

        std::map<int32_t, float> logit_bias;
        if (const auto * lb = req.get("logit_bias"); lb && lb->type == Json::Object) {
            for (const auto & [k, v] : lb->obj) {
                logit_bias[std::atoi(k.c_str())] = static_cast<float>(v.as_num(0.0));
            }
        }

        bool prefilled_text = false;
        const std::string prompt = format_inkling_prompt(req, prefilled_text);
        std::vector<int32_t> prompt_ids = tok_.encode(prompt, true);
        if (prompt_ids.empty()) {
            send_json(fd, 400, R"({"error":{"message":"Empty prompt"}})");
            return;
        }
        if (static_cast<int>(prompt_ids.size()) >= max_ctx_ - 4) {
            send_json(fd, 400, R"({"error":{"message":"Prompt exceeds context size"}})");
            return;
        }

        // Send SSE headers immediately if streaming
        if (stream) {
            const std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "Connection: close\r\n\r\n";
            if (!send_str(fd, hdr)) return;
        }

        // Strict prefix KV reuse check (preserves exact shortconv state!)
        size_t cache_n = 0;
        if (!cached_ids_.empty() &&
            engine_.pos() == static_cast<int>(cached_ids_.size()) &&
            prompt_ids.size() > cached_ids_.size() &&
            std::equal(cached_ids_.begin(), cached_ids_.end(), prompt_ids.begin())) {
            cache_n = cached_ids_.size();
        } else {
            engine_.reset_state();
            cached_ids_.clear();
            suffix_.reset();
            if (eagle_) eagle_->reset();
        }

        using Clock = std::chrono::steady_clock;
        auto tp0 = Clock::now();
        const size_t total_prompt = prompt_ids.size();
        // Batched prefill (32 tokens on Qwen4 saves ~50 MiB RssAnon on 12 GB phones; 64 on Inkling2)
        constexpr size_t kPrefillChunk = std::is_same_v<EngineT, Qwen4ExpEngine> ? 32 : 64;
        std::vector<float> prev_h;
        for (size_t i = cache_n; i < total_prompt; ) {
            const size_t chunk = std::min(kPrefillChunk, total_prompt - i);
            const bool is_last_chunk = (i + chunk == total_prompt);
            engine_.step_batch(prompt_ids.data() + i, static_cast<int>(chunk),
                               is_last_chunk ? static_cast<int>(chunk - 1) : static_cast<int>(chunk));
            // Populate EAGLE-3 draft KV cache with exact ground-truth (h[t-1], tok[t]) pairs!
            if (eagle_ && eagle_->loaded() && pool_) {
                const auto & ch = (chunk == 1) ? engine_.batch_hidden() : engine_.chunk_hidden();
                for (size_t j = 0; j < chunk; ++j) {
                    if (!prev_h.empty()) {
                        eagle_->feed_kv(prev_h.data(), prompt_ids[i + j], *pool_);
                    }
                    if (j < ch.size()) prev_h = ch[j];
                    else prev_h = engine_.last_hidden();
                }
            }
            if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                if (q4_df2_ && q4_df2_->loaded()) {
                    if (i == cache_n) {
                        if (cache_n == 0) q4_df2_->reset();
                        else q4_df2_->truncate(static_cast<int>(cache_n));
                    }
                    q4_df2_->update_context(engine_.batch_taps().data(), static_cast<int>(chunk), static_cast<int>(i));
                }
            }
            for (size_t j = 0; j < chunk; ++j) cached_ids_.push_back(prompt_ids[i + j]);
            i += chunk;
            if (stream && return_progress) {
                std::ostringstream ev;
                ev << "data: {\"prompt_progress\":{\"processed\":" << i
                   << ",\"total\":" << total_prompt << "}}\n\n";
                if (!send_str(fd, ev.str())) return;
            }
        }
        auto tp1 = Clock::now();
        const double prompt_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        const int32_t id_model    = tok_.find_token("<|message_model|>");
        const int32_t id_text     = tok_.find_token("<|content_text|>");
        const int32_t id_think    = tok_.find_token("<|content_thinking|>");
        const int32_t id_end_msg  = tok_.find_token("<|end_message|>");
        const int32_t id_im_end   = tok_.find_token("<|im_end|>");
        const int32_t id_q_think  = tok_.find_token("<think>");
        const int32_t id_q_ethink = tok_.find_token("</think>");
        const int32_t id_end_samp = tok_.eos_id();

        bool in_thinking = (!prefilled_text && id_q_think >= 0 && id_im_end >= 0 && id_model < 0);
        bool in_text = prefilled_text;
        std::string full_content, full_reasoning;
        std::string pending_utf8;

        int predicted_n = 0;
        int spec_drafted = 0;
        int spec_accepted = 0;
        auto tg0 = Clock::now();
        int32_t next_id = sample_token(temperature, top_p, logit_bias);
        std::vector<float> cur_hidden = engine_.last_hidden();
        std::vector<float> cur_res_hc;
        if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
            cur_res_hc = engine_.last_res_hc();
            if (q4_mtp_ && q4_mtp_->loaded()) {
                if (cache_n == 0) q4_mtp_->reset();
                else q4_mtp_->truncate_kv(std::max(0, static_cast<int>(cache_n) - 1));
            }
        }

        // Helper to process & emit one accepted token; returns false if generation should stop or client disconnected.
        bool client_ok = true;
        auto emit_accepted = [&](int32_t tok_id, bool & stop_now) -> bool {
            ++predicted_n;
            if (tok_id == id_end_samp || (id_im_end >= 0 && tok_id == id_im_end)) { stop_now = true; return false; }
            bool emit = false;
            stop_now = false;
            if (tok_id == id_model) {
                // channel header start
            } else if ((id_think >= 0 && tok_id == id_think) || (id_q_think >= 0 && tok_id == id_q_think)) {
                in_thinking = true;
                in_text = false;
                pending_utf8.clear();
            } else if ((id_text >= 0 && tok_id == id_text) || (id_q_ethink >= 0 && tok_id == id_q_ethink)) {
                in_thinking = false;
                in_text = true;
                pending_utf8.clear();
            } else if (id_end_msg >= 0 && tok_id == id_end_msg) {
                if (in_text) stop_now = true;
                else in_thinking = false;
            } else {
                if (!in_thinking && !in_text) in_text = true;
                emit = true;
            }
            if (emit) {
                pending_utf8 += tok_.decode_piece(tok_id);
                std::string piece = extract_valid_utf8(pending_utf8);
                if (!piece.empty()) {
                    if (in_thinking) full_reasoning += piece;
                    else full_content += piece;
                    if (stream) {
                        std::ostringstream ev;
                        ev << "data: {\"id\":\"chatcmpl-qc\",\"object\":\"chat.completion.chunk\",\"model\":\""
                           << json_escape(alias_) << "\",\"choices\":[{\"index\":0,\"delta\":{\""
                           << (in_thinking ? "reasoning_content" : "content") << "\":\""
                           << json_escape(piece) << "\"},\"finish_reason\":null}]}\n\n";
                        if (!send_str(fd, ev.str())) { client_ok = false; return false; }
                    }
                }
            }
            return !stop_now;
        };

        // Lossless speculative decoding loop (Native Qwen4 MTP if loaded, EAGLE-3 for Inkling2, else zero-RAM Prompt Lookup!)
        while (predicted_n < max_tokens && client_ok) {
            bool stop_now = false;
            if (!emit_accepted(next_id, stop_now)) {
                if (!client_ok) return;
                if (stop_now && next_id != id_end_samp && engine_.pos() < max_ctx_ - 2) {
                    engine_.step(next_id, false);
                    cached_ids_.push_back(next_id);
                }
                break;
            }
            if (predicted_n >= max_tokens || engine_.pos() >= max_ctx_ - 2) break;

            if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                // Wave 9: Strata-style Suffix-First (Wide-32, O(1)) -> DFlash2 (213 MiB parallel B=8!) -> MTP fallback!
                // Never falls through to Inkling2 path so DeltaNet/PLE state is ALWAYS exact.
                const int base_pos = engine_.pos();
                const int max_rem = std::min(max_tokens - predicted_n, max_ctx_ - 3 - base_pos);
                const bool has_df2 = (q4_df2_ && q4_df2_->loaded());
                const bool has_mtp = (q4_mtp_ && q4_mtp_->loaded());
                int32_t verify[65];
                verify[0] = next_id;
                int n_draft = 0;
                bool used_suffix = false;

                if (spec_k_ > 0 && max_rem > 0) {
                    if (lookup_max_t_ > 0) {
                        const int max_lookup = std::min({63, lookup_max_t_, max_rem});
                        int mlen = 0;
                        const int min_suf = (has_df2 || has_mtp) ? 3 : 4;
                        const int s_n = suffix_.propose(cached_ids_, next_id, max_lookup, verify + 1, &mlen, min_suf);
                        if (s_n > 0 && (!(has_df2 || has_mtp) || (mlen >= 4 && s_n >= 4))) {
                            n_draft = s_n;
                            used_suffix = true;
                        }
                    }
                    if (n_draft == 0 && has_df2) {
                        const int max_d = std::min({q4_df2_->max_drafts(), spec_k_, max_rem});
                        n_draft = q4_df2_->draft(next_id, base_pos, max_d, verify + 1, nullptr, draft_conf_);
                    } else if (n_draft == 0 && has_mtp && base_pos > 0) {
                        const int max_d = std::min({64, spec_k_, max_rem});
                        const float * h_in = cur_res_hc.data();
                        int32_t tok_in = next_id;
                        for (int k = 0; k < max_d; ++k) {
                            float conf = 1.0f;
                            int32_t d = q4_mtp_->step(tok_in, h_in, base_pos - 1 + k, true, &conf);
                            verify[1 + n_draft] = d;
                            ++n_draft;
                            if (k + 1 < max_d && conf < spec_min_p_) break;
                            tok_in = d;
                            h_in = q4_mtp_->last_res_hc().data();
                        }
                    }
                }

                if (n_draft <= 0) {
                    if (has_mtp && base_pos > 0) {
                        q4_mtp_->truncate_kv(base_pos - 1);
                        q4_mtp_->step(next_id, cur_res_hc.data(), base_pos - 1, false);
                    }
                    engine_.step(next_id, true);
                    if (has_df2) q4_df2_->update_context(engine_.last_tap().data(), 1, base_pos);
                    cached_ids_.push_back(next_id);
                    cur_res_hc = engine_.last_res_hc();
                    next_id = sample_token(temperature, top_p, logit_bias);
                    continue;
                }

                const int B = 1 + n_draft;
                engine_.begin_spec_verify(B);
                engine_.step_batch(verify, B, 0);
                cached_ids_.push_back(next_id);
                spec_drafted += n_draft;

                int n_acc = 0;
                int32_t bonus = -1;
                bool ended = false;
                for (int j = 0; j < n_draft; ++j) {
                    int32_t target_tok = sample_from(engine_.batch_logits()[j], temperature, top_p, logit_bias);
                    if (target_tok == verify[1 + j]) {
                        ++n_acc;
                        ++spec_accepted;
                        bool d_stop = false;
                        if (!emit_accepted(verify[1 + j], d_stop)) {
                            engine_.commit_spec_verify(1 + n_acc);
                            if (has_df2) q4_df2_->update_context(engine_.batch_taps().data(), 1 + n_acc, base_pos);
                            cached_ids_.push_back(verify[1 + j]);
                            if (!client_ok) return;
                            ended = true;
                            break;
                        }
                        cached_ids_.push_back(verify[1 + j]);
                        if (predicted_n >= max_tokens || engine_.pos() >= max_ctx_ - 2) {
                            engine_.commit_spec_verify(1 + n_acc);
                            if (has_df2) q4_df2_->update_context(engine_.batch_taps().data(), 1 + n_acc, base_pos);
                            ended = true;
                            break;
                        }
                    } else {
                        bonus = target_tok;
                        break;
                    }
                }
                if (ended) break;
                engine_.commit_spec_verify(1 + n_acc);
                if (has_df2) q4_df2_->update_context(engine_.batch_taps().data(), 1 + n_acc, base_pos);
                if (used_suffix) suffix_.note_accept(n_acc);
                else suffix_.note_accept(0);
                if (has_mtp && base_pos > 0) {
                    if (used_suffix) {
                        q4_mtp_->truncate_kv(base_pos - 1);
                        q4_mtp_->step(verify[0], cur_res_hc.data(), base_pos - 1, false);
                    } else {
                        q4_mtp_->truncate_kv(base_pos);
                    }
                    for (int j = 0; j < n_acc; ++j) {
                        q4_mtp_->step(verify[1 + j], engine_.batch_res_hc()[j].data(), base_pos + j, false);
                    }
                }
                cur_res_hc = engine_.batch_res_hc()[n_acc];
                next_id = (bonus >= 0) ? bonus : sample_from(engine_.batch_logits()[n_draft], temperature, top_p, logit_bias);
                continue;
            }

            // Inkling2 speculative path (EAGLE-3 or O(1) SuffixDrafterV5)
            int32_t draft[6];
            int max_d = std::min({6, spec_k_, max_tokens - predicted_n, max_ctx_ - 3 - engine_.pos()});
            int n_draft = 0;
            bool eagle_step0_committed = false;
            if (max_d > 0 && spec_k_ > 0) {
                if (eagle_ && eagle_->loaded() && pool_) {
                    n_draft = eagle_->propose(cur_hidden.data(), next_id, max_d, draft, *pool_, spec_min_p_);
                    eagle_step0_committed = true;
                } else if (lookup_max_t_ > 0) {
                    n_draft = suffix_.propose(cached_ids_, next_id, std::min(max_d, lookup_max_t_), draft);
                }
            }

            if (n_draft <= 0) {
                if (spec_k_ > 0 && !eagle_step0_committed && eagle_ && eagle_->loaded() && pool_) {
                    eagle_->feed_kv(cur_hidden.data(), next_id, *pool_);
                }
                engine_.step(next_id, true);
                cached_ids_.push_back(next_id);
                cur_hidden = engine_.last_hidden();
                next_id = sample_token(temperature, top_p, logit_bias);
                continue;
            }

            // Batched verification of [next_id, draft[0..n_draft-1]] in ONE forward pass!
            int32_t verify[7];
            verify[0] = next_id;
            for (int j = 0; j < n_draft; ++j) verify[j + 1] = draft[j];
            const int B = n_draft + 1;
            engine_.step_batch(verify, B, /*logits_from=*/0);
            if (!eagle_step0_committed && eagle_ && eagle_->loaded() && pool_) {
                eagle_->feed_kv(cur_hidden.data(), next_id, *pool_);
            }
            cached_ids_.push_back(next_id);
            spec_drafted += n_draft;

            int32_t bonus = -1;
            bool ended = false;
            for (int j = 0; j < n_draft; ++j) {
                int32_t target_tok = sample_from(engine_.batch_logits()[j], temperature, top_p, logit_bias);
                if (target_tok == draft[j]) {
                    ++spec_accepted;
                    if (eagle_ && eagle_->loaded() && pool_) {
                        eagle_->feed_kv(engine_.batch_hidden()[j].data(), draft[j], *pool_);
                    }
                    bool d_stop = false;
                    if (!emit_accepted(draft[j], d_stop)) {
                        if (!client_ok) return;
                        engine_.restore_batch_step(j + 1);
                        cached_ids_.push_back(draft[j]);
                        ended = true;
                        break;
                    }
                    cached_ids_.push_back(draft[j]);
                    if (predicted_n >= max_tokens || engine_.pos() >= max_ctx_ - 2) {
                        engine_.restore_batch_step(j + 1);
                        ended = true;
                        break;
                    }
                } else {
                    // Rollback exact shortconv + pos to after verify[j] (accepted tokens only!)
                    engine_.restore_batch_step(j);
                    cur_hidden = engine_.batch_hidden()[j];
                    bonus = target_tok;
                    break;
                }
            }
            if (ended) break;
            if (bonus >= 0) {
                next_id = bonus;
            } else {
                // ALL n_draft tokens accepted! Sample bonus token from position n_draft!
                cur_hidden = engine_.batch_hidden()[n_draft];
                next_id = sample_from(engine_.batch_logits()[n_draft], temperature, top_p, logit_bias);
            }
        }

        auto tg1 = Clock::now();
        const double gen_s = std::max(1e-6, std::chrono::duration<double>(tg1 - tg0).count());
        const double tps = predicted_n / gen_s;
        const char * fin_reason = (predicted_n >= max_tokens) ? "length" : "stop";
        const int pp_n = static_cast<int>(total_prompt - cache_n);
        const double pp_tps = (prompt_ms > 0.0) ? (pp_n * 1000.0 / prompt_ms) : 0.0;
        std::printf("[http] POST /v1/chat/completions | in=%zu (reuse=%zu, pp=%d @ %.1f t/s) | out=%d/%d @ %.1f t/s | spec=%d/%d | finish=%s\n",
                    static_cast<size_t>(total_prompt), static_cast<size_t>(cache_n), pp_n, pp_tps,
                    predicted_n, max_tokens, tps, spec_accepted, spec_drafted, fin_reason);
        std::fflush(stdout);

        if (stream) {
            std::ostringstream fin;
            fin << "data: {\"id\":\"chatcmpl-qc\",\"object\":\"chat.completion.chunk\",\"model\":\""
                << json_escape(alias_) << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << fin_reason << "\"}],"
                << "\"usage\":{\"prompt_tokens\":" << total_prompt << ",\"completion_tokens\":" << predicted_n
                << ",\"total_tokens\":" << (total_prompt + predicted_n) << "},"
                << "\"timings\":{\"prompt_n\":" << pp_n
                << ",\"prompt_ms\":" << prompt_ms
                << ",\"cache_n\":" << cache_n
                << ",\"predicted_n\":" << predicted_n
                << ",\"predicted_per_second\":" << tps
                << ",\"spec_drafted\":" << spec_drafted
                << ",\"spec_accepted\":" << spec_accepted << "}}\n\n"
                << "data: [DONE]\n\n";
            send_str(fd, fin.str());
        } else {
            std::ostringstream resp;
            resp << "{\"id\":\"chatcmpl-qc\",\"object\":\"chat.completion\",\"model\":\""
                 << json_escape(alias_) << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                 << json_escape(full_content) << "\"";
            if (!full_reasoning.empty()) {
                resp << ",\"reasoning_content\":\"" << json_escape(full_reasoning) << "\"";
            }
            resp << "},\"finish_reason\":\"" << fin_reason << "\"}],"
                 << "\"usage\":{\"prompt_tokens\":" << total_prompt << ",\"completion_tokens\":" << predicted_n
                 << ",\"total_tokens\":" << (total_prompt + predicted_n) << "},"
                 << "\"timings\":{\"prompt_n\":" << pp_n
                 << ",\"prompt_ms\":" << prompt_ms
                 << ",\"cache_n\":" << cache_n
                 << ",\"predicted_n\":" << predicted_n
                 << ",\"predicted_per_second\":" << tps
                 << ",\"spec_drafted\":" << spec_drafted
                 << ",\"spec_accepted\":" << spec_accepted << "}}";
            send_json(fd, 200, resp.str());
        }
    }

    void handle_client(int fd) {
        std::string method, target, body;
        std::map<std::string, std::string> headers;
        if (!read_http_request(fd, method, target, headers, body)) return;

        const std::string path = target.substr(0, target.find('?'));
        if (method == "GET" && path == "/health") {
            send_json(fd, 200, R"({"status":"ok"})");
            return;
        }
        if (!authorized(headers)) {
            send_json(fd, 401, R"({"error":{"message":"Unauthorized"}})");
            return;
        }

        if (method == "GET" && (path == "/v1/models" || path == "/models")) {
            std::ostringstream oss;
            oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(alias_)
                << "\",\"object\":\"model\",\"owned_by\":\"llamacpp\",\"supports_vision\":false}]}";
            send_json(fd, 200, oss.str());
            return;
        }
        if (method == "GET" && path == "/props") {
            std::ostringstream oss;
            oss << "{\"default_generation_settings\":{\"n_ctx\":" << max_ctx_ << "},"
                << "\"chat_template\":\"" << json_escape(tok_.chat_template()) << "\","
                << "\"chat_template_caps\":{\"supports_reasoning_effort\":true,"
                << "\"reasoning_effort_levels\":[\"none\",\"minimal\",\"low\",\"medium\",\"high\",\"xhigh\"]},"
                << "\"modalities\":{\"vision\":false}}";
            send_json(fd, 200, oss.str());
            return;
        }
        if (method == "POST" && path == "/tokenize") {
            Json req;
            JsonParser p(body);
            if (!p.parse(req)) { send_json(fd, 400, R"({"error":{"message":"Invalid JSON"}})"); return; }
            const std::string content = req.get("content") ? req.get("content")->as_str() : "";
            const bool parse_sp = req.get("parse_special") ? req.get("parse_special")->as_bool(true) : true;
            auto ids = tok_.encode(content, parse_sp);
            std::ostringstream oss;
            oss << "{\"tokens\":[";
            for (size_t i = 0; i < ids.size(); ++i) oss << (i ? "," : "") << ids[i];
            oss << "]}";
            send_json(fd, 200, oss.str());
            return;
        }
        if (method == "POST" && path.rfind("/slots/", 0) == 0) {
            if (target.find("action=erase") != std::string::npos) {
                engine_.reset_state();
                cached_ids_.clear();
                suffix_.reset();
                send_json(fd, 200, R"({"n_erased":1})");
            } else if (target.find("action=save") != std::string::npos) {
                Json req;
                JsonParser p(body);
                std::string fname = (p.parse(req) && req.get("filename")) ? req.get("filename")->as_str() : "";
                if (slot_save_path_.empty() || !is_safe_filename(fname)) {
                    send_json(fd, 200, R"({"n_saved":0})");
                } else {
                    const std::string full = slot_save_path_ + "/" + fname;
                    const bool ok = engine_.save_slot(full, cached_ids_);
                    std::ostringstream oss;
                    oss << "{\"n_saved\":" << (ok ? engine_.pos() : 0) << "}";
                    send_json(fd, 200, oss.str());
                }
            } else if (target.find("action=restore") != std::string::npos) {
                Json req;
                JsonParser p(body);
                std::string fname = (p.parse(req) && req.get("filename")) ? req.get("filename")->as_str() : "";
                if (slot_save_path_.empty() || !is_safe_filename(fname)) {
                    send_json(fd, 200, R"({"n_restored":0})");
                } else {
                    const std::string full = slot_save_path_ + "/" + fname;
                    const bool ok = engine_.restore_slot(full, cached_ids_);
                    if (ok) suffix_.reset();
                    std::ostringstream oss;
                    oss << "{\"n_restored\":" << (ok ? engine_.pos() : 0) << "}";
                    send_json(fd, 200, oss.str());
                }
            } else {
                send_json(fd, 200, R"({})");
            }
            return;
        }
        if (method == "POST" && (path == "/completion" || path == "/v1/completions")) {
            handle_completion(fd, body);
            return;
        }
        if (method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")) {
            handle_chat_completions(fd, body);
            return;
        }
        send_json(fd, 404, R"({"error":{"message":"Not found"}})");
    }
};

} // namespace qc
