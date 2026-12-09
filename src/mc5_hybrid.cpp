// ============================================================================
// MC5 v5 Hybrid Engine: Hexagon v81 NPU (HMX) -> Adreno 840 GPU (OpenCL) -> CPU
//
// Targets: Prefill >= 1,000 tok/s | Decode >= 60 tok/s (Speculative) | Tight RAM
// Supports: OpenAI (/v1/chat/completions) & Anthropic (/v1/messages) HTTP API
// ============================================================================
#include "mc5_format.h"
#include "mc5_kernels.h"
#include "mc5_attn_i8mm.h"
#include "mc5_htp.h"
#include "mc5_opencl.h"
#include "mc5_server.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <thread>
#include <atomic>
#include <functional>
#include <fcntl.h>
#include <unistd.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/resource.h>

static double now_s() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static size_t get_vm_rss_mb() {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256]; size_t kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) { sscanf(line + 6, "%zu", &kb); break; }
    }
    fclose(f);
    return kb / 1024;
}

static long get_majflt() {
    struct rusage ru; getrusage(RUSAGE_SELF, &ru); return ru.ru_majflt;
}

// ============================================================================
// Polite Daily-Driver Thread Pool (Leaves Prime Cores Free for Android UI!)
// Short 1500-yield burst spin -> condvar sleep (0.0% idle CPU, zero UI lag!)
// ============================================================================
struct ThreadPool {
    static constexpr int MAX_W = 8;
    // Use efficiency/mid cores (0..5) FIRST so prime cores (6..7) stay free for daily apps!
    const int cpu_map[MAX_W] = {0, 1, 2, 3, 4, 5, 6, 7};
    int n_workers = 4;

    std::thread threads[MAX_W];
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<uint64_t> gen{0};
    std::atomic<int> active_n{0};
    std::atomic<int> done_cnt{0};
    std::atomic<bool> stop{false};
    std::atomic<bool> in_burst{false}; // true during forward(): low-latency wakeup; false idle: 0.0% CPU condvar sleep!
    std::function<void(int, int)> cur_fn;

    void begin_burst() {
        {
            std::lock_guard<std::mutex> lk(mu);
            in_burst.store(true, std::memory_order_release);
        }
        cv.notify_all();
    }
    void end_burst() {
        in_burst.store(false, std::memory_order_release);
    }

    void init(int nw, bool pin_mid_cores = true) {
        n_workers = std::max(1, std::min(MAX_W, nw));
        if (pin_mid_cores && n_workers <= 6) {
            // Keep prime cores (6..7) 100% free for Android UI & daily apps!
            cpu_set_t set; CPU_ZERO(&set);
            for (int c = 0; c < 6; c++) CPU_SET(c, &set);
            sched_setaffinity(0, sizeof(set), &set);
        }
        for (int i = 1; i < n_workers; i++) {
            threads[i] = std::thread([this, i, pin_mid_cores]() {
                if (pin_mid_cores && n_workers <= 6) {
                    cpu_set_t s; CPU_ZERO(&s);
                    for (int c = 0; c < 6; c++) CPU_SET(c, &s);
                    sched_setaffinity(0, sizeof(s), &s);
                }
                uint64_t my_gen = 0;
                while (!stop.load(std::memory_order_relaxed)) {
                    uint64_t g = gen.load(std::memory_order_acquire);
                    if (g == my_gen) {
                        int spins = in_burst.load(std::memory_order_relaxed) ? 300000 : 500;
                        for (int k = 0; k < spins; k++) {
                            if (gen.load(std::memory_order_acquire) != my_gen) break;
                            __asm__ volatile("yield");
                        }
                        if (gen.load(std::memory_order_acquire) == my_gen) {
                            if (in_burst.load(std::memory_order_relaxed)) { sched_yield(); continue; }
                            std::unique_lock<std::mutex> lk(mu);
                            cv.wait(lk, [&]() {
                                return gen.load(std::memory_order_acquire) != my_gen ||
                                       in_burst.load(std::memory_order_acquire) ||
                                       stop.load(std::memory_order_relaxed);
                            });
                            if (stop.load(std::memory_order_acquire)) break;
                            continue;
                        }
                        g = gen.load(std::memory_order_acquire);
                    }
                    my_gen = g;
                    if (stop.load(std::memory_order_acquire)) break;
                    int an = active_n.load(std::memory_order_relaxed);
                    if (i < an) {
                        cur_fn(i, an);
                        done_cnt.fetch_add(1, std::memory_order_release);
                    }
                }
            });
        }
    }

    void run(int nw, const std::function<void(int, int)> &fn) {
        nw = std::min(nw, n_workers);
        if (nw <= 1) { fn(0, 1); return; }
        cur_fn = fn;
        active_n.store(nw, std::memory_order_relaxed);
        done_cnt.store(0, std::memory_order_release);
        if (!in_burst.load(std::memory_order_relaxed)) {
            { std::lock_guard<std::mutex> lk(mu); gen.fetch_add(1, std::memory_order_release); }
            cv.notify_all();
        } else {
            gen.fetch_add(1, std::memory_order_release);
        }
        fn(0, nw);
        while (done_cnt.load(std::memory_order_acquire) < nw - 1) __asm__ volatile("yield");
    }

    void run_all(const std::function<void(int, int)> &fn) { run(n_workers, fn); }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop.store(true, std::memory_order_release);
            gen.fetch_add(1, std::memory_order_release);
        }
        cv.notify_all();
        for (int i = 1; i < n_workers; i++) if (threads[i].joinable()) threads[i].join();
    }
};

// ============================================================================
// Embedded GPT-2 Byte-Level BPE Tokenizer
// ============================================================================
struct BpeTokenizer {
    std::vector<std::string> vocab;
    std::vector<int32_t> token_types;
    std::unordered_map<std::string, int> tok2id;
    std::unordered_map<std::string, int> merge_rank;
    std::vector<std::pair<std::string, int>> special_tokens;
    std::string byte_to_utf8[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte;

    void init_byte_maps() {
        auto is_direct = [](int b) { return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255); };
        auto cp_to_utf8 = [](uint32_t cp) {
            std::string s;
            if (cp < 0x80) s.push_back((char)cp);
            else if (cp < 0x800) { s.push_back((char)(0xC0 | (cp >> 6))); s.push_back((char)(0x80 | (cp & 0x3F))); }
            else { s.push_back((char)(0xE0 | (cp >> 12))); s.push_back((char)(0x80 | ((cp >> 6) & 0x3F))); s.push_back((char)(0x80 | (cp & 0x3F))); }
            return s;
        };
        int n = 0;
        for (int b = 0; b < 256; b++) {
            uint32_t cp = is_direct(b) ? (uint32_t)b : (uint32_t)(256 + n++);
            byte_to_utf8[b] = cp_to_utf8(cp);
            utf8_to_byte[byte_to_utf8[b]] = (uint8_t)b;
        }
    }

    void load(const uint8_t *blob) {
        init_byte_maps();
        size_t pos = 0;
        auto rd32 = [&]() { uint32_t v; memcpy(&v, blob + pos, 4); pos += 4; return v; };
        uint32_t nv = rd32(), nm = rd32();
        vocab.resize(nv); token_types.resize(nv); tok2id.reserve(nv * 2);
        for (uint32_t i = 0; i < nv; i++) {
            uint32_t l = rd32();
            token_types[i] = (int32_t)rd32();
            vocab[i].assign((const char *)(blob + pos), l);
            pos += l;
            tok2id[vocab[i]] = (int)i;
            if ((token_types[i] == 3 || token_types[i] == 4) && !vocab[i].empty())
                special_tokens.push_back({vocab[i], (int)i});
        }
        std::sort(special_tokens.begin(), special_tokens.end(),
                  [](const auto &a, const auto &b) { return a.first.size() > b.first.size(); });
        merge_rank.reserve(nm * 2);
        for (uint32_t i = 0; i < nm; i++) {
            uint32_t l = rd32();
            merge_rank[std::string((const char *)(blob + pos), l)] = (int)i;
            pos += l;
        }
    }

    void encode_chunk(const std::string &chunk, std::vector<int> &out) const {
        if (chunk.empty()) return;
        std::vector<std::string> syms; syms.reserve(chunk.size());
        for (unsigned char c : chunk) syms.push_back(byte_to_utf8[c]);
        while (syms.size() > 1) {
            int best_rank = 1e9, best_idx = -1;
            for (size_t i = 0; i + 1 < syms.size(); i++) {
                auto it = merge_rank.find(syms[i] + " " + syms[i + 1]);
                if (it != merge_rank.end() && it->second < best_rank) { best_rank = it->second; best_idx = (int)i; }
            }
            if (best_idx < 0) break;
            syms[best_idx] += syms[best_idx + 1];
            syms.erase(syms.begin() + best_idx + 1);
        }
        for (const auto &s : syms) { auto it = tok2id.find(s); if (it != tok2id.end()) out.push_back(it->second); }
    }

    static inline uint32_t next_utf8_cp(const std::string &s, size_t pos, size_t end, size_t &len) {
        unsigned char c = (unsigned char)s[pos];
        if (c < 0x80) { len = 1; return c; }
        if ((c & 0xE0) == 0xC0 && pos + 1 < end) { len = 2; return ((c & 0x1F) << 6) | ((unsigned char)s[pos+1] & 0x3F); }
        if ((c & 0xF0) == 0xE0 && pos + 2 < end) { len = 3; return ((c & 0x0F) << 12) | (((unsigned char)s[pos+1] & 0x3F) << 6) | ((unsigned char)s[pos+2] & 0x3F); }
        if ((c & 0xF8) == 0xF0 && pos + 3 < end) { len = 4; return ((c & 0x07) << 18) | (((unsigned char)s[pos+1] & 0x3F) << 12) | (((unsigned char)s[pos+2] & 0x3F) << 6) | ((unsigned char)s[pos+3] & 0x3F); }
        len = 1; return c;
    }
    static inline bool is_cp_letter(uint32_t cp) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
        if (cp < 0xC0) return false;
        if ((cp >= 0x2000 && cp <= 0x206F) || (cp >= 0x3000 && cp <= 0x303F) || (cp >= 0xFF00 && cp <= 0xFF0F) ||
            (cp >= 0xFF1A && cp <= 0xFF20) || (cp >= 0xFF3B && cp <= 0xFF40) || (cp >= 0xFF5B && cp <= 0xFF65)) return false;
        return true;
    }
    static inline bool is_cp_digit(uint32_t cp) { return cp >= '0' && cp <= '9'; }
    static inline bool is_cp_space(uint32_t cp) { return cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n' || cp == '\v' || cp == '\f'; }
    static inline bool is_cp_nl(uint32_t cp) { return cp == '\r' || cp == '\n'; }

    // Standard cl100k / Llama-3 / MiniCPM5 pre-tokenizer (exact \p{N}{1,3}, contractions, indent, newlines!)
    void pretokenize_and_encode(const std::string &text, size_t cur, size_t end, std::vector<int> &out) const {
        while (cur < end) {
            // 1. English contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (text[cur] == '\'' && cur + 1 < end) {
                char c1 = (char)tolower((unsigned char)text[cur + 1]);
                char c2 = (cur + 2 < end) ? (char)tolower((unsigned char)text[cur + 2]) : 0;
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    encode_chunk(text.substr(cur, 2), out); cur += 2; continue;
                }
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    encode_chunk(text.substr(cur, 3), out); cur += 3; continue;
                }
            }
            size_t l0 = 0; uint32_t cp0 = next_utf8_cp(text, cur, end, l0);

            // 2. [^\r\n\p{L}\p{N}]?\p{L}+
            if (is_cp_letter(cp0)) {
                size_t e = cur + l0;
                while (e < end) { size_t ln = 0; if (!is_cp_letter(next_utf8_cp(text, e, end, ln))) break; e += ln; }
                encode_chunk(text.substr(cur, e - cur), out); cur = e; continue;
            }
            if (!is_cp_nl(cp0) && !is_cp_digit(cp0) && cur + l0 < end) {
                size_t l1 = 0; uint32_t cp1 = next_utf8_cp(text, cur + l0, end, l1);
                if (is_cp_letter(cp1)) {
                    size_t e = cur + l0 + l1;
                    while (e < end) { size_t ln = 0; if (!is_cp_letter(next_utf8_cp(text, e, end, ln))) break; e += ln; }
                    encode_chunk(text.substr(cur, e - cur), out); cur = e; continue;
                }
            }

            // 3. \p{N}{1,3} (critical: splits 8080 -> 808+0, 1048576 -> 104+857+6!)
            if (is_cp_digit(cp0)) {
                size_t e = cur + l0; int cnt = 1;
                while (e < end && cnt < 3) { size_t ln = 0; if (!is_cp_digit(next_utf8_cp(text, e, end, ln))) break; e += ln; cnt++; }
                encode_chunk(text.substr(cur, e - cur), out); cur = e; continue;
            }

            // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
            bool opt_sp = (cp0 == ' ' && cur + 1 < end);
            size_t p = opt_sp ? (cur + 1) : cur;
            size_t lp = 0; uint32_t cpp = next_utf8_cp(text, p, end, lp);
            if (!is_cp_space(cpp) && !is_cp_letter(cpp) && !is_cp_digit(cpp)) {
                size_t e = p + lp;
                while (e < end) {
                    size_t ln = 0; uint32_t cp = next_utf8_cp(text, e, end, ln);
                    if (is_cp_space(cp) || is_cp_letter(cp) || is_cp_digit(cp)) break;
                    e += ln;
                }
                while (e < end && (text[e] == '\r' || text[e] == '\n')) e++;
                encode_chunk(text.substr(cur, e - cur), out); cur = e; continue;
            }

            // 5. \s*[\r\n]+ | \s+(?!\S) | \s+
            if (is_cp_space(cp0)) {
                size_t e = cur;
                while (e < end && is_cp_space((unsigned char)text[e]) && !is_cp_nl((unsigned char)text[e])) e++;
                if (e < end && is_cp_nl((unsigned char)text[e])) {
                    while (e < end && is_cp_nl((unsigned char)text[e])) e++;
                    encode_chunk(text.substr(cur, e - cur), out); cur = e; continue;
                }
                // Horizontal whitespace only: leave last single ' ' to attach to following letter/punct (NOT digit!)
                if (e - cur > 1 && e < end && !is_cp_digit((unsigned char)text[e])) e--;
                encode_chunk(text.substr(cur, e - cur), out); cur = e; continue;
            }

            encode_chunk(text.substr(cur, l0), out); cur += l0;
        }
    }

    std::vector<int> encode(const std::string &text) const {
        std::vector<int> out; size_t pos = 0;
        while (pos < text.size()) {
            bool matched = false;
            for (const auto &sp : special_tokens) {
                if (text.compare(pos, sp.first.size(), sp.first) == 0) {
                    out.push_back(sp.second); pos += sp.first.size(); matched = true; break;
                }
            }
            if (matched) continue;
            size_t next_sp = text.size();
            for (const auto &sp : special_tokens) {
                size_t p = text.find(sp.first, pos);
                if (p != std::string::npos && p < next_sp) next_sp = p;
            }
            pretokenize_and_encode(text, pos, next_sp, out);
            pos = next_sp;
        }
        return out;
    }

    std::string decode_token(int id) const {
        if (id < 0 || id >= (int)vocab.size()) return "";
        if (token_types[id] == 3 || token_types[id] == 4) return vocab[id];
        const std::string &s = vocab[id];
        std::string out;
        for (size_t i = 0; i < s.size(); ) {
            unsigned char c = (unsigned char)s[i];
            size_t clen = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
            if (i + clen > s.size()) clen = 1;
            auto it = utf8_to_byte.find(s.substr(i, clen));
            if (it != utf8_to_byte.end()) out.push_back((char)it->second);
            else out += s.substr(i, clen);
            i += clen;
        }
        return out;
    }
};

// ============================================================================
// Explicit Per-Layer LRU Expert Cache
// ============================================================================
struct ExpertCache {
    int n_moe_layers = 0, n_experts = 160, slots_per_layer = 0, fd = -1;
    uint64_t off_experts = 0, rel_layer[64]{}, stride_layer[64]{};
    uint8_t *pool[64]{};
    std::vector<int> slot_to_exp, exp_to_slot;
    std::vector<uint64_t> lru_ts;
    uint64_t tick = 0;
    std::atomic<uint64_t> hits{0}, misses{0};

    void init(int fd_, const Mc5Header &hdr, int slots) {
        fd = fd_; n_moe_layers = (int)(hdr.n_layers - hdr.n_dense_layers);
        n_experts = (int)hdr.n_experts; slots_per_layer = slots; off_experts = hdr.off_experts;
        if (slots <= 0) return;
        size_t total = 0;
        for (int ml = 0; ml < n_moe_layers; ml++) {
            int l = ml + (int)hdr.n_dense_layers;
            rel_layer[ml] = hdr.rel_layer_experts[l]; stride_layer[ml] = hdr.layer_exp_stride[l];
            size_t lsz = (size_t)slots * stride_layer[ml];
            if (posix_memalign((void **)&pool[ml], 4096, lsz) != 0) { fprintf(stderr, "OOM cache!\n"); exit(1); }
            total += lsz;
        }
        slot_to_exp.assign((size_t)n_moe_layers * slots, -1);
        exp_to_slot.assign((size_t)n_moe_layers * n_experts, -1);
        lru_ts.assign((size_t)n_moe_layers * slots, 0);
        printf("[cache] Explicit LRU pool: %d slots/layer = %.1f MB\n", slots, total / 1e6);
    }

    void fetch_layer(int ml, const int *eids, int n_eids, const uint8_t **ptrs, ThreadPool &tp) {
        struct Miss { int idx, eid, slot; };
        Miss miss_list[256]; int n_miss = 0;
        int *e2s = exp_to_slot.data() + (size_t)ml * n_experts;
        int *s2e = slot_to_exp.data() + (size_t)ml * slots_per_layer;
        uint64_t *ts = lru_ts.data() + (size_t)ml * slots_per_layer;
        uint8_t *lpool = pool[ml]; size_t st = (size_t)stride_layer[ml];
        uint64_t cur_t = ++tick;
        for (int i = 0; i < n_eids; i++) {
            int e = eids[i], s = e2s[e];
            if (s >= 0) { ts[s] = cur_t; ptrs[i] = lpool + (size_t)s * st; hits.fetch_add(1, std::memory_order_relaxed); }
            else miss_list[n_miss++] = {i, e, -1};
        }
        if (n_miss == 0) return;
        for (int m = 0; m < n_miss; m++) {
            int best_s = 0; uint64_t best_t = UINT64_MAX;
            for (int s = 0; s < slots_per_layer; s++) {
                if (s2e[s] < 0) { best_s = s; break; }
                if (ts[s] < best_t) { best_t = ts[s]; best_s = s; }
            }
            if (s2e[best_s] >= 0) e2s[s2e[best_s]] = -1;
            s2e[best_s] = miss_list[m].eid; e2s[miss_list[m].eid] = best_s;
            ts[best_s] = cur_t; miss_list[m].slot = best_s;
            ptrs[miss_list[m].idx] = lpool + (size_t)best_s * st;
            misses.fetch_add(1, std::memory_order_relaxed);
        }
        uint64_t base_off = off_experts + rel_layer[ml];
        std::atomic<int> next_m{0};
        tp.run_all([&](int, int) {
            while (true) {
                int k = next_m.fetch_add(1, std::memory_order_relaxed);
                if (k >= n_miss) break;
                uint8_t *dst = lpool + (size_t)miss_list[k].slot * st;
                uint64_t off = base_off + (uint64_t)miss_list[k].eid * st;
                size_t got = 0;
                while (got < st) {
                    ssize_t r = pread(fd, dst + got, st - got, (off_t)(off + got));
                    if (r <= 0) { perror("pread"); exit(1); }
                    got += (size_t)r;
                }
            }
        });
    }
    ~ExpertCache() { for (int i = 0; i < 64; i++) free(pool[i]); }
};

struct LayerDensePtrs {
    const float   *attn_norm;
    const uint8_t *attn_q, *attn_k, *attn_v, *attn_gate, *attn_o;
    const float   *ffn_norm;
    const uint8_t *ffn_gate, *ffn_up, *ffn_down;
    const float   *router_w, *router_bias;
    const uint8_t *sh_gate, *sh_up, *sh_down;
};

struct WorkerScratch {
    int cap_b = 0;
    std::vector<int8_t> exq, xpack, hq;
    std::vector<float>  exs, exsum, gt, ut, ot, hs, hsum;
    std::vector<float>  moe_acc;
    void init(int init_b, int max_acc_b, int D, int F) {
        moe_acc.resize((size_t)max_acc_b * D);
        ensure(init_b, D, F);
    }
    void ensure(int need_b, int D, int F) {
        if (need_b <= cap_b) return;
        cap_b = (need_b + 31) / 32 * 32;
        exq.resize((size_t)cap_b * D); xpack.resize((size_t)cap_b * D); hq.resize((size_t)cap_b * F);
        exs.resize(cap_b, 0.0f); exsum.resize(cap_b, 0.0f);
        gt.resize((size_t)cap_b * F); ut.resize((size_t)cap_b * F); ot.resize((size_t)cap_b * D);
        hs.resize(cap_b, 0.0f); hsum.resize(cap_b, 0.0f);
    }
};

// ============================================================================
// MC5 v5 Hybrid Engine: Hexagon v81 HMX + Adreno 840 OpenCL + ARMv8.6 I8MM/NEON
// ============================================================================
struct Mc5HybridEngine {
    Mc5Header hdr{};
    BpeTokenizer tok;
    ExpertCache ecache;
    mc5_htp::HtpEngine htp;
    mc5_cl::OpenClGpu  gpu;

    int fd = -1;
    uint8_t *file_map = nullptr;
    size_t file_size = 0;

    const uint8_t *embd_base = nullptr;
    size_t embd_row_stride = 0;
    const uint8_t *dense_base = nullptr;
    const uint8_t *experts_base = nullptr;
    const float   *output_norm = nullptr;
    const uint8_t *lm_head = nullptr;
    LayerDensePtrs layers[64];

    std::vector<float> rope_cos, rope_sin;
    int rope_len = 0;
    int max_ctx = 4096;
    int max_batch = 3072;
    mc5_kv::KvType kv_type = mc5_kv::KV_Q8Q4;
    int kv_max_slots = 4;
    int kv_max_mb = 1536;
    mc5_kv::KvSlotPool kv_pool;

    void ensure_rope(int need_ctx) {
        if (need_ctx <= rope_len) return;
        int new_len = std::min(max_ctx, std::max(need_ctx, std::max(16384, rope_len * 2)));
        int half = hdr.head_dim / 2;
        rope_cos.resize((size_t)new_len * half);
        rope_sin.resize((size_t)new_len * half);
        for (int i = 0; i < half; i++) {
            float inv_f = 1.0f / powf(hdr.rope_freq_base, (float)(2 * i) / (float)hdr.head_dim);
            for (int pos = rope_len; pos < new_len; pos++) {
                float ang = (float)pos * inv_f;
                rope_cos[(size_t)pos * half + i] = cosf(ang);
                rope_sin[(size_t)pos * half + i] = sinf(ang);
            }
        }
        rope_len = new_len;
    }

    // Dynamic multi-slot KV interface used by mc5_server.h
    std::pair<int, int> select_kv_slot(const std::vector<int> &new_tokens) { return kv_pool.select_slot(new_tokens); }
    std::vector<int> &active_kv_tokens() { return kv_pool.active_tokens(); }
    int kv_slot_count() const { return kv_pool.num_slots(); }
    double kv_used_mb() const { return (double)kv_pool.total_committed_bytes() / (1024.0 * 1024.0); }
    double kv_max_pool_mb() const { return kv_pool.max_pool_mb(); }
    void release_kv_from(int keep_pos) { if (kv_pool.num_slots() > 0) kv_pool.active_kv().release_from(keep_pos); }

    // Safe chunk size for long contexts (keeps HTP0 attention mask Mt <= 64 MB all the way to 128K!)
    int safe_prefill_chunk(int off, int rem) const {
        int cap = max_batch;
        if (off > 0) {
            int by_mask = 32000000 / std::max(1, off + 512);
            by_mask = std::max(256, (by_mask & ~31));
            cap = std::min(cap, by_mask);
        }
        return std::min(cap, rem);
    }

    // Compact RAM-resident copies of tiny FP32 norms + router weights (~36 MB),
    // allowing us to MADV_DONTNEED the entire 640 MB dense_base host page cache!
    std::vector<float> host_fp32_params;
    // Optional RAM-resident MoE layers (immune to ColorOS file page-cache shrinking!)
    std::vector<uint8_t> ram_experts;
    const uint8_t *layer_exp_ptr[64]{};
    int ram_mb_budget = 3450; // default: fits all 27L of q2_rht (~3.35 GB) with 0 majflt! Use --ram-mb 2200 for ultra-tight RAM.

    // Reusable activation arenas
    std::vector<float>  act_x, act_norm, act_rot, act_q, act_k, act_v, act_gate, act_attn, act_ff1, act_ff2, act_moe, act_logits, act_rlogits;
    std::vector<int8_t> norm_xq;
    std::vector<float>  norm_xs, norm_xsum;

    // MoE routing buckets
    std::vector<int>   exp_cnt, exp_tok_ids, tok_k, tok_eids;
    std::vector<float> exp_tok_w, tok_ew;
    WorkerScratch      wscratch[8];
    WorkerScratch      gpu_scratch;

    int active_topk = 16;
    float exp_mass_thresh = 1.0f;
    float npu_moe_frac = 0.85f; // 85% (~136 experts) -> Hexagon HMX, 15% (~24 experts) -> Adreno 840 GPU concurrently!
    bool use_gpu = true;
    int pin_layers = -1; // -1 = auto (~2.35 GB pinned in RAM; tail layers MADV_DONTNEED to prevent LRU thrash!)
    std::string dec_moe_dev = "gpu"; // "gpu" (0% CPU!), "npu-gpu" (0% CPU!), or "cpu"
    int n_threads = 4;
    mc5_htp::AsyncRunner gpu_worker;

    // Saved load parameters for zero-power idle unload + transparent auto-reload
    bool tp_inited = false;
    bool loaded = false;
    std::string saved_path, saved_htp_lib;
    int saved_cache_slots = 0, saved_pin_layers = -1;
    bool saved_preload = true, saved_use_gpu = false;

    // ThreadPool LAST so it stops FIRST on destruction
    ThreadPool tp;

    double t_dense = 0, t_attn = 0, t_moe = 0, t_lmhead = 0;

    bool is_loaded() const { return loaded; }

    void unload() {
        if (!loaded) return;
        gpu_worker.shutdown();
        htp.shutdown();
        kv_pool.destroy();
        std::vector<uint8_t>().swap(ram_experts);
        std::vector<float>().swap(host_fp32_params);
        std::vector<float>().swap(rope_cos);
        std::vector<float>().swap(rope_sin);
        rope_len = 0;
        std::vector<float>().swap(act_x);     std::vector<float>().swap(act_norm);
        std::vector<float>().swap(act_rot);   std::vector<float>().swap(act_q);
        std::vector<float>().swap(act_k);     std::vector<float>().swap(act_v);
        std::vector<float>().swap(act_gate);  std::vector<float>().swap(act_attn);
        std::vector<float>().swap(act_ff1);   std::vector<float>().swap(act_ff2);
        std::vector<float>().swap(act_moe);   std::vector<float>().swap(act_logits);
        std::vector<float>().swap(act_rlogits);
        std::vector<int8_t>().swap(norm_xq);
        std::vector<float>().swap(norm_xs);   std::vector<float>().swap(norm_xsum);
        std::vector<int>().swap(exp_cnt);     std::vector<int>().swap(exp_tok_ids);
        std::vector<int>().swap(tok_k);       std::vector<int>().swap(tok_eids);
        std::vector<float>().swap(exp_tok_w); std::vector<float>().swap(tok_ew);
        for (int t = 0; t < 8; t++) wscratch[t] = WorkerScratch{};
        gpu_scratch = WorkerScratch{};
        if (file_map && file_map != MAP_FAILED) { munmap(file_map, file_size); file_map = nullptr; }
        if (fd >= 0) { close(fd); fd = -1; }
        embd_base = dense_base = experts_base = lm_head = nullptr;
        output_norm = nullptr;
        memset(layer_exp_ptr, 0, sizeof(layer_exp_ptr));
        loaded = false;
        printf("[mc5-idle] Unloaded weights & closed HTP0 session (DSP=0 MB, VmRSS=%zu MB)\n", get_vm_rss_mb());
        fflush(stdout);
    }

    void load_lazy(const char *path, const char *htp_lib_dir, int ctx_len, int cache_slots, int n_th, bool preload_ram, bool enable_gpu) {
        saved_path = path; saved_htp_lib = htp_lib_dir;
        saved_cache_slots = cache_slots; saved_preload = preload_ram; saved_use_gpu = enable_gpu;
        saved_pin_layers = pin_layers;
        max_ctx = ctx_len; n_threads = n_th; use_gpu = enable_gpu;

        int tfd = open(path, O_RDONLY);
        if (tfd < 0) { perror("open mc5"); exit(1); }
        if (pread(tfd, &hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr)) { perror("pread mc5 hdr"); close(tfd); exit(1); }
        if (hdr.magic != MC5_MAGIC || hdr.version != MC5_VERSION) {
            fprintf(stderr, "Invalid MC5 v2 file!\n"); close(tfd); exit(1);
        }
        active_topk = (int)hdr.n_experts_used;
        if (tok.vocab.empty()) {
            size_t tok_sz = (hdr.off_embd > hdr.off_tokenizer) ? (size_t)(hdr.off_embd - hdr.off_tokenizer) : (size_t)hdr.size_tokenizer;
            std::vector<uint8_t> tbuf(tok_sz);
            if (pread(tfd, tbuf.data(), tok_sz, (off_t)hdr.off_tokenizer) != (ssize_t)tok_sz) {
                perror("pread mc5 tok"); close(tfd); exit(1);
            }
            tok.load(tbuf.data());
        }
        close(tfd);
        loaded = false;
        printf("[mc5-v5-hybrid] Standby ready (lazy-load)! DSP=0 MB | VmRSS=%zu MB (will load on first request)\n", get_vm_rss_mb());
        fflush(stdout);
    }

    void ensure_loaded() {
        if (loaded) return;
        double t0 = now_s();
        int keep_topk = active_topk;
        pin_layers = saved_pin_layers;
        load(saved_path.c_str(), saved_htp_lib.c_str(), max_ctx, saved_cache_slots, n_threads, saved_preload, saved_use_gpu);
        if (keep_topk > 0) active_topk = keep_topk;
        printf("[mc5-idle] Auto-reloaded model + HTP0 in %.2fs (VmRSS=%zu MB)\n", now_s() - t0, get_vm_rss_mb());
        fflush(stdout);
    }

    void load(const char *path, const char *htp_lib_dir, int ctx_len, int cache_slots, int n_th, bool preload_ram, bool enable_gpu) {
        saved_path = path; saved_htp_lib = htp_lib_dir;
        saved_cache_slots = cache_slots; saved_preload = preload_ram; saved_use_gpu = enable_gpu;
        if (!tp_inited) saved_pin_layers = pin_layers;
        max_ctx = ctx_len; n_threads = n_th; use_gpu = enable_gpu;
        if (!tp_inited) { tp.init(n_threads); tp_inited = true; }

        fd = open(path, O_RDONLY);
        if (fd < 0) { perror("open mc5"); exit(1); }
        struct stat st; fstat(fd, &st);
        file_size = (size_t)st.st_size;
        file_map = (uint8_t *)mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (file_map == MAP_FAILED) { perror("mmap mc5"); exit(1); }

        memcpy(&hdr, file_map, sizeof(hdr));
        if (hdr.magic != MC5_MAGIC || hdr.version != MC5_VERSION) {
            fprintf(stderr, "Invalid MC5 v2 file!\n"); exit(1);
        }
        active_topk = (int)hdr.n_experts_used;
        if (tok.vocab.empty()) tok.load(file_map + hdr.off_tokenizer);

        embd_base = file_map + hdr.off_embd;
        embd_row_stride = (4 + hdr.n_embd + 15) & ~size_t(15);
        dense_base = file_map + hdr.off_dense;
        experts_base = file_map + hdr.off_experts;

        madvise((void *)embd_base, hdr.size_embd, MADV_RANDOM);
        if (cache_slots > 0) {
            madvise((void *)experts_base, hdr.size_experts, MADV_DONTNEED);
            ecache.init(fd, hdr, cache_slots);
        } else if (preload_ram) {
            madvise((void *)experts_base, hdr.size_experts, MADV_WILLNEED);
        }

        auto align64 = [](uint64_t x) { return (x + 63) & ~uint64_t(63); };
        int q_dim = hdr.n_heads * hdr.head_dim;
        int kv_dim = hdr.n_kv_heads * hdr.head_dim;
        for (uint32_t l = 0; l < hdr.n_layers; l++) {
            uint64_t p = hdr.rel_layer_dense[l];
            auto next = [&](size_t sz) -> const uint8_t * { const uint8_t *r = dense_base + p; p = align64(p + sz); return r; };
            auto &L = layers[l];
            L.attn_norm = (const float *)next(hdr.n_embd * 4);
            L.attn_q    = next(mc5_matrix_bytes(q_dim, hdr.n_embd, hdr.dense_quant));
            L.attn_k    = next(mc5_matrix_bytes(kv_dim, hdr.n_embd, hdr.dense_quant));
            L.attn_v    = next(mc5_matrix_bytes(kv_dim, hdr.n_embd, hdr.dense_quant));
            L.attn_gate = next(mc5_matrix_bytes(q_dim, hdr.n_embd, hdr.dense_quant));
            L.attn_o    = next(mc5_matrix_bytes(hdr.n_embd, q_dim, hdr.dense_quant));
            L.ffn_norm  = (const float *)next(hdr.n_embd * 4);
            if (l < hdr.n_dense_layers) {
                L.ffn_gate = next(mc5_matrix_bytes(hdr.n_ff_dense, hdr.n_embd, hdr.dense_quant));
                L.ffn_up   = next(mc5_matrix_bytes(hdr.n_ff_dense, hdr.n_embd, hdr.dense_quant));
                L.ffn_down = next(mc5_matrix_bytes(hdr.n_embd, hdr.n_ff_dense, hdr.dense_quant));
            } else {
                L.router_w    = (const float *)next((size_t)hdr.n_experts * hdr.n_embd * 4);
                L.router_bias = (const float *)next((size_t)hdr.n_experts * 4);
                L.sh_gate     = next(mc5_matrix_bytes(hdr.n_ff_exp, hdr.n_embd, hdr.dense_quant));
                L.sh_up       = next(mc5_matrix_bytes(hdr.n_ff_exp, hdr.n_embd, hdr.dense_quant));
                L.sh_down     = next(mc5_matrix_bytes(hdr.n_embd, hdr.n_ff_exp, hdr.dense_quant));
            }
        }
        output_norm = (const float *)(dense_base + hdr.rel_output_norm);
        lm_head     = dense_base + hdr.rel_lm_head;

        // 1. Initialize Hexagon v81 HMX NPU (Priority #1!)
        if (!htp.init(htp_lib_dir, hdr, layers, lm_head, tp)) {
            fprintf(stderr, "[mc5-hybrid] FATAL: HTP0 init failed!\n"); exit(1);
        }
        // Copy tiny FP32 norms + router weights (~36 MB) to RAM, then MADV_DONTNEED all 640 MB dense_base + embd_base!
        {
            size_t nf = hdr.n_embd; // output_norm
            for (uint32_t l = 0; l < hdr.n_layers; l++) {
                nf += 2 * hdr.n_embd;
                if (l >= hdr.n_dense_layers) nf += (size_t)hdr.n_experts * hdr.n_embd + hdr.n_experts;
            }
            host_fp32_params.resize(nf);
            float *dst = host_fp32_params.data();
            auto cp = [&](const float *src, size_t n) -> const float * {
                memcpy(dst, src, n * 4); const float *r = dst; dst += n; return r;
            };
            for (uint32_t l = 0; l < hdr.n_layers; l++) {
                layers[l].attn_norm = cp(layers[l].attn_norm, hdr.n_embd);
                layers[l].ffn_norm  = cp(layers[l].ffn_norm,  hdr.n_embd);
                if (l >= hdr.n_dense_layers) {
                    layers[l].router_w    = cp(layers[l].router_w,    (size_t)hdr.n_experts * hdr.n_embd);
                    layers[l].router_bias = cp(layers[l].router_bias, hdr.n_experts);
                }
            }
            output_norm = cp(output_norm, hdr.n_embd);
            // Evict the entire 640 MB dense_base quantized weights from host page cache (now 100% on HTP0!)
            uintptr_t p0 = (uintptr_t)dense_base & ~uintptr_t(4095);
            uintptr_t p1 = ((uintptr_t)dense_base + hdr.size_dense) & ~uintptr_t(4095);
            if (p1 > p0) madvise((void *)p0, p1 - p0, MADV_DONTNEED);
        }

        // 2. Initialize Adreno 840 Compact Batched OpenCL GPU (Priority #2!)
        if (use_gpu && cache_slots == 0) {
            use_gpu = gpu.init(hdr);
            if (use_gpu) gpu_worker.start();
        } else {
            use_gpu = false;
        }
        // Auto-load up to ram_mb_budget of MoE layers into anonymous RAM (immune to ColorOS force_shrink_file!)
        // Remaining tail layers stay demand-paged mmap with anti-LRU MADV_DONTNEED!
        {
            size_t budget_b = (cache_slots > 0 || ram_mb_budget <= 0) ? 0 : (size_t)ram_mb_budget * 1024ULL * 1024ULL;
            size_t total_ram = 0; int n_ram_l = 0;
            for (uint32_t l = hdr.n_dense_layers; l < hdr.n_layers; l++) {
                size_t lb = (size_t)hdr.n_experts * hdr.layer_exp_stride[l];
                if (total_ram + lb <= budget_b) { total_ram += lb; n_ram_l++; }
                else break;
            }
            if (n_ram_l > 0) {
                ram_experts.resize(total_ram);
                uint64_t off0 = hdr.off_experts + hdr.rel_layer_experts[hdr.n_dense_layers];
                // Parallel sequential pread at 4.0 GB/s from UFS 4.1 (~0.8s for 3.35 GB!)
                std::atomic<int> next_ml{0};
                tp.run_all([&](int, int) {
                    while (true) {
                        int ml = next_ml.fetch_add(1, std::memory_order_relaxed);
                        if (ml >= n_ram_l) break;
                        uint32_t l = hdr.n_dense_layers + ml;
                        size_t lb = (size_t)hdr.n_experts * hdr.layer_exp_stride[l];
                        size_t rel = (size_t)(hdr.rel_layer_experts[l] - hdr.rel_layer_experts[hdr.n_dense_layers]);
                        uint8_t *dst = ram_experts.data() + rel;
                        off_t foff = (off_t)(off0 + rel);
                        size_t got = 0;
                        while (got < lb) {
                            ssize_t r = pread(fd, dst + got, lb - got, foff + (off_t)got);
                            if (r <= 0) break;
                            got += (size_t)r;
                        }
                    }
                });
                // Drop redundant file page-cache of loaded layers immediately!
                posix_fadvise(fd, (off_t)off0, (off_t)total_ram, POSIX_FADV_DONTNEED);
                for (uint32_t l = hdr.n_dense_layers; l < hdr.n_layers; l++) {
                    int ml = (int)(l - hdr.n_dense_layers);
                    if (ml < n_ram_l) {
                        size_t rel = (size_t)(hdr.rel_layer_experts[l] - hdr.rel_layer_experts[hdr.n_dense_layers]);
                        layer_exp_ptr[l] = ram_experts.data() + rel;
                    } else {
                        layer_exp_ptr[l] = experts_base + hdr.rel_layer_experts[l];
                    }
                }
                if (pin_layers < 0) pin_layers = n_ram_l;
                printf("[mc5-ram] Loaded %d/%u MoE layers (%.1f MB) into anti-evict RAM (0 majflt!)\n",
                       n_ram_l, hdr.n_layers - hdr.n_dense_layers, total_ram / 1e6);
            } else {
                for (uint32_t l = hdr.n_dense_layers; l < hdr.n_layers; l++)
                    layer_exp_ptr[l] = experts_base + hdr.rel_layer_experts[l];
                if (pin_layers < 0) pin_layers = 14;
            }
        }

        rope_len = 0;
        ensure_rope(std::min(max_ctx, 16384));

        kv_pool.configure(kv_type, (int)hdr.n_layers, max_ctx, (int)hdr.n_kv_heads, (int)hdr.head_dim, kv_max_slots, kv_max_mb);

        int B = max_batch;
        int bpad = (B + 31) / 32 * 32;
        act_x.resize((size_t)B * hdr.n_embd);
        act_norm.resize((size_t)B * hdr.n_embd);
        // Lazy-sized buffers for Layer 0 FFN & non-mega-fused paths (keeps idle host RAM super tight!)
        act_rot.resize(std::max((size_t)B * hdr.n_embd, (size_t)std::min(B, 512) * hdr.n_ff_dense));
        act_q.resize((size_t)std::min(B, 512) * q_dim);
        act_k.resize((size_t)std::min(B, 512) * kv_dim);
        act_v.resize((size_t)std::min(B, 512) * kv_dim);
        act_gate.resize((size_t)std::min(B, 512) * q_dim);
        act_attn.resize((size_t)std::min(B, 512) * q_dim);
        act_ff1.resize((size_t)std::min(B, 512) * hdr.n_ff_dense);
        act_ff2.resize((size_t)std::min(B, 512) * hdr.n_ff_dense);
        act_moe.resize((size_t)B * hdr.n_embd);
        act_logits.resize((size_t)16 * hdr.vocab_size);
        act_rlogits.resize((size_t)B * hdr.n_experts);
        norm_xq.resize((size_t)(use_gpu ? B : 64) * hdr.n_embd);
        norm_xs.resize(bpad, 0.0f);
        norm_xsum.resize(bpad, 0.0f);

        exp_cnt.resize(hdr.n_experts);
        exp_tok_ids.resize((size_t)hdr.n_experts * B);
        exp_tok_w.resize((size_t)hdr.n_experts * B);
        tok_k.resize(B);
        tok_eids.resize((size_t)B * 32);
        tok_ew.resize((size_t)B * 32);
        for (int t = 0; t < n_threads; t++) wscratch[t].init(64, 64, (int)hdr.n_embd, (int)hdr.n_ff_exp);
        if (use_gpu) gpu_scratch.init(128, B, (int)hdr.n_embd, (int)hdr.n_ff_exp);

        loaded = true;
        printf("[mc5-v5-hybrid] Ready! NPU=Hexagon-v81-HMX | GPU=%s | CPU=%dT | KV=%s(lazy, slots=1..%d, cap=%dMB @ %dK, %.2fKB/tok) | VmRSS=%zuMB\n",
               use_gpu ? "Adreno-840-OpenCL" : "OFF", n_threads,
               mc5_kv::kv_type_name(kv_type), kv_max_slots, kv_max_mb, max_ctx / 1024, kv_pool.kb_per_token(), get_vm_rss_mb());
    }

    // Parallel RHT copy: dst = RHT(src) (required before HTP0 Q4_0 matmul on QuaRot weights!)
    void rht_copy(const float *src, float *dst, int B, int K) {
        if (B == 1) {
            memcpy(dst, src, (size_t)K * 4);
            rht_inplace(dst, K);
        } else {
            tp.run_all([&](int tid, int nw) {
                int b0 = (B * tid) / nw, b1 = (B * (tid + 1)) / nw;
                for (int b = b0; b < b1; b++) {
                    float *d = dst + (size_t)b * K;
                    memcpy(d, src + (size_t)b * K, (size_t)K * 4);
                    rht_inplace(d, K);
                }
            });
        }
    }

    // Single expert on NEON (nt == 1)
    inline void run_expert_neon1(int l, const uint8_t *exp_ptr, const int8_t *xq, float xs, float xsum, WorkerScratch &ws) const {
        int D = hdr.n_embd, F = hdr.n_ff_exp;
        uint32_t qgu = hdr.exp_gu_quant[l], qdn = hdr.exp_dn_quant[l];
        size_t sz_gu = (size_t)hdr.layer_exp_sz_gu[l];
        const uint8_t *eg = exp_ptr, *eu = exp_ptr + sz_gu, *ed = exp_ptr + 2 * sz_gu;
        const float *rs_g = (const float *)eg, *rs_u = (const float *)eu, *rs_d = (const float *)ed;
        const uint8_t *tg = eg + mc5_row_scales_bytes(F), *tu = eu + mc5_row_scales_bytes(F), *td = ed + mc5_row_scales_bytes(D);
        size_t sb_d = mc5_strip_bytes(D, qgu), sb_f = mc5_strip_bytes(F, qdn);
        float *gt = ws.gt.data(), *ut = ws.ut.data(), *ot = ws.ot.data();
        int8_t *hq = ws.hq.data();
        for (int mt = 0; mt < F / 32; mt++) {
            neon_gemv_strip(qgu, tg + (size_t)mt * sb_d, rs_g + mt * 32, xq, xs, xsum, gt + mt * 32, D);
            neon_gemv_strip(qgu, tu + (size_t)mt * sb_d, rs_u + mt * 32, xq, xs, xsum, ut + mt * 32, D);
        }
        swiglu_inplace_f32(gt, ut, F);
        float hsum = 0.0f;
        float hsc = quantize_row_i8(gt, hq, F, &hsum);
        for (int mt = 0; mt < D / 32; mt++)
            neon_gemv_strip(qdn, td + (size_t)mt * sb_f, rs_d + mt * 32, hq, hsc, hsum, ot + mt * 32, F);
    }

    // Single expert on ARMv8.6 I8MM (nt >= 2)
    inline void run_expert_i8mm(int l, const uint8_t *exp_ptr, int nt, WorkerScratch &ws) const {
        int D = hdr.n_embd, F = hdr.n_ff_exp;
        uint32_t qgu = hdr.exp_gu_quant[l], qdn = hdr.exp_dn_quant[l];
        size_t sz_gu = (size_t)hdr.layer_exp_sz_gu[l];
        const uint8_t *eg = exp_ptr, *eu = exp_ptr + sz_gu, *ed = exp_ptr + 2 * sz_gu;
        pack_x_i8mm(ws.exq.data(), nt, D, ws.xpack.data());
        i8mm_gemm_range(eg, qgu, F, D, ws.xpack.data(), ws.exs.data(), ws.exsum.data(), ws.gt.data(), nt, 0, F / 32);
        i8mm_gemm_range(eu, qgu, F, D, ws.xpack.data(), ws.exs.data(), ws.exsum.data(), ws.ut.data(), nt, 0, F / 32);
        swiglu_inplace_f32(ws.gt.data(), ws.ut.data(), nt * F);
        for (int t = 0; t < nt; t++)
            ws.hs[t] = quantize_row_i8(ws.gt.data() + (size_t)t * F, ws.hq.data() + (size_t)t * F, F, &ws.hsum[t]);
        pack_x_i8mm(ws.hq.data(), nt, F, ws.xpack.data());
        i8mm_gemm_range(ed, qdn, D, F, ws.xpack.data(), ws.hs.data(), ws.hsum.data(), ws.ot.data(), nt, 0, D / 32);
    }

    // ========================================================================
    // Full Hybrid Forward Pass (B tokens starting at pos0)
    //   layer_stride > 1 enables Self-Speculative layer-skip drafting!
    // ========================================================================
    void forward(const int *tokens, int B, int pos0, int n_logits, int topk_override = -1, int layer_skip_mod = 0) {
        struct BurstGuard { ThreadPool &p; BurstGuard(ThreadPool &t) : p(t) { p.begin_burst(); } ~BurstGuard() { p.end_burst(); } } burst_guard(tp);
        int D = hdr.n_embd, q_dim = hdr.n_heads * hdr.head_dim, kv_dim = hdr.n_kv_heads * hdr.head_dim;
        int H = hdr.n_heads, Hkv = hdr.n_kv_heads, HD = hdr.head_dim, gqa_ratio = H / Hkv;
        int k_eff = (topk_override >= 0) ? topk_override : active_topk;

        // 1. Token embeddings (demand-paged mmap)
        for (int b = 0; b < B; b++) {
            const uint8_t *row = embd_base + (size_t)tokens[b] * embd_row_stride;
            float sc; memcpy(&sc, row, 4);
            const int8_t *q = (const int8_t *)(row + 4);
            float *dst = act_x.data() + (size_t)b * D;
            for (int i = 0; i < D; i++) dst[i] = (float)q[i] * sc;
        }

        int prefilled_layer = -1;
        int prefilled_buf = 0;

        for (int l = 0; l < (int)hdr.n_layers; l++) {
            // Optional Self-Speculative layer skip on middle MoE layers (keeps layers 0..3 and 24..27 intact!)
            if (layer_skip_mod > 0 && l >= 4 && l <= 23 && (l % layer_skip_mod) == 0) continue;

            // Asynchronous sequential UFS 4.1 readahead 2 layers ahead for streamed tail layers!
            if (B >= 32 && ecache.slots_per_layer == 0 && l + 2 < (int)hdr.n_layers && (l + 2) >= (int)hdr.n_dense_layers) {
                int ml_ra = (l + 2) - (int)hdr.n_dense_layers;
                if (ml_ra >= pin_layers) {
                    off_t roff = (off_t)(hdr.off_experts + hdr.rel_layer_experts[l + 2]);
                    size_t rlen = (size_t)hdr.n_experts * hdr.layer_exp_stride[l + 2];
                    posix_fadvise(fd, roff, (off_t)rlen, POSIX_FADV_WILLNEED);
                }
            }

            const auto &L = layers[l];
            double td0 = now_s();

            // 2+3. Attention Block:
            //   - MEGA-FUSED 1-graph HTP0 (QKV+Gate+RoPE+FlashAttn+Sigmoid+RHT4096+O) when B>=32 && pos0==0!
            //   - Multi-turn / >3K Chunked Prefill (B>=32, pos0>0): QKVG + Fused FlashAttn+O on HTP0 (on-the-fly KV dequant)
            //   - Verify (4<=B<=16, total_seq>=256): QKVG + HTP0 FlashAttn (NO RHT_4096) + Attn_O
            //   - Decode (B<4): QKVG + Direct Quantized NEON SDOT GQA (Q8_0/Q4_0/F16) + Attn_O
            ensure_rope(pos0 + B);
            auto &kv = kv_pool.active_kv();
            int E = hdr.n_experts;
            int pref_n_npu = use_gpu ? std::min(E, std::max(1, (int)(E * npu_moe_frac))) : E;

            if (B >= 32 && pos0 == 0) {
                bool need_first_prefill = (l >= (int)hdr.n_dense_layers && prefilled_layer != l &&
                                           k_eff > 0 && ecache.slots_per_layer == 0);
                htp.run_mega_attn_prefill(
                    l, tp, act_x.data(), L.attn_norm, hdr.rms_eps, hdr.rope_freq_base,
                    B, act_x.data(), kv,
                    [&]() {
                        if (need_first_prefill) {
                            int nc0 = std::min(mc5_htp::HtpEngine::PP_CHUNK, pref_n_npu);
                            const uint8_t *lbase = layer_exp_ptr[l];
                            htp.fill_pp_chunk_seq(tp, 0, lbase, (size_t)hdr.layer_exp_stride[l], 0, nc0,
                                                  hdr.exp_gu_quant[l], hdr.exp_dn_quant[l], (size_t)hdr.layer_exp_sz_gu[l]);
                            prefilled_layer = l;
                            prefilled_buf = 0;
                        }
                    }
                );
                t_attn += (now_s() - td0);
            } else {
                if (act_q.size() < (size_t)B * q_dim) {
                    act_q.resize((size_t)B * q_dim); act_k.resize((size_t)B * kv_dim);
                    act_v.resize((size_t)B * kv_dim); act_gate.resize((size_t)B * q_dim);
                    act_attn.resize((size_t)B * q_dim);
                }
                htp.run_qkvg_norm(l, tp, act_x.data(), L.attn_norm, hdr.rms_eps, B,
                                  act_q.data(), act_k.data(), act_v.data(), act_gate.data());
                double td1 = now_s();
                t_dense += (td1 - td0);

                int half = HD / 2;
                auto rope_vec = [&](float *vec, int nh, int pos) {
                    const float *cs = rope_cos.data() + (size_t)pos * half;
                    const float *sn = rope_sin.data() + (size_t)pos * half;
                    for (int h = 0; h < nh; h++) {
                        float *v = vec + h * HD;
                        for (int i = 0; i < half; i += 4) {
                            float32x4_t c = vld1q_f32(cs + i), s = vld1q_f32(sn + i);
                            float32x4_t x0 = vld1q_f32(v + i), x1 = vld1q_f32(v + i + half);
                            vst1q_f32(v + i,        vfmsq_f32(vmulq_f32(x0, c), x1, s));
                            vst1q_f32(v + i + half, vfmaq_f32(vmulq_f32(x1, c), x0, s));
                        }
                    }
                };

                if (B >= 32) {
                    tp.run_all([&](int tid, int nw) {
                        int b0 = (B * tid) / nw, b1 = (B * (tid + 1)) / nw;
                        for (int b = b0; b < b1; b++) {
                            int pos = pos0 + b;
                            rope_vec(act_q.data() + (size_t)b * q_dim, H, pos);
                            rope_vec(act_k.data() + (size_t)b * kv_dim, Hkv, pos);
                            const float *ks = act_k.data() + (size_t)b * kv_dim, *vs = act_v.data() + (size_t)b * kv_dim;
                            for (int kvh = 0; kvh < Hkv; kvh++) {
                                kv.store_k_f32(l, pos, kvh, ks + kvh * HD);
                                kv.store_v_f32(l, pos, kvh, vs + kvh * HD);
                            }
                        }
                    });
                    bool need_first_prefill = (l >= (int)hdr.n_dense_layers && prefilled_layer != l &&
                                               k_eff > 0 && ecache.slots_per_layer == 0);
                    htp.run_flash_attn_and_o(
                        l, tp, B, pos0, act_q.data(), act_gate.data(), act_x.data(), kv,
                        [&]() {
                            if (need_first_prefill) {
                                int nc0 = std::min(mc5_htp::HtpEngine::PP_CHUNK, pref_n_npu);
                                const uint8_t *lbase = layer_exp_ptr[l];
                                htp.fill_pp_chunk_seq(tp, 0, lbase, (size_t)hdr.layer_exp_stride[l], 0, nc0,
                                                      hdr.exp_gu_quant[l], hdr.exp_dn_quant[l], (size_t)hdr.layer_exp_sz_gu[l]);
                                prefilled_layer = l;
                                prefilled_buf = 0;
                            }
                        }
                    );
                    t_attn += (now_s() - td1);
                } else {
                    for (int b = 0; b < B; b++) {
                        int pos = pos0 + b;
                        rope_vec(act_q.data() + (size_t)b * q_dim, H, pos);
                        rope_vec(act_k.data() + (size_t)b * kv_dim, Hkv, pos);
                        const float *ks = act_k.data() + (size_t)b * kv_dim, *vs = act_v.data() + (size_t)b * kv_dim;
                        for (int kvh = 0; kvh < Hkv; kvh++) {
                            kv.store_k_f32(l, pos, kvh, ks + kvh * HD);
                            kv.store_v_f32(l, pos, kvh, vs + kvh * HD);
                        }
                    }
                    if ((B >= 4 && (pos0 + B) >= 256) || (pos0 + B) >= 1024) {
                        htp.run_flash_attn_verify(l, tp, B, pos0, act_q.data(), act_gate.data(), act_attn.data(), kv);
                    } else {
                        float inv_sd = 1.0f / sqrtf((float)HD);
                        int nhg = H / 4, tot = B * nhg;
                        tp.run_all([&](int tid, int nw) {
                            for (int tk = tid; tk < tot; tk += nw) {
                                int b = tk / nhg, hg = tk % nhg, h0 = hg * 4, kvh = h0 / gqa_ratio;
                                mc5_kv::neon_quant_kv_gqa_4heads(
                                    kv, l,
                                    act_q.data() + (size_t)b * q_dim + h0 * HD,
                                    act_gate.data() + (size_t)b * q_dim + h0 * HD,
                                    act_attn.data() + (size_t)b * q_dim + h0 * HD,
                                    pos0 + b + 1, kvh, inv_sd);
                            }
                        });
                    }
                    double td2 = now_s();
                    t_attn += (td2 - td1);
                    rht_copy(act_attn.data(), act_rot.data(), B, q_dim);
                    htp.run_linear(tp, htp.layers[l].o, act_rot.data(), B, q_dim, D, act_moe.data());
                    mc5_htp::parallel_add_f32(tp, act_x.data(), act_moe.data(), B * D);
                    t_dense += (now_s() - td2);
                }
            }
            double td3 = now_s();

            // 4. FFN / MoE Layer: RMSNorm + RHT directly into HTP0 x_layer_htp (ZERO copy for Shared + MoE get_rows!)
            bool use_xl = (l >= (int)hdr.n_dense_layers && B >= 32 && B <= mc5_htp::HtpEngine::MAX_PP_B);
            float *rot_dst = use_xl ? (float *)htp.x_layer_htp->data : act_rot.data();
            bool need_i8 = (B < 32) || use_gpu;
            auto norm_rot_q = [&](int b) {
                float *nr = act_norm.data() + (size_t)b * D;
                float *rr = rot_dst + (size_t)b * D;
                rms_norm_f32(act_x.data() + (size_t)b * D, L.ffn_norm, nr, D, hdr.rms_eps);
                memcpy(rr, nr, (size_t)D * 4);
                rht_inplace(rr, D);
                if (!need_i8) return;
                float32x4_t vm0 = vdupq_n_f32(0), vm1 = vdupq_n_f32(0);
                for (int i = 0; i < D; i += 8) {
                    vm0 = vmaxq_f32(vm0, vabsq_f32(vld1q_f32(rr + i)));
                    vm1 = vmaxq_f32(vm1, vabsq_f32(vld1q_f32(rr + i + 4)));
                }
                float sc = vmaxvq_f32(vmaxq_f32(vm0, vm1)) / 127.0f;
                float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
                float32x4_t vinv = vdupq_n_f32(inv); int32x4_t vsum = vdupq_n_s32(0);
                int8_t *xq = norm_xq.data() + (size_t)b * D;
                for (int i = 0; i < D; i += 16) {
                    int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(rr+i+ 0), vinv));
                    int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(rr+i+ 4), vinv));
                    int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(rr+i+ 8), vinv));
                    int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(rr+i+12), vinv));
                    int8x16_t qv = vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))),
                                               vqmovn_s16(vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3))));
                    vst1q_s8(xq + i, qv);
                    vsum = vpadalq_s16(vsum, vpaddlq_s8(qv));
                }
                norm_xs[b] = sc; norm_xsum[b] = (float)vaddvq_s32(vsum);
            };
            if (B >= 16) {
                tp.run_all([&](int tid, int nw) {
                    int b0 = (B * tid) / nw, b1 = (B * (tid + 1)) / nw;
                    for (int b = b0; b < b1; b++) norm_rot_q(b);
                });
            } else {
                for (int b = 0; b < B; b++) norm_rot_q(b);
            }

            if (l < (int)hdr.n_dense_layers) {
                int FF = hdr.n_ff_dense;
                // Chunk Layer 0 dense FFN in 512-token slices so act_ff1/act_rot stay tiny (~20 MB instead of 240 MB!)
                for (int bo = 0; bo < B; bo += 512) {
                    int bc = std::min(512, B - bo);
                    htp.run_gate_up_swiglu(tp, htp.layers[l].ff_gate, htp.layers[l].ff_up,
                                           act_rot.data() + (size_t)bo * D, bc, D, FF, act_ff1.data());
                    rht_copy(act_ff1.data(), act_ff2.data(), bc, FF);
                    htp.run_linear(tp, htp.layers[l].ff_down, act_ff2.data(), bc, FF, D, act_moe.data() + (size_t)bo * D);
                }
                mc5_htp::parallel_add_f32(tp, act_x.data(), act_moe.data(), B * D);
                t_dense += (now_s() - td3);
            } else {
                int F = hdr.n_ff_exp, E = hdr.n_experts;
                // 4a. FULL-FUSED Shared Expert + F16 Router Logits in 1 SINGLE HTP0 graph!
                //     Eliminates 469ms CPU FP32 router matmul completely!
                htp.run_shared_and_router(l, tp, rot_dst, act_norm.data(), B, act_x.data(),
                                          (k_eff > 0) ? act_rlogits.data() : nullptr, use_xl);
                double tm0 = now_s();
                t_dense += (tm0 - td3);

                if (k_eff > 0) {
                    // 4b. Vectorized NEON Sigmoid + Fast Top-K + Parallel Bucketing!
                    auto route_tok = [&](int b) {
                        const float *rl = act_rlogits.data() + (size_t)b * E;
                        float probs[256], sel[256]; int idx[256];
                        const float32x4_t ones = vdupq_n_f32(1.0f);
                        for (int e = 0; e < E; e += 4) {
                            float32x4_t pr = vdivq_f32(ones, vaddq_f32(ones, vexpq_f32_fast(vnegq_f32(vld1q_f32(rl + e)))));
                            vst1q_f32(probs + e, pr);
                            vst1q_f32(sel + e, vaddq_f32(pr, vld1q_f32(L.router_bias + e)));
                            idx[e+0] = e+0; idx[e+1] = e+1; idx[e+2] = e+2; idx[e+3] = e+3;
                        }
                        int k_top = std::min(k_eff, E);
                        std::nth_element(idx, idx + k_top, idx + E, [&](int a, int c) { return sel[a] > sel[c]; });
                        float sum_use = 0.0f;
                        int k_use = k_top;
                        if (exp_mass_thresh < 0.999f) {
                            std::sort(idx, idx + k_top, [&](int a, int c) { return sel[a] > sel[c]; });
                            float sum_full = 0.0f; for (int j = 0; j < k_top; j++) sum_full += probs[idx[j]];
                            float cum = 0.0f; k_use = 0;
                            for (int j = 0; j < k_top; j++) {
                                cum += probs[idx[j]]; k_use++;
                                if (cum >= exp_mass_thresh * sum_full && k_use >= 4) break;
                            }
                        }
                        for (int j = 0; j < k_use; j++) sum_use += probs[idx[j]];
                        float scale = (sum_use > 1e-12f) ? (hdr.expert_weights_scale / sum_use) : 0.0f;
                        tok_k[b] = k_use;
                        int *te = tok_eids.data() + (size_t)b * 32; float *tw = tok_ew.data() + (size_t)b * 32;
                        for (int j = 0; j < k_use; j++) { int e = idx[j]; te[j] = e; tw[j] = probs[e] * scale; }
                    };
                    if (B == 1) route_tok(0);
                    else tp.run_all([&](int tid, int nw) { int b0=(B*tid)/nw, b1=(B*(tid+1))/nw; for (int b=b0; b<b1; b++) route_tok(b); });

                    memset(exp_cnt.data(), 0, (size_t)E * sizeof(int));
                    if (B >= 128) {
                        // Parallel bucketing partitioned by expert range (0 lock, 0 race, 4-6x faster!)
                        tp.run_all([&](int tid, int nw) {
                            int e0 = (E * tid) / nw, e1 = (E * (tid + 1)) / nw;
                            for (int b = 0; b < B; b++) {
                                int ku = tok_k[b];
                                const int *te = tok_eids.data() + (size_t)b * 32;
                                const float *tw = tok_ew.data() + (size_t)b * 32;
                                for (int j = 0; j < ku; j++) {
                                    int e = te[j];
                                    if (e >= e0 && e < e1) {
                                        int c = exp_cnt[e]++;
                                        exp_tok_ids[(size_t)e * max_batch + c] = b;
                                        exp_tok_w[(size_t)e * max_batch + c] = tw[j];
                                    }
                                }
                            }
                        });
                    } else {
                        for (int b = 0; b < B; b++) {
                            int ku = tok_k[b];
                            const int *te = tok_eids.data() + (size_t)b * 32;
                            const float *tw = tok_ew.data() + (size_t)b * 32;
                            for (int j = 0; j < ku; j++) {
                                int e = te[j], c = exp_cnt[e]++;
                                exp_tok_ids[(size_t)e * max_batch + c] = b;
                                exp_tok_w[(size_t)e * max_batch + c] = tw[j];
                            }
                        }
                    }

                    int active_eids[256], n_act = 0;
                    for (int e = 0; e < E; e++) if (exp_cnt[e] > 0) active_eids[n_act++] = e;

                    const uint8_t *lbase = layer_exp_ptr[l];
                    size_t est = (size_t)hdr.layer_exp_stride[l];

                    if (B >= 32) {
                        // Prefill (B >= 32): NPU-FIRST Full-Fused Sequential Cross-Layer Ping-Pong
                        // + CONCURRENT Adreno 840 Compact Batched GPU OpenCL on tail experts!
                        int n_npu = use_gpu ? pref_n_npu : E;
                        int gpu_eids[256], n_gpu = 0;
                        for (int e = n_npu; e < E; e++) if (exp_cnt[e] > 0) gpu_eids[n_gpu++] = e;

                        bool gpu_launched = false;
                        if (use_gpu && n_gpu > 0) {
                            memset(gpu_scratch.moe_acc.data(), 0, (size_t)B * D * 4);
                            gpu_worker.launch([&]() {
                                gpu.run_experts_batched(l, hdr, lbase, gpu_eids, n_gpu,
                                    exp_cnt.data(), exp_tok_ids.data(), exp_tok_w.data(), max_batch,
                                    norm_xq.data(), norm_xs.data(), norm_xsum.data(),
                                    gpu_scratch.moe_acc.data(), B, true);
                            });
                            gpu_launched = true;
                        }

                        // Run sequential chunks 0..n_npu-1 on Hexagon v81 HMX (FULL-FUSED Gate+Up+SiLU+RHT512+Down!)
                        const int CH = mc5_htp::HtpEngine::PP_CHUNK;
                        int n_chunks = (n_npu + CH - 1) / CH;
                        uint32_t qgu = hdr.exp_gu_quant[l], qdn = hdr.exp_dn_quant[l];
                        size_t sz_gu = (size_t)hdr.layer_exp_sz_gu[l];

                        int start_buf = (prefilled_layer == l) ? prefilled_buf : 0;
                        if (prefilled_layer != l) {
                            int nc0 = std::min(CH, n_npu);
                            double tf0 = now_s();
                            htp.fill_pp_chunk_seq(tp, start_buf, lbase, est, 0, nc0, qgu, qdn, sz_gu);
                            htp.p_fill0 += (now_s() - tf0);
                        }
                        mc5_htp::PendingScatter ps_cur{}, ps_nxt{};
                        for (int c = 0; c < n_chunks; c++) {
                            int cur = (start_buf + c) & 1, nxt = 1 - cur;
                            int c_start = c * CH;
                            int nc = std::min(CH, n_npu - c_start);
                            int nxt_start = (c + 1) * CH;
                            int nc_nxt = (c + 1 < n_chunks) ? std::min(CH, n_npu - nxt_start) : 0;
                            int slot_eids[mc5_htp::HtpEngine::PP_CHUNK];
                            for (int k = 0; k < nc; k++) slot_eids[k] = c_start + k;
                            htp.exec_pp_chunk_pipelined(
                                tp, cur, nc, slot_eids,
                                exp_cnt.data(), exp_tok_ids.data(), exp_tok_w.data(), max_batch,
                                rot_dst, act_x.data(), B,
                                ps_cur, ps_nxt,
                                [&]() {
                                    if (nc_nxt > 0) {
                                        htp.fill_pp_chunk_seq(tp, nxt, lbase, est, nxt_start, nc_nxt, qgu, qdn, sz_gu);
                                    } else if (l + 1 < (int)hdr.n_layers && (l + 1) >= (int)hdr.n_dense_layers && ecache.slots_per_layer == 0) {
                                        int nl = l + 1;
                                        int nc_nl = std::min(CH, n_npu);
                                        const uint8_t *nl_base = layer_exp_ptr[nl];
                                        htp.fill_pp_chunk_seq(tp, nxt, nl_base, (size_t)hdr.layer_exp_stride[nl], 0, nc_nl,
                                                              hdr.exp_gu_quant[nl], hdr.exp_dn_quant[nl], (size_t)hdr.layer_exp_sz_gu[nl]);
                                        prefilled_layer = nl;
                                        prefilled_buf = nxt;
                                    }
                                },
                                use_xl
                            );
                            ps_cur = ps_nxt;
                        }
                        {
                            double ts0 = now_s();
                            htp.finish_scatter(tp, ps_cur, exp_tok_ids.data(), exp_tok_w.data(), max_batch, act_x.data(), B);
                            htp.p_scatter += (now_s() - ts0);
                        }

                        if (gpu_launched) {
                            gpu_worker.wait();
                            const float *ga = gpu_scratch.moe_acc.data();
                            for (int i = 0; i < B * D; i += 4)
                                vst1q_f32(act_x.data() + i, vaddq_f32(vld1q_f32(act_x.data() + i), vld1q_f32(ga + i)));
                        }

                        // Anti-LRU-Thrashing: drop ONLY mmap'd tail layers (>= pin_layers) so pinned layers NEVER get evicted!
                        int ml = l - (int)hdr.n_dense_layers;
                        if (ecache.slots_per_layer == 0 && ml >= pin_layers &&
                            lbase >= experts_base && lbase < experts_base + hdr.size_experts) {
                            uintptr_t p0 = (uintptr_t)lbase & ~uintptr_t(4095);
                            uintptr_t p1 = ((uintptr_t)lbase + (size_t)E * est) & ~uintptr_t(4095);
                            if (p1 > p0) madvise((void *)p0, p1 - p0, MADV_DONTNEED);
                        }
                    } else if (use_gpu && dec_moe_dev == "gpu") {
                        // Decode (B=1..16): 100% Adreno 840 Compact Batched OpenCL -> ~0% CPU LOAD!
                        gpu.run_experts_batched(l, hdr, lbase, active_eids, n_act,
                            exp_cnt.data(), exp_tok_ids.data(), exp_tok_w.data(), max_batch,
                            norm_xq.data(), norm_xs.data(), norm_xsum.data(),
                            act_x.data(), B, false);
                    } else if (use_gpu && dec_moe_dev == "npu-gpu" && B >= 4 && n_act >= 24) {
                        // Speculative Verify (B=4..16): Hexagon v81 NPU + Adreno 840 GPU concurrently -> ~0% CPU LOAD!
                        int n_npu = std::min(mc5_htp::HtpEngine::PP_CHUNK, (n_act * 65) / 100);
                        int n_gpu = n_act - n_npu;
                        memset(gpu_scratch.moe_acc.data(), 0, (size_t)B * D * 4);
                        gpu_worker.launch([&]() {
                            gpu.run_experts_batched(l, hdr, lbase, active_eids + n_npu, n_gpu,
                                exp_cnt.data(), exp_tok_ids.data(), exp_tok_w.data(), max_batch,
                                norm_xq.data(), norm_xs.data(), norm_xsum.data(),
                                gpu_scratch.moe_acc.data(), B, false);
                        });
                        const uint8_t *exp_ptrs[256];
                        int order[256];
                        for (int i = 0; i < n_npu; i++) { exp_ptrs[i] = lbase + (size_t)active_eids[i] * est; order[i] = i; }
                        htp.fill_pp_chunk_list(tp, 0, exp_ptrs, order, 0, n_npu,
                                               hdr.exp_gu_quant[l], hdr.exp_dn_quant[l], (size_t)hdr.layer_exp_sz_gu[l]);
                        mc5_htp::PendingScatter ps_empty{}, ps_out{};
                        htp.exec_pp_chunk_pipelined(tp, 0, n_npu, active_eids,
                                                    exp_cnt.data(), exp_tok_ids.data(), exp_tok_w.data(), max_batch,
                                                    act_rot.data(), act_x.data(), B, ps_empty, ps_out, [](){}, false);
                        htp.finish_scatter(tp, ps_out, exp_tok_ids.data(), exp_tok_w.data(), max_batch, act_x.data(), B);
                        gpu_worker.wait();
                        const float *ga = gpu_scratch.moe_acc.data();
                        for (int i = 0; i < B * D; i += 4)
                            vst1q_f32(act_x.data() + i, vaddq_f32(vld1q_f32(act_x.data() + i), vld1q_f32(ga + i)));
                    } else if (use_gpu && dec_moe_dev == "hybrid" && n_act >= 12) {
                        // Decode/Verify Hybrid: Adreno 840 GPU (40% experts) || Polite Mid-Cores (60% experts)!
                        int n_cpu = (n_act * 60) / 100;
                        int n_gpu = n_act - n_cpu;
                        memset(gpu_scratch.moe_acc.data(), 0, (size_t)B * D * 4);
                        gpu_worker.launch([&]() {
                            gpu.run_experts_batched(l, hdr, lbase, active_eids + n_cpu, n_gpu,
                                exp_cnt.data(), exp_tok_ids.data(), exp_tok_w.data(), max_batch,
                                norm_xq.data(), norm_xs.data(), norm_xsum.data(),
                                gpu_scratch.moe_acc.data(), B, false);
                        });
                        std::atomic<int> next_i{0};
                        tp.run_all([&](int tid, int) {
                            auto &ws = wscratch[tid];
                            memset(ws.moe_acc.data(), 0, (size_t)B * D * 4);
                            while (true) {
                                int i = next_i.fetch_add(1, std::memory_order_relaxed);
                                if (i >= n_cpu) break;
                                int e = active_eids[i], nt = exp_cnt[e];
                                const uint8_t *ep = lbase + (size_t)e * est;
                                const int *tids = exp_tok_ids.data() + (size_t)e * max_batch;
                                const float *tws = exp_tok_w.data() + (size_t)e * max_batch;
                                if (nt == 1) {
                                    int tb = tids[0];
                                    run_expert_neon1(l, ep, norm_xq.data() + (size_t)tb * D, norm_xs[tb], norm_xsum[tb], ws);
                                    float *dst = ws.moe_acc.data() + (size_t)tb * D;
                                    float32x4_t vw = vdupq_n_f32(tws[0]);
                                    for (int d = 0; d < D; d += 4)
                                        vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vld1q_f32(ws.ot.data() + d), vw));
                                } else {
                                    ws.ensure(nt, D, F);
                                    for (int j = 0; j < nt; j++) {
                                        int tb = tids[j];
                                        memcpy(ws.exq.data() + (size_t)j * D, norm_xq.data() + (size_t)tb * D, D);
                                        ws.exs[j] = norm_xs[tb]; ws.exsum[j] = norm_xsum[tb];
                                    }
                                    run_expert_i8mm(l, ep, nt, ws);
                                    for (int j = 0; j < nt; j++) {
                                        float *dst = ws.moe_acc.data() + (size_t)tids[j] * D;
                                        const float *src = ws.ot.data() + (size_t)j * D;
                                        float32x4_t vw = vdupq_n_f32(tws[j]);
                                        for (int d = 0; d < D; d += 4)
                                            vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vld1q_f32(src + d), vw));
                                    }
                                }
                            }
                        });
                        gpu_worker.wait();
                        for (int t = 0; t < n_threads; t++) {
                            const float *la = wscratch[t].moe_acc.data();
                            for (int i = 0; i < B * D; i += 4)
                                vst1q_f32(act_x.data() + i, vaddq_f32(vld1q_f32(act_x.data() + i), vld1q_f32(la + i)));
                        }
                        const float *ga = gpu_scratch.moe_acc.data();
                        for (int i = 0; i < B * D; i += 4)
                            vst1q_f32(act_x.data() + i, vaddq_f32(vld1q_f32(act_x.data() + i), vld1q_f32(ga + i)));
                    } else {
                        // Polite CPU Fallback (when --no-gpu or --dec-dev cpu)
                        const uint8_t *exp_ptrs[256];
                        int ml = l - (int)hdr.n_dense_layers;
                        if (ecache.slots_per_layer > 0) {
                            ecache.fetch_layer(ml, active_eids, n_act, exp_ptrs, tp);
                        } else {
                            for (int i = 0; i < n_act; i++) exp_ptrs[i] = lbase + (size_t)active_eids[i] * est;
                        }
                        std::atomic<int> next_i{0};
                        tp.run_all([&](int tid, int) {
                            auto &ws = wscratch[tid];
                            memset(ws.moe_acc.data(), 0, (size_t)B * D * 4);
                            while (true) {
                                int i = next_i.fetch_add(1, std::memory_order_relaxed);
                                if (i >= n_act) break;
                                int e = active_eids[i], nt = exp_cnt[e];
                                const int *tids = exp_tok_ids.data() + (size_t)e * max_batch;
                                const float *tws = exp_tok_w.data() + (size_t)e * max_batch;
                                if (nt == 1) {
                                    int tb = tids[0];
                                    run_expert_neon1(l, exp_ptrs[i], norm_xq.data() + (size_t)tb * D, norm_xs[tb], norm_xsum[tb], ws);
                                    float *dst = ws.moe_acc.data() + (size_t)tb * D;
                                    float32x4_t vw = vdupq_n_f32(tws[0]);
                                    for (int d = 0; d < D; d += 4)
                                        vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vld1q_f32(ws.ot.data() + d), vw));
                                } else {
                                    ws.ensure(nt, D, F);
                                    for (int j = 0; j < nt; j++) {
                                        int tb = tids[j];
                                        memcpy(ws.exq.data() + (size_t)j * D, norm_xq.data() + (size_t)tb * D, D);
                                        ws.exs[j] = norm_xs[tb]; ws.exsum[j] = norm_xsum[tb];
                                    }
                                    run_expert_i8mm(l, exp_ptrs[i], nt, ws);
                                    for (int j = 0; j < nt; j++) {
                                        float *dst = ws.moe_acc.data() + (size_t)tids[j] * D;
                                        const float *src = ws.ot.data() + (size_t)j * D;
                                        float32x4_t vw = vdupq_n_f32(tws[j]);
                                        for (int d = 0; d < D; d += 4)
                                            vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vld1q_f32(src + d), vw));
                                    }
                                }
                            }
                        });
                        for (int t = 0; t < n_threads; t++) {
                            const float *la = wscratch[t].moe_acc.data();
                            for (int i = 0; i < B * D; i += 4)
                                vst1q_f32(act_x.data() + i, vaddq_f32(vld1q_f32(act_x.data() + i), vld1q_f32(la + i)));
                        }
                    }
                }
                t_moe += (now_s() - tm0);
            }
        }

        // 5. Final RMSNorm + RHT + LM Head on HTP0 HMX!
        if (n_logits > 0) {
            double tl0 = now_s();
            int b_start = B - n_logits;
            for (int i = 0; i < n_logits; i++) {
                float *nr = act_norm.data() + (size_t)i * D;
                rms_norm_f32(act_x.data() + (size_t)(b_start + i) * D, output_norm, nr, D, hdr.rms_eps);
                memcpy(act_rot.data() + (size_t)i * D, nr, (size_t)D * 4);
                rht_inplace(act_rot.data() + (size_t)i * D, D);
            }
            htp.run_linear(tp, htp.lm_head, act_rot.data(), n_logits, D, (int)hdr.vocab_size, act_logits.data());
            t_lmhead += (now_s() - tl0);
        }
    }

    int argmax_logits(int idx = 0) const {
        const float *lg = act_logits.data() + (size_t)idx * hdr.vocab_size;
        int best = 0; float bv = lg[0];
        for (uint32_t i = 1; i < hdr.vocab_size; i++) if (lg[i] > bv) { bv = lg[i]; best = (int)i; }
        return best;
    }

    ~Mc5HybridEngine() {
        if (file_map && file_map != MAP_FAILED) munmap(file_map, file_size);
        if (fd >= 0) close(fd);
    }
};

static std::vector<int> draft_ngram(const std::vector<int> &hist, int max_K) {
    std::vector<int> out; int n = (int)hist.size();
    if (n < 3) return out;
    // Require m >= 2 (NEVER trigger on noisy 1-token matches like spaces/newlines!)
    // Use full max_K (up to 15) on strong m >= 3 matches, and smaller K on m == 2 matches.
    for (int m = std::min(6, n - 1); m >= 2; m--) {
        int lim_K = (m >= 3) ? max_K : std::min(max_K, 5);
        for (int pos = n - m - 1; pos >= 0; pos--) {
            bool eq = true;
            for (int j = 0; j < m; j++) if (hist[pos + j] != hist[n - m + j]) { eq = false; break; }
            if (eq) {
                for (int k = 0; k < lim_K && (pos + m + k) < n; k++) out.push_back(hist[pos + m + k]);
                if (!out.empty()) return out;
            }
        }
    }
    return out;
}

static std::string read_file_str(const char *path) {
    FILE *f = fopen(path, "rb"); if (!f) { perror("open prompt"); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    std::string s((size_t)sz, '\0'); fread(s.data(), 1, (size_t)sz, f); fclose(f);
    return s;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
            "Usage: %s -m <model.mc5> [options]\n"
            "  Inference : [-p <prompt>|-f <file>] [-n 48] [-c 2048] [--chat] [--bench-pp N]\n"
            "  Serving   : --serve [--host 127.0.0.1] [--port 18080] [--model-name minicpm5-15b-a2.5b] [--idle-unload 180] [--lazy-load] [--kv-slots 4] [--kv-max-mb 1536]\n"
            "  Hybrid    : [--htp-lib ./lib] [--npu-frac 0.85] [--dec-dev gpu|npu-gpu|cpu] [--no-gpu] [--threads 4] [--kv-type q8|q8q4|q4|f16]\n"
            "  SpecDecode: [--spec none|ngram|self|bench-verify] [--draft-k 5] [--draft-topk 2] [--draft-skip 2]\n",
            argv[0]);
        return 1;
    }
    const char *model_path = nullptr, *prompt_file = nullptr, *htp_lib = "./lib";
    std::string prompt = "Hello", host = "127.0.0.1", model_name = "minicpm5-15b-a2.5b", spec_mode = "none", dec_dev = "gpu", kv_type_str = "q8";
    int n_gen = 48, ctx_len = 0, topk = -1, cache_slots = 0, pin_layers = -1, ram_mb = 3450, n_threads = 4, draft_k = 5, draft_topk = 2, draft_skip = 0, bench_pp = 0, port = 18080, idle_unload = 0, kv_slots = 4, kv_max_mb = 1536;
    float exp_mass = 1.0f, npu_frac = 0.85f;
    bool use_chat = false, preload = true, warmup_run = false, serve_mode = false, default_thinking = false, use_gpu = true, lazy_load = false;

    for (int i = 1; i < argc; i++) {
        if      (strcmp(argv[i], "-m") == 0 && i+1<argc) model_path = argv[++i];
        else if (strcmp(argv[i], "-p") == 0 && i+1<argc) prompt = argv[++i];
        else if (strcmp(argv[i], "-f") == 0 && i+1<argc) prompt_file = argv[++i];
        else if (strcmp(argv[i], "-n") == 0 && i+1<argc) n_gen = atoi(argv[++i]);
        else if (strcmp(argv[i], "-c") == 0 && i+1<argc) ctx_len = atoi(argv[++i]);
        else if (strcmp(argv[i], "--htp-lib") == 0 && i+1<argc) htp_lib = argv[++i];
        else if (strcmp(argv[i], "--npu-frac") == 0 && i+1<argc) npu_frac = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--dec-dev") == 0 && i+1<argc) dec_dev = argv[++i];
        else if (strcmp(argv[i], "--pin-layers") == 0 && i+1<argc) pin_layers = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ram-mb") == 0 && i+1<argc) ram_mb = atoi(argv[++i]);
        else if (strcmp(argv[i], "--no-gpu") == 0) use_gpu = false;
        else if (strcmp(argv[i], "--top-k") == 0 && i+1<argc) topk = atoi(argv[++i]);
        else if (strcmp(argv[i], "--exp-mass") == 0 && i+1<argc) exp_mass = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--cache-slots") == 0 && i+1<argc) cache_slots = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i+1<argc) n_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--spec") == 0 && i+1<argc) spec_mode = argv[++i];
        else if (strcmp(argv[i], "--draft-k") == 0 && i+1<argc) draft_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--draft-topk") == 0 && i+1<argc) draft_topk = atoi(argv[++i]);
        else if (strcmp(argv[i], "--draft-skip") == 0 && i+1<argc) draft_skip = atoi(argv[++i]);
        else if (strcmp(argv[i], "--chat") == 0) use_chat = true;
        else if (strcmp(argv[i], "--no-preload") == 0) preload = false;
        else if (strcmp(argv[i], "--warmup") == 0) warmup_run = true;
        else if (strcmp(argv[i], "--bench-pp") == 0 && i+1<argc) bench_pp = atoi(argv[++i]);
        else if (strcmp(argv[i], "--serve") == 0) serve_mode = true;
        else if (strcmp(argv[i], "--host") == 0 && i+1<argc) host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i+1<argc) port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--model-name") == 0 && i+1<argc) model_name = argv[++i];
        else if (strcmp(argv[i], "--kv-type") == 0 && i+1<argc) kv_type_str = argv[++i];
        else if (strcmp(argv[i], "--kv-slots") == 0 && i+1<argc) kv_slots = atoi(argv[++i]);
        else if (strcmp(argv[i], "--kv-max-mb") == 0 && i+1<argc) kv_max_mb = atoi(argv[++i]);
        else if (strcmp(argv[i], "--idle-unload") == 0 && i+1<argc) idle_unload = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lazy-load") == 0) lazy_load = true;
        else if (strcmp(argv[i], "--thinking") == 0) default_thinking = true;
    }
    if (!model_path) return 1;
    if (ctx_len <= 0) ctx_len = serve_mode ? 131072 : std::max(1024, bench_pp + n_gen + 64);
    if (prompt_file) prompt = read_file_str(prompt_file);
    if (use_chat) prompt = "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

    double t_load0 = now_s();
    Mc5HybridEngine eng;
    eng.npu_moe_frac = npu_frac;
    eng.dec_moe_dev = dec_dev;
    eng.pin_layers = pin_layers;
    eng.ram_mb_budget = ram_mb;
    eng.kv_type = mc5_kv::parse_kv_type(kv_type_str.c_str());
    eng.kv_max_slots = kv_slots;
    eng.kv_max_mb = kv_max_mb;
    if (serve_mode && lazy_load) {
        eng.load_lazy(model_path, htp_lib, ctx_len, cache_slots, n_threads, preload, use_gpu);
        if (topk > 0) eng.active_topk = topk;
        eng.exp_mass_thresh = exp_mass;
        mc5_srv::run_http_server(eng, host, port, model_name, default_thinking, spec_mode, draft_k, idle_unload);
        return 0;
    }
    eng.load(model_path, htp_lib, ctx_len, cache_slots, n_threads, preload, use_gpu);
    if (topk > 0) eng.active_topk = topk;
    eng.exp_mass_thresh = exp_mass;
    printf("[mc5-v5.9-hybrid] Load: %.2fs | kv=%s | npu_frac=%.2f | gpu=%d | pin=%dL | cpu=%dT | top-k=%d | spec=%s | VmRSS=%zuMB\n",
           now_s() - t_load0, mc5_kv::kv_type_name(eng.kv_type), eng.npu_moe_frac, (int)eng.use_gpu, eng.pin_layers, n_threads, eng.active_topk, spec_mode.c_str(), get_vm_rss_mb());

    if (serve_mode) {
        mc5_srv::run_http_server(eng, host, port, model_name, default_thinking, spec_mode, draft_k, idle_unload);
        return 0;
    }

    std::vector<int> tokens;
    if (bench_pp > 0) {
        tokens.resize(bench_pp);
        for (int i = 0; i < bench_pp; i++) tokens[i] = 100 + (i % 5000);
    } else {
        tokens = eng.tok.encode(prompt);
        if (tokens.empty() || tokens[0] != (int)eng.hdr.bos_token_id)
            tokens.insert(tokens.begin(), (int)eng.hdr.bos_token_id);
    }
    if ((int)tokens.size() >= ctx_len - n_gen - 16) tokens.resize(ctx_len - n_gen - 16);
    int n_p = (int)tokens.size();
    printf("[mc5-v5-hybrid] Prompt tokens: %d\n", n_p);

    if (warmup_run) {
        for (int w = 0; w < 2; w++) {
            for (int off = 0; off < n_p; ) {
                int b = eng.safe_prefill_chunk(off, n_p - off);
                eng.forward(tokens.data() + off, b, off, (off + b == n_p) ? 1 : 0);
                off += b;
            }
        }
    }

    eng.t_dense = eng.t_attn = eng.t_moe = eng.t_lmhead = 0;
    eng.htp.reset_prof();
    long mf0 = get_majflt();
    double tp0 = now_s();
    for (int off = 0; off < n_p; ) {
        int b = eng.safe_prefill_chunk(off, n_p - off);
        eng.forward(tokens.data() + off, b, off, (off + b == n_p) ? 1 : 0);
        off += b;
    }
    double tp_dt = now_s() - tp0;
    printf("[perf] Prefill: %d tok in %.3fs = %.2f t/s  (dense=%.3fs attn=%.3fs moe=%.3fs lm=%.3fs) | VmRSS=%zuMB majflt=%ld\n",
           n_p, tp_dt, n_p / tp_dt, eng.t_dense, eng.t_attn, eng.t_moe, eng.t_lmhead, get_vm_rss_mb(), get_majflt() - mf0);
    printf("[prof-pp] fill0=%.3fs alloc=%.3fs gather=%.3fs htp=%.3fs ovl=%.3fs wall=%.3fs scatter=%.3fs\n",
           eng.htp.p_fill0, eng.htp.p_alloc, eng.htp.p_gather, eng.htp.p_htp, eng.htp.p_ovl, eng.htp.p_wall, eng.htp.p_scatter);

    if (spec_mode == "bench-verify") {
        int bs[5] = {1, 4, 8, 12, 16};
        for (int bi = 0; bi < 5; bi++) {
            int B = bs[bi];
            std::vector<int> vtoks(B);
            for (int i = 0; i < B; i++) vtoks[i] = 200 + i * 37;
            eng.t_dense = eng.t_attn = eng.t_moe = eng.t_lmhead = 0;
            int reps = 6;
            double tv0 = now_s();
            for (int r = 0; r < reps; r++) eng.forward(vtoks.data(), B, n_p, B);
            double dt = (now_s() - tv0) / reps;
            printf("[verify-bench] B=%2d: %6.2f ms/step (dense=%5.1fms attn=%4.1fms moe=%5.1fms lm=%4.1fms) -> %.1f t/s (@100%%) | %.1f t/s (@75%%)\n",
                   B, dt * 1000.0, eng.t_dense/reps*1000, eng.t_attn/reps*1000, eng.t_moe/reps*1000, eng.t_lmhead/reps*1000,
                   B / dt, (B * 0.75) / dt);
        }
        return 0;
    }

    int stop_tok = -1;
    auto sit = eng.tok.tok2id.find("<|im_end|>");
    if (sit != eng.tok.tok2id.end()) stop_tok = sit->second;
    auto is_stop = [&](int t) { return t == (int)eng.hdr.eos_token_id || (stop_tok >= 0 && t == stop_tok); };

    eng.t_dense = eng.t_attn = eng.t_moe = eng.t_lmhead = 0;
    int next_tok = eng.argmax_logits(0);
    std::vector<int> hist = tokens;
    int cur_pos = n_p, generated = 0, spec_steps = 0, spec_drafted = 0, spec_accepted = 0;

    printf("\n--- OUTPUT ---\n");
    std::string s0 = eng.tok.decode_token(next_tok);
    fwrite(s0.data(), 1, s0.size(), stdout); fflush(stdout);
    hist.push_back(next_tok); generated++;

    double td0 = now_s();
    int cur_k = std::min(draft_k, 8);
    while (generated < n_gen && cur_pos < ctx_len - draft_k - 2) {
        if (is_stop(next_tok)) break;
        if (spec_mode == "ngram" || spec_mode == "self") {
            std::vector<int> dtoks;
            if (spec_mode == "ngram") {
                dtoks = draft_ngram(hist, cur_k);
            } else {
                // Hybrid Speculative: free adaptive N-gram first, else fast Self-Draft!
                dtoks = draft_ngram(hist, cur_k);
                if (dtoks.empty()) {
                    int dt = next_tok, dpos = cur_pos;
                    int sk = std::min(draft_k, 4);
                    for (int k = 0; k < sk && dpos < ctx_len - 2; k++) {
                        eng.forward(&dt, 1, dpos, 1, draft_topk, draft_skip);
                        dpos++;
                        dt = eng.argmax_logits(0);
                        dtoks.push_back(dt);
                        if (is_stop(dt)) break;
                    }
                }
            }
            if (!dtoks.empty()) {
                int K = (int)dtoks.size();
                std::vector<int> batch(K + 1); batch[0] = next_tok;
                for (int i = 0; i < K; i++) batch[i + 1] = dtoks[i];
                eng.forward(batch.data(), K + 1, cur_pos, K + 1);
                spec_steps++; spec_drafted += K;
                int acc = 0;
                for (int i = 0; i < K; i++) {
                    int pred = eng.argmax_logits(i);
                    if (pred == dtoks[i]) {
                        acc++; spec_accepted++;
                        std::string s = eng.tok.decode_token(pred); fwrite(s.data(), 1, s.size(), stdout);
                        hist.push_back(pred); generated++;
                        if (is_stop(pred) || generated >= n_gen) { next_tok = pred; goto done_gen; }
                    } else {
                        next_tok = pred;
                        std::string s = eng.tok.decode_token(next_tok); fwrite(s.data(), 1, s.size(), stdout);
                        hist.push_back(next_tok); generated++; cur_pos += acc + 1;
                        cur_k = std::max(4, std::min(draft_k, acc + 3));
                        goto next_sp;
                    }
                }
                next_tok = eng.argmax_logits(K);
                cur_k = std::min(draft_k, cur_k + 4);
                { std::string s = eng.tok.decode_token(next_tok); fwrite(s.data(), 1, s.size(), stdout);
                  hist.push_back(next_tok); generated++; cur_pos += K + 1; }
            next_sp: fflush(stdout); continue;
            }
        }
        eng.forward(&next_tok, 1, cur_pos, 1);
        cur_pos++;
        next_tok = eng.argmax_logits(0);
        std::string s = eng.tok.decode_token(next_tok); fwrite(s.data(), 1, s.size(), stdout); fflush(stdout);
        hist.push_back(next_tok); generated++;
    }
done_gen:
    double td_dt = now_s() - td0;
    int dec_toks = std::max(1, generated - 1);
    printf("\n--- END ---\n");
    printf("[perf] Decode : %d tok in %.3fs = %.2f t/s  (dense=%.3fs attn=%.3fs moe=%.3fs lm=%.3fs) | VmRSS=%zuMB\n",
           dec_toks, td_dt, dec_toks / td_dt, eng.t_dense, eng.t_attn, eng.t_moe, eng.t_lmhead, get_vm_rss_mb());
    if (spec_steps > 0)
        printf("[spec] steps=%d drafted=%d accepted=%d (acc=%.1f%%, avg_tok/step=%.2f)\n",
               spec_steps, spec_drafted, spec_accepted, 100.0 * spec_accepted / std::max(1, spec_drafted),
               (double)(spec_accepted + spec_steps) / spec_steps);
    return 0;
}
