#include "mc5_format.h"
#include "mc5_kernels.h"
#include "mc5_attn_i8mm.h"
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
#include <chrono>
#include <fcntl.h>
#include <unistd.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/resource.h>

static long get_majflt() {
    struct rusage ru; getrusage(RUSAGE_SELF, &ru); return ru.ru_majflt;
}

static double now_s() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static size_t get_vm_rss_mb() {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    size_t kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) { sscanf(line + 6, "%zu", &kb); break; }
    }
    fclose(f);
    return kb / 1024;
}

// ============================================================================
// Persistent Pinned Spin-Barrier Thread Pool
//   Slot 0 = Core 7 (Prime SME unit)
//   Slot 1 = Core 0 (Perf SME unit)
//   Slot 2 = Core 6 (Prime NEON/I8MM)
//   Slots 3..7 = Cores 1..5 (Perf NEON/I8MM)
// ============================================================================
struct ThreadPool {
    static constexpr int MAX_W = 8;
    const int cpu_map[MAX_W] = {7, 0, 6, 1, 2, 3, 4, 5};
    // Cumulative strip weights out of 1000 matching Core 7(Prime), Core 0(Perf), Core 6(Prime), Cores 1..5(Perf)
    // Primes (slots 0, 2) get 160/1000 each; Perf (slots 1, 3..7) get ~113/1000 each.
    int w_cum[MAX_W + 1] = {0, 160, 273, 433, 546, 659, 772, 886, 1000};
    int n_workers = 8;

    std::thread threads[MAX_W];
    std::atomic<uint64_t> gen{0};
    std::atomic<int> active_n{0};
    std::atomic<int> done_cnt{0};
    std::atomic<bool> stop{false};
    std::function<void(int, int)> cur_fn;

    void init(int nw) {
        n_workers = std::max(2, std::min(MAX_W, nw));
        cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu_map[0], &set);
        sched_setaffinity(0, sizeof(set), &set);
        for (int i = 1; i < n_workers; i++) {
            threads[i] = std::thread([this, i]() {
                cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu_map[i], &s);
                sched_setaffinity(0, sizeof(s), &s);
                uint64_t my_gen = 0;
                while (!stop.load(std::memory_order_relaxed)) {
                    uint64_t g = gen.load(std::memory_order_acquire);
                    if (g == my_gen) {
                        for (int k = 0; k < 250000; k++) {
                            if (gen.load(std::memory_order_acquire) != my_gen) break;
                            __asm__ volatile("yield");
                        }
                        if (gen.load(std::memory_order_acquire) == my_gen) {
                            sched_yield();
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

    inline void weighted_range(int tid, int nw, int total, int &s0, int &s1) const {
        if (nw == 8) {
            s0 = (total * w_cum[tid]) / 1000;
            s1 = (total * w_cum[tid + 1]) / 1000;
        } else {
            s0 = (total * tid) / nw;
            s1 = (total * (tid + 1)) / nw;
        }
    }

    void run(int nw, const std::function<void(int, int)> &fn) {
        nw = std::min(nw, n_workers);
        if (nw <= 1) { fn(0, 1); return; }
        cur_fn = fn;
        active_n.store(nw, std::memory_order_relaxed);
        done_cnt.store(0, std::memory_order_release);
        gen.fetch_add(1, std::memory_order_release);
        fn(0, nw);
        while (done_cnt.load(std::memory_order_acquire) < nw - 1) __asm__ volatile("yield");
    }

    void run_sme(const std::function<void(int, int)> &fn) { run(2, fn); }
    void run_all(const std::function<void(int, int)> &fn) { run(n_workers, fn); }

    ~ThreadPool() {
        stop.store(true, std::memory_order_release);
        gen.fetch_add(1, std::memory_order_release);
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
        std::vector<std::string> syms;
        syms.reserve(chunk.size());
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
        for (const auto &s : syms) {
            auto it = tok2id.find(s);
            if (it != tok2id.end()) out.push_back(it->second);
        }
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

    void pretokenize_and_encode(const std::string &text, size_t cur, size_t end, std::vector<int> &out) const {
        while (cur < end) {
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
            if (is_cp_digit(cp0)) {
                size_t e = cur + l0; int cnt = 1;
                while (e < end && cnt < 3) { size_t ln = 0; if (!is_cp_digit(next_utf8_cp(text, e, end, ln))) break; e += ln; cnt++; }
                encode_chunk(text.substr(cur, e - cur), out); cur = e; continue;
            }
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
            if (is_cp_space(cp0)) {
                size_t e = cur;
                while (e < end && is_cp_space((unsigned char)text[e]) && !is_cp_nl((unsigned char)text[e])) e++;
                if (e < end && is_cp_nl((unsigned char)text[e])) {
                    while (e < end && is_cp_nl((unsigned char)text[e])) e++;
                    encode_chunk(text.substr(cur, e - cur), out); cur = e; continue;
                }
                if (e - cur > 1 && e < end && !is_cp_digit((unsigned char)text[e])) e--;
                encode_chunk(text.substr(cur, e - cur), out); cur = e; continue;
            }
            encode_chunk(text.substr(cur, l0), out); cur += l0;
        }
    }

    std::vector<int> encode(const std::string &text) const {
        std::vector<int> out;
        size_t pos = 0;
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
// Explicit Per-Layer LRU Expert Cache (supports per-layer strides!)
// ============================================================================
struct ExpertCache {
    int n_moe_layers = 0, n_experts = 160, slots_per_layer = 0, fd = -1;
    uint64_t off_experts = 0;
    uint64_t rel_layer[64]{};
    uint64_t stride_layer[64]{};
    uint8_t *pool[64]{};
    std::vector<int> slot_to_exp, exp_to_slot;
    std::vector<uint64_t> lru_ts;
    uint64_t tick = 0;
    std::atomic<uint64_t> hits{0}, misses{0};

    void init(int fd_, const Mc5Header &hdr, int slots) {
        fd = fd_; n_moe_layers = (int)(hdr.n_layers - hdr.n_dense_layers);
        n_experts = (int)hdr.n_experts; slots_per_layer = slots;
        off_experts = hdr.off_experts;
        if (slots <= 0) return;
        size_t total = 0;
        for (int ml = 0; ml < n_moe_layers; ml++) {
            int l = ml + (int)hdr.n_dense_layers;
            rel_layer[ml] = hdr.rel_layer_experts[l];
            stride_layer[ml] = hdr.layer_exp_stride[l];
            size_t lsz = (size_t)slots * stride_layer[ml];
            if (posix_memalign((void **)&pool[ml], 4096, lsz) != 0) {
                fprintf(stderr, "OOM allocating expert cache!\n"); exit(1);
            }
            total += lsz;
        }
        slot_to_exp.assign((size_t)n_moe_layers * slots, -1);
        exp_to_slot.assign((size_t)n_moe_layers * n_experts, -1);
        lru_ts.assign((size_t)n_moe_layers * slots, 0);
        printf("[cache] Explicit LRU pool: %d slots/layer = %.1f MB\n", slots, total / 1e6);
    }

    void fetch_layer(int ml, const int *eids, int n_eids, const uint8_t **ptrs, ThreadPool &tp) {
        struct Miss { int idx, eid, slot; };
        Miss miss_list[256];
        int n_miss = 0;
        int *e2s = exp_to_slot.data() + (size_t)ml * n_experts;
        int *s2e = slot_to_exp.data() + (size_t)ml * slots_per_layer;
        uint64_t *ts = lru_ts.data() + (size_t)ml * slots_per_layer;
        uint8_t *lpool = pool[ml];
        size_t st = (size_t)stride_layer[ml];

        uint64_t cur_t = ++tick;
        for (int i = 0; i < n_eids; i++) {
            int e = eids[i];
            int s = e2s[e];
            if (s >= 0) {
                ts[s] = cur_t; ptrs[i] = lpool + (size_t)s * st;
                hits.fetch_add(1, std::memory_order_relaxed);
            } else {
                miss_list[n_miss++] = {i, e, -1};
            }
        }
        if (n_miss == 0) return;
        for (int m = 0; m < n_miss; m++) {
            int best_s = 0; uint64_t best_t = UINT64_MAX;
            for (int s = 0; s < slots_per_layer; s++) {
                if (s2e[s] < 0) { best_s = s; break; }
                if (ts[s] < best_t) { best_t = ts[s]; best_s = s; }
            }
            if (s2e[best_s] >= 0) e2s[s2e[best_s]] = -1;
            s2e[best_s] = miss_list[m].eid;
            e2s[miss_list[m].eid] = best_s;
            ts[best_s] = cur_t;
            miss_list[m].slot = best_s;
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
                    if (r <= 0) { perror("pread expert"); exit(1); }
                    got += (size_t)r;
                }
            }
        });
    }

    ~ExpertCache() { for (int i = 0; i < 64; i++) free(pool[i]); }
};

// ============================================================================
// MC5 v2 Inference Engine (Zero Heap Allocs in forward(), Fast Grouped GQA!)
// ============================================================================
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
        exq.resize((size_t)cap_b * D);
        xpack.resize((size_t)cap_b * D);
        hq.resize((size_t)cap_b * F);
        exs.resize(cap_b, 0.0f);
        exsum.resize(cap_b, 0.0f);
        gt.resize((size_t)cap_b * F);
        ut.resize((size_t)cap_b * F);
        ot.resize((size_t)cap_b * D);
        hs.resize(cap_b, 0.0f);
        hsum.resize(cap_b, 0.0f);
    }
};

struct Mc5Engine {
    Mc5Header hdr{};
    BpeTokenizer tok;
    ExpertCache ecache;

    int fd = -1;
    uint8_t *file_map = nullptr;
    size_t file_size = 0;
    uint8_t *dense_pinned = nullptr;

    const uint8_t *embd_base = nullptr;
    size_t embd_row_stride = 0;
    const uint8_t *dense_base = nullptr;
    const uint8_t *experts_base = nullptr;
    const float   *output_norm = nullptr;
    const uint8_t *lm_head = nullptr;
    LayerDensePtrs layers[64];

    std::vector<float> rope_cos, rope_sin;
    bool rope_neox = true;

    int max_ctx = 1024;
    int max_batch = 512;
    std::vector<int> single_kv_tokens;
    bool is_loaded() const { return true; }
    void ensure_loaded() {}
    void unload() {}
    std::pair<int, int> select_kv_slot(const std::vector<int> &new_tokens) {
        int lim = std::min((int)single_kv_tokens.size(), std::max(0, (int)new_tokens.size() - 1));
        int c = 0; while (c < lim && single_kv_tokens[c] == new_tokens[c]) c++;
        return {0, c};
    }
    std::vector<int> &active_kv_tokens() { return single_kv_tokens; }
    int kv_slot_count() const { return 1; }
    double kv_used_mb() const { return (double)single_kv_tokens.size() * 28.0 / 1024.0; }
    double kv_max_pool_mb() const { return (double)max_ctx * 28.0 / 1024.0; }
    void release_kv_from(int) const {}
    int safe_prefill_chunk(int, int rem) const { return std::min(max_batch, rem); }
    std::vector<__fp16> k_cache, v_cache;

    // Static reusable activation arenas (0 mallocs during forward!)
    std::vector<float>  act_x, act_norm, act_q, act_k, act_v, act_gate, act_attn, act_ff1, act_ff2, act_moe, act_logits;
    std::vector<int8_t> act_xq, act_xpack, act_xpack_i8, norm_xq;
    std::vector<float>  act_xs, act_xsum, norm_xs, norm_xsum;
    SmeAttnScratch      attn_scratch;

    // Pre-allocated MoE routing buckets (ZERO std::vector reallocs!)
    std::vector<int>   exp_cnt;       // [E]
    std::vector<int>   exp_tok_ids;   // [E * max_batch]
    std::vector<float> exp_tok_w;     // [E * max_batch]
    std::vector<int>   tok_k;         // [max_batch]
    std::vector<int>   tok_eids;      // [max_batch * 32]
    std::vector<float> tok_ew;        // [max_batch * 32]
    WorkerScratch      wscratch[8];

    int active_topk = 16;
    float exp_mass_thresh = 1.0f;
    int n_threads = 8;

    // ThreadPool declared LAST so it is destroyed FIRST (before buffers/mmap)!
    ThreadPool tp;

    double t_dense = 0, t_attn = 0, t_moe = 0, t_lmhead = 0;

    void load(const char *path, int ctx_len, int cache_slots, int n_th, bool preload_ram) {
        max_ctx = ctx_len;
        n_threads = n_th;
        tp.init(n_threads);

        fd = open(path, O_RDONLY);
        if (fd < 0) { perror("open mc5"); exit(1); }
        struct stat st; fstat(fd, &st);
        file_size = (size_t)st.st_size;
        file_map = (uint8_t *)mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (file_map == MAP_FAILED) { perror("mmap mc5"); exit(1); }

        memcpy(&hdr, file_map, sizeof(hdr));
        if (hdr.magic != MC5_MAGIC || hdr.version != MC5_VERSION) {
            fprintf(stderr, "Invalid MC5 v2 file (ver=%u)!\n", hdr.version); exit(1);
        }
        active_topk = (int)hdr.n_experts_used;
        tok.load(file_map + hdr.off_tokenizer);

        embd_base = file_map + hdr.off_embd;
        embd_row_stride = (4 + hdr.n_embd + 15) & ~size_t(15);
        experts_base = file_map + hdr.off_experts;

        madvise((void *)embd_base, hdr.size_embd, MADV_RANDOM);
        // Pin dense weights (~580 MB: all 28L attn + blk.0 + shared + lm_head) in anonymous RAM
        // so Android page-cache pressure NEVER evicts dense weights during decode/serving!
        if (posix_memalign((void **)&dense_pinned, 4096, hdr.size_dense) == 0) {
            size_t got = 0;
            while (got < hdr.size_dense) {
                ssize_t r = pread(fd, dense_pinned + got, hdr.size_dense - got, (off_t)(hdr.off_dense + got));
                if (r <= 0) { perror("pread dense"); exit(1); }
                got += (size_t)r;
            }
            dense_base = dense_pinned;
            madvise((void *)(file_map + hdr.off_dense), hdr.size_dense, MADV_DONTNEED);
        } else {
            dense_base = file_map + hdr.off_dense;
            madvise((void *)dense_base, hdr.size_dense, MADV_WILLNEED);
        }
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
            auto next = [&](size_t sz) -> const uint8_t * {
                const uint8_t *r = dense_base + p; p = align64(p + sz); return r;
            };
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

        int half = hdr.head_dim / 2;
        rope_cos.resize((size_t)max_ctx * half);
        rope_sin.resize((size_t)max_ctx * half);
        for (int i = 0; i < half; i++) {
            float inv_f = 1.0f / powf(hdr.rope_freq_base, (float)(2 * i) / (float)hdr.head_dim);
            for (int pos = 0; pos < max_ctx; pos++) {
                float ang = (float)pos * inv_f;
                rope_cos[(size_t)pos * half + i] = cosf(ang);
                rope_sin[(size_t)pos * half + i] = sinf(ang);
            }
        }

        size_t kv_elems = (size_t)hdr.n_layers * max_ctx * kv_dim;
        k_cache.assign(kv_elems, (__fp16)0.0f);
        v_cache.assign(kv_elems, (__fp16)0.0f);

        int B = max_batch;
        int bpad = (B + 31) / 32 * 32;
        act_x.resize((size_t)B * hdr.n_embd);
        act_norm.resize((size_t)B * hdr.n_embd);
        act_q.resize((size_t)B * q_dim);
        act_k.resize((size_t)B * kv_dim);
        act_v.resize((size_t)B * kv_dim);
        act_gate.resize((size_t)B * q_dim);
        act_attn.resize((size_t)B * q_dim);
        act_ff1.resize((size_t)B * hdr.n_ff_dense);
        act_ff2.resize((size_t)B * hdr.n_ff_dense);
        act_moe.resize((size_t)B * hdr.n_embd);
        act_logits.resize((size_t)16 * hdr.vocab_size);
        act_xq.resize((size_t)B * hdr.n_ff_dense);
        act_xpack.resize((size_t)bpad * hdr.n_ff_dense);
        act_xpack_i8.resize((size_t)bpad * hdr.n_ff_dense);
        act_xs.resize(bpad, 0.0f);
        act_xsum.resize(bpad, 0.0f);
        norm_xq.resize((size_t)B * hdr.n_embd);
        norm_xs.resize(bpad, 0.0f);
        norm_xsum.resize(bpad, 0.0f);

        exp_cnt.resize(hdr.n_experts);
        exp_tok_ids.resize((size_t)hdr.n_experts * B);
        exp_tok_w.resize((size_t)hdr.n_experts * B);
        tok_k.resize(B);
        tok_eids.resize((size_t)B * 32);
        tok_ew.resize((size_t)B * 32);
        for (int t = 0; t < n_threads; t++) {
            int init_b = (t < 2) ? B : 96;
            wscratch[t].init(init_b, B, (int)hdr.n_embd, (int)hdr.n_ff_exp);
        }

        const char *qname = [](uint32_t q) { return q==MC5_Q4_ROW?"Q4":(q==MC5_Q3_ROW?"Q3":"Q2"); }(hdr.exp_gu_quant[hdr.n_layers-1]);
        const char *dname = [](uint32_t q) { return q==MC5_Q4_ROW?"Q4":(q==MC5_Q3_ROW?"Q3":"Q2"); }(hdr.exp_dn_quant[hdr.n_layers-1]);
        printf("[mc5-v2] Loaded %s: %uL (d=%u, %uE top-%u, dense=Q4, exp_gu=%s, exp_dn=%s) | KV=%.1fMB | VmRSS=%zuMB\n",
               path, hdr.n_layers, hdr.n_embd, hdr.n_experts, hdr.n_experts_used,
               qname, dname, kv_elems * 4.0 / 1e6, get_vm_rss_mb());
    }

    void quant_and_pack(const float *X, int B, int K) {
        if (B == 1) {
            act_xs[0] = quantize_row_i8(X, act_xq.data(), K, &act_xsum[0]);
        } else if (B <= 16) {
            tp.run_all([&](int tid, int nw) {
                int b0 = (B * tid) / nw, b1 = (B * (tid + 1)) / nw;
                for (int b = b0; b < b1; b++)
                    act_xs[b] = quantize_row_i8(X + (size_t)b * K, act_xq.data() + (size_t)b * K, K, &act_xsum[b]);
            });
            for (int b = B; b < 16; b++) { act_xs[b] = 0.0f; act_xsum[b] = 0.0f; }
            pack_x_sme16(act_xq.data(), B, K, act_xpack.data());
        } else {
            int n_tiles32 = (B + 31) / 32;
            int nk4 = K / 4, nk8 = K / 8;
            size_t tile_stride = (size_t)nk4 * 128;
            // Fused parallel quantize + SME32 pack + I8MM pack per 32-token tile (1 barrier + hot L1!)
            tp.run_all([&](int tid, int nw) {
                for (int t = tid; t < n_tiles32; t += nw) {
                    int n0 = t * 32, n1 = std::min(B, n0 + 32);
                    for (int b = n0; b < n1; b++)
                        act_xs[b] = quantize_row_i8(X + (size_t)b * K, act_xq.data() + (size_t)b * K, K, &act_xsum[b]);
                    for (int b = n1; b < n0 + 32; b++) { act_xs[b] = 0.0f; act_xsum[b] = 0.0f; }
                    // Pack for SME2 (32-token tile)
                    int8_t *dst = act_xpack.data() + (size_t)t * tile_stride;
                    for (int k4 = 0; k4 < nk4; k4++) {
                        int32_t *d0 = (int32_t *)(dst + (size_t)k4 * 128);
                        int32_t *d1 = d0 + 16;
                        for (int i = 0; i < 16; i++) {
                            d0[i] = (n0 + i < B)      ? *(const int32_t *)(act_xq.data() + (size_t)(n0 + i) * K + k4 * 4) : 0;
                            d1[i] = (n0 + 16 + i < B) ? *(const int32_t *)(act_xq.data() + (size_t)(n0 + 16 + i) * K + k4 * 4) : 0;
                        }
                    }
                    // Pack for I8MM (16 token-pairs inside this 32-token tile, still hot in L1!)
                    int p_end = std::min(16, (n1 - n0 + 1) / 2);
                    for (int pi = 0; pi < p_end; pi++) {
                        int p = t * 16 + pi;
                        int a = n0 + pi * 2, b2 = a + 1;
                        int8_t *idst = act_xpack_i8.data() + (size_t)p * nk8 * 16;
                        const int64_t *sa = (const int64_t *)(act_xq.data() + (size_t)a * K);
                        const int64_t *sb2 = (b2 < B) ? (const int64_t *)(act_xq.data() + (size_t)b2 * K) : nullptr;
                        for (int k8 = 0; k8 < nk8; k8++) {
                            int64_t *d = (int64_t *)(idst + (size_t)k8 * 16);
                            d[0] = sa[k8];
                            d[1] = sb2 ? sb2[k8] : 0;
                        }
                    }
                }
            });
        }
    }

    void linear_prequant(
        const uint8_t *mat, uint32_t qtype, int M, int K,
        const int8_t *Xq, const int8_t *Xpack, const float *sX, const float *sumX,
        float *Y, int B
    ) {
        int mtiles = M / 32;
        if (B == 1) {
            const float *row_s = (const float *)mat;
            const uint8_t *tiles = mat + mc5_row_scales_bytes(M);
            size_t sb = mc5_strip_bytes(K, qtype);
            float xs0 = sX[0], xsum0 = sumX[0];
            tp.run_all([&](int tid, int nw) {
                int m0, m1;
                tp.weighted_range(tid, nw, mtiles, m0, m1);
                for (int mt = m0; mt < m1; mt++)
                    neon_gemv_strip(qtype, tiles + (size_t)mt * sb, row_s + mt * 32, Xq, xs0, xsum0, Y + mt * 32, K);
            });
        } else if (B <= 16) {
            int split = (mtiles * 60 + 50) / 100;
            if (mtiles < 4) {
                sme_enter();
                sme_gemm_32x16_nostart(mat, qtype, M, K, Xpack, sX, sumX, Y, B, 0, mtiles);
                sme_exit();
            } else {
                tp.run_sme([&](int tid, int) {
                    int m0 = (tid == 0) ? 0 : split, m1 = (tid == 0) ? split : mtiles;
                    sme_enter();
                    sme_gemm_32x16_nostart(mat, qtype, M, K, Xpack, sX, sumX, Y, B, m0, m1);
                    sme_exit();
                });
            }
        } else {
            // Heterogeneous 2-SME + (nw-2)-I8MM dynamic work-stealing across ALL cores!
            std::atomic<int> next_mt{0};
            tp.run_all([&](int tid, int) {
                if (tid < 2) {
                    sme_enter();
                    while (true) {
                        int m0 = next_mt.fetch_add(4, std::memory_order_relaxed);
                        if (m0 >= mtiles) break;
                        int m1 = std::min(mtiles, m0 + 4);
                        sme_gemm_32x32_nostart(mat, qtype, M, K, Xpack, sX, sumX, Y, B, m0, m1);
                    }
                    sme_exit();
                } else {
                    while (true) {
                        int m0 = next_mt.fetch_add(2, std::memory_order_relaxed);
                        if (m0 >= mtiles) break;
                        int m1 = std::min(mtiles, m0 + 2);
                        i8mm_gemm_range(mat, qtype, M, K, act_xpack_i8.data(), sX, sumX, Y, B, m0, m1);
                    }
                }
            });
        }
    }

    // Fused heterogeneous 2-SME + (nw-2)-I8MM for multiple matrices sharing the same input X (B > 16)
    struct MatDesc { const uint8_t *mat; int M; float *Y; };
    void linear_multi_prefill(const MatDesc *descs, int n_mats, uint32_t qtype, int K, int B) {
        int off[8]; int total_mt = 0;
        for (int i = 0; i < n_mats; i++) { off[i] = total_mt; total_mt += descs[i].M / 32; }
        std::atomic<int> next_t{0};
        tp.run_all([&](int tid, int) {
            auto run_chunk = [&](int t0, int t1, bool use_sme) {
                while (t0 < t1) {
                    int mi = 0;
                    while (mi + 1 < n_mats && t0 >= off[mi + 1]) mi++;
                    int lim = (mi + 1 < n_mats) ? off[mi + 1] : total_mt;
                    int seg_end = std::min(t1, lim);
                    int m0 = t0 - off[mi], m1 = seg_end - off[mi];
                    if (use_sme)
                        sme_gemm_32x32_nostart(descs[mi].mat, qtype, descs[mi].M, K, act_xpack.data(), act_xs.data(), act_xsum.data(), descs[mi].Y, B, m0, m1);
                    else
                        i8mm_gemm_range(descs[mi].mat, qtype, descs[mi].M, K, act_xpack_i8.data(), act_xs.data(), act_xsum.data(), descs[mi].Y, B, m0, m1);
                    t0 = seg_end;
                }
            };
            if (tid < 2) {
                sme_enter();
                while (true) {
                    int t0 = next_t.fetch_add(4, std::memory_order_relaxed);
                    if (t0 >= total_mt) break;
                    run_chunk(t0, std::min(total_mt, t0 + 4), true);
                }
                sme_exit();
            } else {
                while (true) {
                    int t0 = next_t.fetch_add(2, std::memory_order_relaxed);
                    if (t0 >= total_mt) break;
                    run_chunk(t0, std::min(total_mt, t0 + 2), false);
                }
            }
        });
    }

    // Single expert on NEON (n_toks == 1)
    inline void run_expert_neon1(
        int l, const uint8_t *exp_ptr, const int8_t *xq, float xs, float xsum, WorkerScratch &ws
    ) const {
        int D = hdr.n_embd, F = hdr.n_ff_exp;
        uint32_t qgu = hdr.exp_gu_quant[l], qdn = hdr.exp_dn_quant[l];
        size_t sz_gu = (size_t)hdr.layer_exp_sz_gu[l];
        const uint8_t *eg = exp_ptr, *eu = exp_ptr + sz_gu, *ed = exp_ptr + 2 * sz_gu;

        const float *rs_g = (const float *)eg, *rs_u = (const float *)eu, *rs_d = (const float *)ed;
        const uint8_t *tg = eg + mc5_row_scales_bytes(F);
        const uint8_t *tu = eu + mc5_row_scales_bytes(F);
        const uint8_t *td = ed + mc5_row_scales_bytes(D);
        size_t sb_d = mc5_strip_bytes(D, qgu);
        size_t sb_f = mc5_strip_bytes(F, qdn);
        float *gt = ws.gt.data(), *ut = ws.ut.data(), *ot = ws.ot.data();
        int8_t *hq = ws.hq.data();

        for (int mt = 0; mt < F / 32; mt++) {
            neon_gemv_strip(qgu, tg + (size_t)mt * sb_d, rs_g + mt * 32, xq, xs, xsum, gt + mt * 32, D);
            neon_gemv_strip(qgu, tu + (size_t)mt * sb_d, rs_u + mt * 32, xq, xs, xsum, ut + mt * 32, D);
        }
        swiglu_inplace_f32(gt, ut, F);
        float hsum = 0.0f;
        float hsc = quantize_row_i8(gt, hq, F, &hsum);
        for (int mt = 0; mt < D / 32; mt++) {
            neon_gemv_strip(qdn, td + (size_t)mt * sb_f, rs_d + mt * 32, hq, hsc, hsum, ot + mt * 32, F);
        }
    }

    // Single expert on SME2 (n_toks >= 2) — ASSUMES caller is ALREADY inside smstart/smstop?
    // NOTE: SwiGLU + quantize uses NEON -> we MUST NOT execute NEON while in streaming mode!
    // Wait: on ARMv9 SME, NEON instructions inside smstart are ILLEGAL (SIGILL)!
    // So we call sme_enter/sme_exit cleanly around the SME blocks (for gate+up TOGETHER = 1 smstart for BOTH gate & up!),
    // then NEON swiglu+quant+pack, then 1 smstart for down!
    // Cuts smstart/smstop by 33% AND keeps 100% legal ISA!
    inline void run_expert_sme(
        int l, const uint8_t *exp_ptr, int n_toks, WorkerScratch &ws
    ) const {
        int D = hdr.n_embd, F = hdr.n_ff_exp;
        uint32_t qgu = hdr.exp_gu_quant[l], qdn = hdr.exp_dn_quant[l];
        size_t sz_gu = (size_t)hdr.layer_exp_sz_gu[l];
        const uint8_t *eg = exp_ptr, *eu = exp_ptr + sz_gu, *ed = exp_ptr + 2 * sz_gu;

        if (n_toks <= 16) {
            pack_x_sme16(ws.exq.data(), n_toks, D, ws.xpack.data());
            sme_enter();
            sme_gemm_32x16_nostart(eg, qgu, F, D, ws.xpack.data(), ws.exs.data(), ws.exsum.data(), ws.gt.data(), n_toks, 0, F / 32);
            sme_gemm_32x16_nostart(eu, qgu, F, D, ws.xpack.data(), ws.exs.data(), ws.exsum.data(), ws.ut.data(), n_toks, 0, F / 32);
            sme_exit();
            swiglu_inplace_f32(ws.gt.data(), ws.ut.data(), n_toks * F);
            for (int t = 0; t < n_toks; t++)
                ws.hs[t] = quantize_row_i8(ws.gt.data() + (size_t)t * F, ws.hq.data() + (size_t)t * F, F, &ws.hsum[t]);
            for (int t = n_toks; t < 16; t++) { ws.hs[t] = 0.0f; ws.hsum[t] = 0.0f; }
            pack_x_sme16(ws.hq.data(), n_toks, F, ws.xpack.data());
            sme_enter();
            sme_gemm_32x16_nostart(ed, qdn, D, F, ws.xpack.data(), ws.hs.data(), ws.hsum.data(), ws.ot.data(), n_toks, 0, D / 32);
            sme_exit();
        } else {
            pack_x_sme32(ws.exq.data(), n_toks, D, ws.xpack.data());
            sme_enter();
            sme_gemm_32x32_nostart(eg, qgu, F, D, ws.xpack.data(), ws.exs.data(), ws.exsum.data(), ws.gt.data(), n_toks, 0, F / 32);
            sme_gemm_32x32_nostart(eu, qgu, F, D, ws.xpack.data(), ws.exs.data(), ws.exsum.data(), ws.ut.data(), n_toks, 0, F / 32);
            sme_exit();
            swiglu_inplace_f32(ws.gt.data(), ws.ut.data(), n_toks * F);
            for (int t = 0; t < n_toks; t++)
                ws.hs[t] = quantize_row_i8(ws.gt.data() + (size_t)t * F, ws.hq.data() + (size_t)t * F, F, &ws.hsum[t]);
            int npad = (n_toks + 31) / 32 * 32;
            for (int t = n_toks; t < npad; t++) { ws.hs[t] = 0.0f; ws.hsum[t] = 0.0f; }
            pack_x_sme32(ws.hq.data(), n_toks, F, ws.xpack.data());
            sme_enter();
            sme_gemm_32x32_nostart(ed, qdn, D, F, ws.xpack.data(), ws.hs.data(), ws.hsum.data(), ws.ot.data(), n_toks, 0, D / 32);
            sme_exit();
        }
    }

    // Single expert on ARMv8.6 I8MM (for the 6 non-SME helper cores during prefill!)
    inline void run_expert_i8mm(
        int l, const uint8_t *exp_ptr, int n_toks, WorkerScratch &ws
    ) const {
        int D = hdr.n_embd, F = hdr.n_ff_exp;
        uint32_t qgu = hdr.exp_gu_quant[l], qdn = hdr.exp_dn_quant[l];
        size_t sz_gu = (size_t)hdr.layer_exp_sz_gu[l];
        const uint8_t *eg = exp_ptr, *eu = exp_ptr + sz_gu, *ed = exp_ptr + 2 * sz_gu;

        pack_x_i8mm(ws.exq.data(), n_toks, D, ws.xpack.data());
        i8mm_gemm_range(eg, qgu, F, D, ws.xpack.data(), ws.exs.data(), ws.exsum.data(), ws.gt.data(), n_toks, 0, F / 32);
        i8mm_gemm_range(eu, qgu, F, D, ws.xpack.data(), ws.exs.data(), ws.exsum.data(), ws.ut.data(), n_toks, 0, F / 32);
        swiglu_inplace_f32(ws.gt.data(), ws.ut.data(), n_toks * F);
        for (int t = 0; t < n_toks; t++)
            ws.hs[t] = quantize_row_i8(ws.gt.data() + (size_t)t * F, ws.hq.data() + (size_t)t * F, F, &ws.hsum[t]);
        pack_x_i8mm(ws.hq.data(), n_toks, F, ws.xpack.data());
        i8mm_gemm_range(ed, qdn, D, F, ws.xpack.data(), ws.hs.data(), ws.hsum.data(), ws.ot.data(), n_toks, 0, D / 32);
    }

    // ========================================================================
    // Full Forward Pass for B tokens starting at pos0
    // ========================================================================
    void forward(const int *tokens, int B, int pos0, int n_logits, int topk_override = -1) {
        int D = hdr.n_embd;
        int q_dim = hdr.n_heads * hdr.head_dim;
        int kv_dim = hdr.n_kv_heads * hdr.head_dim;
        int H = hdr.n_heads, Hkv = hdr.n_kv_heads, HD = hdr.head_dim;
        int gqa_ratio = H / Hkv;
        int k_eff = (topk_override >= 0) ? topk_override : active_topk;

        // 1. Token embeddings (demand-paged mmap)
        for (int b = 0; b < B; b++) {
            const uint8_t *row = embd_base + (size_t)tokens[b] * embd_row_stride;
            float sc; memcpy(&sc, row, 4);
            const int8_t *q = (const int8_t *)(row + 4);
            float *dst = act_x.data() + (size_t)b * D;
            for (int i = 0; i < D; i++) dst[i] = (float)q[i] * sc;
        }

        for (int l = 0; l < (int)hdr.n_layers; l++) {
            const auto &L = layers[l];
            double td0 = now_s();

            // 2. Attention RMSNorm + quantize/pack + QKVGate
            if (B >= 16) {
                tp.run_all([&](int tid, int nw) {
                    int b0 = (B * tid) / nw, b1 = (B * (tid + 1)) / nw;
                    for (int b = b0; b < b1; b++)
                        rms_norm_f32(act_x.data() + (size_t)b * D, L.attn_norm, act_norm.data() + (size_t)b * D, D, hdr.rms_eps);
                });
            } else {
                for (int b = 0; b < B; b++)
                    rms_norm_f32(act_x.data() + (size_t)b * D, L.attn_norm, act_norm.data() + (size_t)b * D, D, hdr.rms_eps);
            }
            quant_and_pack(act_norm.data(), B, D);

            if (B == 1) {
                const size_t sb = mc5_strip_bytes(D, hdr.dense_quant);
                const int mq = q_dim / 32, mkv = kv_dim / 32, tot = mq + 2 * mkv + mq;
                const float xs0 = act_xs[0], xsum0 = act_xsum[0];
                const int8_t *xq0 = act_xq.data();
                tp.run_all([&](int tid, int nw) {
                    int s0, s1;
                    tp.weighted_range(tid, nw, tot, s0, s1);
                    for (int s = s0; s < s1; s++) {
                        const uint8_t *mat; float *dst; int mt, Mmat;
                        if (s < mq)                 { mat = L.attn_q;    dst = act_q.data();    mt = s;              Mmat = q_dim; }
                        else if (s < mq + mkv)      { mat = L.attn_k;    dst = act_k.data();    mt = s - mq;         Mmat = kv_dim; }
                        else if (s < mq + 2 * mkv)  { mat = L.attn_v;    dst = act_v.data();    mt = s - mq - mkv;   Mmat = kv_dim; }
                        else                        { mat = L.attn_gate; dst = act_gate.data(); mt = s - mq - 2*mkv; Mmat = q_dim; }
                        const float *rs = (const float *)mat;
                        const uint8_t *tl = mat + mc5_row_scales_bytes(Mmat);
                        neon_gemv_q4_row_strip(tl + (size_t)mt * sb, rs + mt * 32, xq0, xs0, dst + mt * 32, D);
                    }
                });
                (void)xsum0;
            } else if (B <= 16) {
                int mq = q_dim / 32, mkv = kv_dim / 32;
                int sp_q = (mq * 60 + 50) / 100, sp_kv = (mkv * 60 + 50) / 100;
                tp.run_sme([&](int tid, int) {
                    int q0 = tid==0 ? 0 : sp_q, q1 = tid==0 ? sp_q : mq;
                    int k0 = tid==0 ? 0 : sp_kv, k1 = tid==0 ? sp_kv : mkv;
                    sme_enter();
                    sme_gemm_32x16_nostart(L.attn_q,    hdr.dense_quant, q_dim,  D, act_xpack.data(), act_xs.data(), act_xsum.data(), act_q.data(),    B, q0, q1);
                    sme_gemm_32x16_nostart(L.attn_k,    hdr.dense_quant, kv_dim, D, act_xpack.data(), act_xs.data(), act_xsum.data(), act_k.data(),    B, k0, k1);
                    sme_gemm_32x16_nostart(L.attn_v,    hdr.dense_quant, kv_dim, D, act_xpack.data(), act_xs.data(), act_xsum.data(), act_v.data(),    B, k0, k1);
                    sme_gemm_32x16_nostart(L.attn_gate, hdr.dense_quant, q_dim,  D, act_xpack.data(), act_xs.data(), act_xsum.data(), act_gate.data(), B, q0, q1);
                    sme_exit();
                });
            } else {
                MatDesc ds[4] = {
                    {L.attn_q, q_dim, act_q.data()},
                    {L.attn_k, kv_dim, act_k.data()},
                    {L.attn_v, kv_dim, act_v.data()},
                    {L.attn_gate, q_dim, act_gate.data()},
                };
                linear_multi_prefill(ds, 4, hdr.dense_quant, D, B);
            }
            double td1 = now_s();
            t_dense += (td1 - td0);

            // 3. Table RoPE + Store FP16 KV + Ultra-Fast Grouped GQA Attention (4 Q-heads share 1 KV load + NEON fast expf!)
            __fp16 *kl = k_cache.data() + (size_t)l * max_ctx * kv_dim;
            __fp16 *vl = v_cache.data() + (size_t)l * max_ctx * kv_dim;
            int half = HD / 2;
            auto rope_vec = [&](float *vec, int nh, int pos) {
                const float *cs = rope_cos.data() + (size_t)pos * half;
                const float *sn = rope_sin.data() + (size_t)pos * half;
                for (int h = 0; h < nh; h++) {
                    float *v = vec + h * HD;
                    if (rope_neox) {
                        for (int i = 0; i < half; i += 4) {
                            float32x4_t c = vld1q_f32(cs + i), s = vld1q_f32(sn + i);
                            float32x4_t x0 = vld1q_f32(v + i), x1 = vld1q_f32(v + i + half);
                            vst1q_f32(v + i,        vfmsq_f32(vmulq_f32(x0, c), x1, s));
                            vst1q_f32(v + i + half, vfmaq_f32(vmulq_f32(x1, c), x0, s));
                        }
                    } else {
                        for (int i = 0; i < half; i++) {
                            float c = cs[i], s = sn[i], x0 = v[2*i], x1 = v[2*i+1];
                            v[2*i] = x0*c - x1*s; v[2*i+1] = x0*s + x1*c;
                        }
                    }
                }
            };
            if (B >= 16) {
                tp.run_all([&](int tid, int nw) {
                    int b0 = (B * tid) / nw, b1 = (B * (tid + 1)) / nw;
                    for (int b = b0; b < b1; b++) {
                        int pos = pos0 + b;
                        rope_vec(act_q.data() + (size_t)b * q_dim, H, pos);
                        rope_vec(act_k.data() + (size_t)b * kv_dim, Hkv, pos);
                        __fp16 *kd = kl + (size_t)pos * kv_dim;
                        __fp16 *vd = vl + (size_t)pos * kv_dim;
                        const float *ks = act_k.data() + (size_t)b * kv_dim;
                        const float *vs = act_v.data() + (size_t)b * kv_dim;
                        for (int i = 0; i < kv_dim; i += 4) {
                            vst1_f16((float16_t *)(kd + i), vcvt_f16_f32(vld1q_f32(ks + i)));
                            vst1_f16((float16_t *)(vd + i), vcvt_f16_f32(vld1q_f32(vs + i)));
                        }
                    }
                });
                // Zero-Alloc 6-Thread + 2-SME FMOPA Prefill GQA Attention!
                sme_gqa_prefill_par(tp, attn_scratch, B, pos0, H, Hkv, HD,
                                    act_q.data(), act_gate.data(), act_attn.data(), kl, vl);
            } else {
                for (int b = 0; b < B; b++) {
                    int pos = pos0 + b;
                    rope_vec(act_q.data() + (size_t)b * q_dim, H, pos);
                    rope_vec(act_k.data() + (size_t)b * kv_dim, Hkv, pos);
                    __fp16 *kd = kl + (size_t)pos * kv_dim;
                    __fp16 *vd = vl + (size_t)pos * kv_dim;
                    const float *ks = act_k.data() + (size_t)b * kv_dim;
                    const float *vs = act_v.data() + (size_t)b * kv_dim;
                    for (int i = 0; i < kv_dim; i += 4) {
                        vst1_f16((float16_t *)(kd + i), vcvt_f16_f32(vld1q_f32(ks + i)));
                        vst1_f16((float16_t *)(vd + i), vcvt_f16_f32(vld1q_f32(vs + i)));
                    }
                }
                // Native FP16 NEON Decode GQA Attention (8-wide vfmaq_f16, zero vcvt in inner loop!)
                float inv_sqrt_d = 1.0f / sqrtf((float)HD);
                int n_hgroups = H / 4;
                int total_tasks = B * n_hgroups;
                tp.run_all([&](int tid, int nw) {
                    for (int tk = tid; tk < total_tasks; tk += nw) {
                        int b = tk / n_hgroups;
                        int hg = tk % n_hgroups;
                        int h0 = hg * 4;
                        int kvh = h0 / gqa_ratio;
                        neon_fp16_gqa_4heads(
                            act_q.data() + (size_t)b * q_dim + h0 * HD,
                            act_gate.data() + (size_t)b * q_dim + h0 * HD,
                            act_attn.data() + (size_t)b * q_dim + h0 * HD,
                            kl, vl, pos0 + b + 1, kv_dim, kvh, HD, inv_sqrt_d);
                    }
                });
            }
            double td2 = now_s();
            t_attn += (td2 - td1);

            // Output projection + residual
            quant_and_pack(act_attn.data(), B, q_dim);
            linear_prequant(L.attn_o, hdr.dense_quant, D, q_dim, act_xq.data(), act_xpack.data(), act_xs.data(), act_xsum.data(), act_moe.data(), B);
            for (int i = 0; i < B * D; i += 4)
                vst1q_f32(act_x.data() + i, vaddq_f32(vld1q_f32(act_x.data() + i), vld1q_f32(act_moe.data() + i)));
            double td3 = now_s();
            t_dense += (td3 - td2);

            // 4. FFN / MoE Layer
            if (B >= 16) {
                tp.run_all([&](int tid, int nw) {
                    int b0 = (B * tid) / nw, b1 = (B * (tid + 1)) / nw;
                    for (int b = b0; b < b1; b++)
                        rms_norm_f32(act_x.data() + (size_t)b * D, L.ffn_norm, act_norm.data() + (size_t)b * D, D, hdr.rms_eps);
                });
            } else {
                for (int b = 0; b < B; b++)
                    rms_norm_f32(act_x.data() + (size_t)b * D, L.ffn_norm, act_norm.data() + (size_t)b * D, D, hdr.rms_eps);
            }
            quant_and_pack(act_norm.data(), B, D);

            if (l < (int)hdr.n_dense_layers) {
                int FF = hdr.n_ff_dense;
                if (B == 1) {
                    const size_t sb = mc5_strip_bytes(D, hdr.dense_quant);
                    const int mf = FF / 32, tot = 2 * mf;
                    const float xs0 = act_xs[0]; const int8_t *xq0 = act_xq.data();
                    tp.run_all([&](int tid, int nw) {
                        int s0, s1; tp.weighted_range(tid, nw, tot, s0, s1);
                        for (int s = s0; s < s1; s++) {
                            const uint8_t *mat = (s < mf) ? L.ffn_gate : L.ffn_up;
                            float *dst = (s < mf) ? act_ff1.data() : act_ff2.data();
                            int mt = (s < mf) ? s : (s - mf);
                            neon_gemv_q4_row_strip(mat + mc5_row_scales_bytes(FF) + (size_t)mt * sb,
                                                   (const float *)mat + mt * 32, xq0, xs0, dst + mt * 32, D);
                        }
                    });
                } else if (B <= 16) {
                    int mf = FF / 32, sp = (mf * 60 + 50) / 100;
                    tp.run_sme([&](int tid, int) {
                        int m0 = tid==0?0:sp, m1 = tid==0?sp:mf;
                        sme_enter();
                        sme_gemm_32x16_nostart(L.ffn_gate, hdr.dense_quant, FF, D, act_xpack.data(), act_xs.data(), act_xsum.data(), act_ff1.data(), B, m0, m1);
                        sme_gemm_32x16_nostart(L.ffn_up,   hdr.dense_quant, FF, D, act_xpack.data(), act_xs.data(), act_xsum.data(), act_ff2.data(), B, m0, m1);
                        sme_exit();
                    });
                } else {
                    MatDesc ds[2] = {{L.ffn_gate, FF, act_ff1.data()}, {L.ffn_up, FF, act_ff2.data()}};
                    linear_multi_prefill(ds, 2, hdr.dense_quant, D, B);
                }
                swiglu_inplace_f32(act_ff1.data(), act_ff2.data(), B * FF);
                quant_and_pack(act_ff1.data(), B, FF);
                linear_prequant(L.ffn_down, hdr.dense_quant, D, FF, act_xq.data(), act_xpack.data(), act_xs.data(), act_xsum.data(), act_moe.data(), B);
                for (int i = 0; i < B * D; i++) act_x[i] += act_moe[i];
                t_dense += (now_s() - td3);
            } else {
                int F = hdr.n_ff_exp, E = hdr.n_experts;
                // Save quantized act_norm for routed experts (zero heap alloc!)
                memcpy(norm_xq.data(), act_xq.data(), (size_t)B * D);
                memcpy(norm_xs.data(), act_xs.data(), (size_t)B * 4);
                memcpy(norm_xsum.data(), act_xsum.data(), (size_t)B * 4);

                // 4a. Shared expert (fused sh_gate + sh_up!)
                if (B == 1) {
                    const size_t sb = mc5_strip_bytes(D, hdr.dense_quant);
                    const int mf = F / 32, tot = 2 * mf;
                    const float xs0 = act_xs[0]; const int8_t *xq0 = act_xq.data();
                    tp.run_all([&](int tid, int nw) {
                        int s0, s1; tp.weighted_range(tid, nw, tot, s0, s1);
                        for (int s = s0; s < s1; s++) {
                            const uint8_t *mat = (s < mf) ? L.sh_gate : L.sh_up;
                            float *dst = (s < mf) ? act_ff1.data() : act_ff2.data();
                            int mt = (s < mf) ? s : (s - mf);
                            neon_gemv_q4_row_strip(mat + mc5_row_scales_bytes(F) + (size_t)mt * sb,
                                                   (const float *)mat + mt * 32, xq0, xs0, dst + mt * 32, D);
                        }
                    });
                } else if (B <= 16) {
                    int mf = F / 32, sp = (mf * 60 + 50) / 100;
                    tp.run_sme([&](int tid, int) {
                        int m0 = tid==0?0:sp, m1 = tid==0?sp:mf;
                        sme_enter();
                        sme_gemm_32x16_nostart(L.sh_gate, hdr.dense_quant, F, D, act_xpack.data(), act_xs.data(), act_xsum.data(), act_ff1.data(), B, m0, m1);
                        sme_gemm_32x16_nostart(L.sh_up,   hdr.dense_quant, F, D, act_xpack.data(), act_xs.data(), act_xsum.data(), act_ff2.data(), B, m0, m1);
                        sme_exit();
                    });
                } else {
                    MatDesc ds[2] = {{L.sh_gate, F, act_ff1.data()}, {L.sh_up, F, act_ff2.data()}};
                    linear_multi_prefill(ds, 2, hdr.dense_quant, D, B);
                }
                swiglu_inplace_f32(act_ff1.data(), act_ff2.data(), B * F);
                quant_and_pack(act_ff1.data(), B, F);
                linear_prequant(L.sh_down, hdr.dense_quant, D, F, act_xq.data(), act_xpack.data(), act_xs.data(), act_xsum.data(), act_moe.data(), B);
                for (int i = 0; i < B * D; i++) act_x[i] += act_moe[i];
                double tm0 = now_s();
                t_dense += (tm0 - td3);

                if (k_eff > 0) {
                    // 4b. Parallel Router (all cores for B > 1, zero heap alloc!)
                    auto route_tok = [&](int b) {
                        const float *hb = act_norm.data() + (size_t)b * D;
                        float probs[256], sel[256]; int idx[256];
                        for (int e = 0; e < E; e++) {
                            const float *rw = L.router_w + (size_t)e * D;
                            float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0);
                            for (int d = 0; d < D; d += 8) {
                                s0 = vfmaq_f32(s0, vld1q_f32(hb + d),     vld1q_f32(rw + d));
                                s1 = vfmaq_f32(s1, vld1q_f32(hb + d + 4), vld1q_f32(rw + d + 4));
                            }
                            float pr = fast_sigmoid(vaddvq_f32(vaddq_f32(s0, s1)));
                            probs[e] = pr; sel[e] = pr + L.router_bias[e]; idx[e] = e;
                        }
                        int k_top = std::min(k_eff, E);
                        std::partial_sort(idx, idx + k_top, idx + E, [&](int a, int c) { return sel[a] > sel[c]; });
                        float sum_full = 0.0f;
                        for (int j = 0; j < k_top; j++) sum_full += probs[idx[j]];
                        int k_use = k_top;
                        if (exp_mass_thresh < 0.999f && sum_full > 0.0f) {
                            float cum = 0.0f; k_use = 0;
                            for (int j = 0; j < k_top; j++) {
                                cum += probs[idx[j]]; k_use++;
                                if (cum >= exp_mass_thresh * sum_full && k_use >= 4) break;
                            }
                        }
                        float sum_use = 0.0f;
                        for (int j = 0; j < k_use; j++) sum_use += probs[idx[j]];
                        float scale = (sum_use > 1e-12f) ? (hdr.expert_weights_scale / sum_use) : 0.0f;
                        tok_k[b] = k_use;
                        int *te = tok_eids.data() + (size_t)b * 32;
                        float *tw = tok_ew.data() + (size_t)b * 32;
                        for (int j = 0; j < k_use; j++) {
                            int e = idx[j];
                            te[j] = e;
                            tw[j] = probs[e] * scale;
                        }
                    };
                    if (B == 1) {
                        route_tok(0);
                    } else {
                        tp.run_all([&](int tid, int nw) {
                            int b0 = (B * tid) / nw, b1 = (B * (tid + 1)) / nw;
                            for (int b = b0; b < b1; b++) route_tok(b);
                        });
                    }
                    memset(exp_cnt.data(), 0, (size_t)E * sizeof(int));
                    for (int b = 0; b < B; b++) {
                        int ku = tok_k[b];
                        const int *te = tok_eids.data() + (size_t)b * 32;
                        const float *tw = tok_ew.data() + (size_t)b * 32;
                        for (int j = 0; j < ku; j++) {
                            int e = te[j];
                            int c = exp_cnt[e]++;
                            exp_tok_ids[(size_t)e * max_batch + c] = b;
                            exp_tok_w[(size_t)e * max_batch + c] = tw[j];
                        }
                    }

                    int active_eids[256], n_act = 0;
                    for (int e = 0; e < E; e++) if (exp_cnt[e] > 0) active_eids[n_act++] = e;

                    const uint8_t *exp_ptrs[256];
                    int ml = l - (int)hdr.n_dense_layers;
                    if (ecache.slots_per_layer > 0) {
                        ecache.fetch_layer(ml, active_eids, n_act, exp_ptrs, tp);
                    } else {
                        const uint8_t *lbase = experts_base + hdr.rel_layer_experts[l];
                        size_t est = (size_t)hdr.layer_exp_stride[l];
                        for (int i = 0; i < n_act; i++) exp_ptrs[i] = lbase + (size_t)active_eids[i] * est;
                    }

                    if (B == 1) {
                        std::atomic<int> next_i{0};
                        tp.run_all([&](int tid, int) {
                            auto &ws = wscratch[tid];
                            memset(ws.moe_acc.data(), 0, (size_t)D * 4);
                            while (true) {
                                int i = next_i.fetch_add(1, std::memory_order_relaxed);
                                if (i >= n_act) break;
                                int e = active_eids[i];
                                float w = exp_tok_w[(size_t)e * max_batch];
                                run_expert_neon1(l, exp_ptrs[i], norm_xq.data(), norm_xs[0], norm_xsum[0], ws);
                                float32x4_t vw = vdupq_n_f32(w);
                                float *acc = ws.moe_acc.data(), *ot = ws.ot.data();
                                for (int d = 0; d < D; d += 4)
                                    vst1q_f32(acc + d, vfmaq_f32(vld1q_f32(acc + d), vld1q_f32(ot + d), vw));
                            }
                        });
                        for (int t = 0; t < n_threads; t++) {
                            const float *ta = wscratch[t].moe_acc.data();
                            for (int d = 0; d < D; d += 4)
                                vst1q_f32(act_x.data() + d, vaddq_f32(vld1q_f32(act_x.data() + d), vld1q_f32(ta + d)));
                        }
                    } else if (B > 16) {
                        // Prefill: 8-Core Lock-Free Double-Ended Heterogeneous SME2 + I8MM!
                        // Sort active experts by descending token count:
                        //   tid < 2 (Core 7 + Core 0 SME2 clusters) steal LARGEST experts from front
                        //   tid >= 2 (Cores 6, 1..5 I8MM workers) steal SMALLEST experts from back!
                        int order[256];
                        for (int i = 0; i < n_act; i++) order[i] = i;
                        std::sort(order, order + n_act, [&](int a, int b) {
                            return exp_cnt[active_eids[a]] > exp_cnt[active_eids[b]];
                        });
                        std::atomic<uint64_t> bounds{(uint64_t)(uint32_t)n_act << 32}; // lo=0, hi=n_act
                        auto pop_front = [&]() -> int {
                            uint64_t cur = bounds.load(std::memory_order_relaxed);
                            while (true) {
                                uint32_t lo = (uint32_t)cur, hi = (uint32_t)(cur >> 32);
                                if (lo >= hi) return -1;
                                uint64_t nxt = (uint64_t)(lo + 1) | ((uint64_t)hi << 32);
                                if (bounds.compare_exchange_weak(cur, nxt, std::memory_order_relaxed)) return (int)lo;
                            }
                        };
                        auto pop_back = [&]() -> int {
                            uint64_t cur = bounds.load(std::memory_order_relaxed);
                            while (true) {
                                uint32_t lo = (uint32_t)cur, hi = (uint32_t)(cur >> 32);
                                if (lo >= hi) return -1;
                                uint64_t nxt = (uint64_t)lo | ((uint64_t)(hi - 1) << 32);
                                if (bounds.compare_exchange_weak(cur, nxt, std::memory_order_relaxed)) return (int)(hi - 1);
                            }
                        };

                        tp.run_all([&](int tid, int) {
                            auto &ws = wscratch[tid];
                            memset(ws.moe_acc.data(), 0, (size_t)B * D * 4);
                            while (true) {
                                int k = (tid < 2) ? pop_front() : pop_back();
                                if (k < 0) break;
                                int i = order[k];
                                int e = active_eids[i];
                                int nt = exp_cnt[e];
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
                                    int npad = (nt <= 16) ? 16 : ((nt + 31) / 32 * 32);
                                    for (int j = nt; j < npad; j++) { ws.exs[j] = 0.0f; ws.exsum[j] = 0.0f; }
                                    if (tid < 2) run_expert_sme(l, exp_ptrs[i], nt, ws);
                                    else         run_expert_i8mm(l, exp_ptrs[i], nt, ws);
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
                        // Parallel reduction of all thread moe_acc buffers into act_x
                        tp.run_all([&](int tid, int nw) {
                            int tot_f = B * D;
                            int i0 = ((tot_f * tid) / nw) & ~3;
                            int i1 = (tid == nw - 1) ? tot_f : (((tot_f * (tid + 1)) / nw) & ~3);
                            for (int i = i0; i < i1; i += 4) {
                                float32x4_t s = vld1q_f32(act_x.data() + i);
                                for (int t = 0; t < nw; t++) s = vaddq_f32(s, vld1q_f32(wscratch[t].moe_acc.data() + i));
                                vst1q_f32(act_x.data() + i, s);
                            }
                        });
                    } else {
                        // Speculative Verify (2 <= B <= 16): SME2 on cores 7 & 0 + NEON on cores 6,1..5 concurrently!
                        int multi_idx[256], single_idx[256], n_m = 0, n_s = 0;
                        for (int i = 0; i < n_act; i++) {
                            if (exp_cnt[active_eids[i]] >= 2) multi_idx[n_m++] = i;
                            else single_idx[n_s++] = i;
                        }
                        std::atomic<int> nm{0}, ns{0};
                        tp.run_all([&](int tid, int) {
                            auto &ws = wscratch[tid];
                            memset(ws.moe_acc.data(), 0, (size_t)B * D * 4);
                            if (tid < 2) {
                                while (true) {
                                    int m = nm.fetch_add(1, std::memory_order_relaxed);
                                    if (m >= n_m) break;
                                    int i = multi_idx[m], e = active_eids[i], nt = exp_cnt[e];
                                    const int *tids = exp_tok_ids.data() + (size_t)e * max_batch;
                                    const float *tws = exp_tok_w.data() + (size_t)e * max_batch;
                                    for (int j = 0; j < nt; j++) {
                                        int tb = tids[j];
                                        memcpy(ws.exq.data() + (size_t)j * D, norm_xq.data() + (size_t)tb * D, D);
                                        ws.exs[j] = norm_xs[tb]; ws.exsum[j] = norm_xsum[tb];
                                    }
                                    for (int j = nt; j < 16; j++) { ws.exs[j] = 0.0f; ws.exsum[j] = 0.0f; }
                                    run_expert_sme(l, exp_ptrs[i], nt, ws);
                                    for (int j = 0; j < nt; j++) {
                                        float *dst = ws.moe_acc.data() + (size_t)tids[j] * D;
                                        const float *src = ws.ot.data() + (size_t)j * D;
                                        float32x4_t vw = vdupq_n_f32(tws[j]);
                                        for (int d = 0; d < D; d += 4)
                                            vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vld1q_f32(src + d), vw));
                                    }
                                }
                            }
                            while (true) {
                                int s = ns.fetch_add(1, std::memory_order_relaxed);
                                if (s >= n_s) break;
                                int i = single_idx[s], e = active_eids[i];
                                int tb = exp_tok_ids[(size_t)e * max_batch];
                                float w = exp_tok_w[(size_t)e * max_batch];
                                run_expert_neon1(l, exp_ptrs[i], norm_xq.data() + (size_t)tb * D, norm_xs[tb], norm_xsum[tb], ws);
                                float *dst = ws.moe_acc.data() + (size_t)tb * D;
                                float32x4_t vw = vdupq_n_f32(w);
                                for (int d = 0; d < D; d += 4)
                                    vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vld1q_f32(ws.ot.data() + d), vw));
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

        // 5. Final RMSNorm + LM Head
        if (n_logits > 0) {
            double tl0 = now_s();
            int b_start = B - n_logits;
            for (int i = 0; i < n_logits; i++)
                rms_norm_f32(act_x.data() + (size_t)(b_start + i) * D, output_norm, act_norm.data() + (size_t)i * D, D, hdr.rms_eps);
            quant_and_pack(act_norm.data(), n_logits, D);
            linear_prequant(lm_head, hdr.lm_head_quant, (int)hdr.vocab_size, D,
                            act_xq.data(), act_xpack.data(), act_xs.data(), act_xsum.data(), act_logits.data(), n_logits);
            t_lmhead += (now_s() - tl0);
        }
    }

    int argmax_logits(int idx = 0) const {
        const float *lg = act_logits.data() + (size_t)idx * hdr.vocab_size;
        int best = 0; float bv = lg[0];
        for (uint32_t i = 1; i < hdr.vocab_size; i++) {
            if (lg[i] > bv) { bv = lg[i]; best = (int)i; }
        }
        return best;
    }

    ~Mc5Engine() {
        if (dense_pinned) free(dense_pinned);
        if (file_map && file_map != MAP_FAILED) munmap(file_map, file_size);
        if (fd >= 0) close(fd);
    }
};

static std::vector<int> draft_ngram(const std::vector<int> &hist, int K) {
    std::vector<int> out;
    int n = (int)hist.size();
    if (n < 2) return out;
    for (int m = std::min(5, n - 1); m >= 1; m--) {
        for (int pos = n - m - 1; pos >= 0; pos--) {
            bool eq = true;
            for (int j = 0; j < m; j++) if (hist[pos + j] != hist[n - m + j]) { eq = false; break; }
            if (eq) {
                for (int k = 0; k < K && (pos + m + k) < n; k++) out.push_back(hist[pos + m + k]);
                if (!out.empty()) return out;
            }
        }
    }
    return out;
}

static std::string read_file_str(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror("open prompt"); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    std::string s((size_t)sz, '\0'); fread(s.data(), 1, (size_t)sz, f); fclose(f);
    return s;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
            "Usage: %s -m <model.mc5> [options]\n"
            "  Inference : [-p <prompt>|-f <file>] [-n 48] [-c 1024] [--chat] [--bench-pp N]\n"
            "  Serving   : --serve [--host 127.0.0.1] [--port 8080] [--model-name minicpm5-15b-a2.5b] [--thinking]\n"
            "  Tuning    : [--threads 6] [--top-k 16] [--exp-mass 1.0] [--cache-slots 0] [--spec none|ngram|bench-verify] [--draft-k 7]\n",
            argv[0]);
        return 1;
    }
    const char *model_path = nullptr, *prompt_file = nullptr;
    std::string prompt = "Hello";
    std::string host = "127.0.0.1", model_name = "minicpm5-15b-a2.5b";
    int n_gen = 32, ctx_len = 0, topk = -1, cache_slots = 0, n_threads = 6, draft_k = 7, draft_topk = 0, bench_pp = 0, port = 8080;
    float exp_mass = 1.0f;
    std::string spec_mode = "none";
    bool use_chat = false, preload = true, warmup_run = false, serve_mode = false, default_thinking = false;

    for (int i = 1; i < argc; i++) {
        if      (strcmp(argv[i], "-m") == 0 && i+1<argc) model_path = argv[++i];
        else if (strcmp(argv[i], "-p") == 0 && i+1<argc) prompt = argv[++i];
        else if (strcmp(argv[i], "-f") == 0 && i+1<argc) prompt_file = argv[++i];
        else if (strcmp(argv[i], "-n") == 0 && i+1<argc) n_gen = atoi(argv[++i]);
        else if (strcmp(argv[i], "-c") == 0 && i+1<argc) ctx_len = atoi(argv[++i]);
        else if (strcmp(argv[i], "--top-k") == 0 && i+1<argc) topk = atoi(argv[++i]);
        else if (strcmp(argv[i], "--exp-mass") == 0 && i+1<argc) exp_mass = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--cache-slots") == 0 && i+1<argc) cache_slots = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i+1<argc) n_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--spec") == 0 && i+1<argc) spec_mode = argv[++i];
        else if (strcmp(argv[i], "--draft-k") == 0 && i+1<argc) draft_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--draft-topk") == 0 && i+1<argc) draft_topk = atoi(argv[++i]);
        else if (strcmp(argv[i], "--chat") == 0) use_chat = true;
        else if (strcmp(argv[i], "--no-preload") == 0) preload = false;
        else if (strcmp(argv[i], "--warmup") == 0) warmup_run = true;
        else if (strcmp(argv[i], "--bench-pp") == 0 && i+1<argc) bench_pp = atoi(argv[++i]);
        else if (strcmp(argv[i], "--serve") == 0) serve_mode = true;
        else if (strcmp(argv[i], "--host") == 0 && i+1<argc) host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i+1<argc) port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--model-name") == 0 && i+1<argc) model_name = argv[++i];
        else if (strcmp(argv[i], "--thinking") == 0) default_thinking = true;
    }
    if (!model_path) return 1;
    if (ctx_len <= 0) ctx_len = serve_mode ? 4096 : 1024;
    if (prompt_file) prompt = read_file_str(prompt_file);
    if (use_chat) prompt = "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

    double t_load0 = now_s();
    Mc5Engine eng;
    eng.load(model_path, ctx_len, cache_slots, n_threads, preload);
    if (topk > 0) eng.active_topk = topk;
    eng.exp_mass_thresh = exp_mass;
    printf("[mc5-v4] Load: %.2fs | threads=%d | ctx=%d | top-k=%d | mass=%.2f | spec=%s | VmRSS=%zuMB\n",
           now_s() - t_load0, n_threads, ctx_len, eng.active_topk, eng.exp_mass_thresh, spec_mode.c_str(), get_vm_rss_mb());

    if (serve_mode) {
        mc5_srv::run_http_server(eng, host, port, model_name, default_thinking, spec_mode, draft_k);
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
    printf("[mc5-v2] Prompt tokens: %d\n", n_p);

    if (warmup_run) {
        // Touch pages & boost CPU clocks before timing!
        for (int off = 0; off < n_p; off += eng.max_batch) {
            int b = std::min(eng.max_batch, n_p - off);
            eng.forward(tokens.data() + off, b, off, (off + b == n_p) ? 1 : 0);
        }
    }

    // --- Prefill ---
    eng.t_dense = eng.t_attn = eng.t_moe = eng.t_lmhead = 0;
    long mf0 = get_majflt();
    double tp0 = now_s();
    for (int off = 0; off < n_p; off += eng.max_batch) {
        int b = std::min(eng.max_batch, n_p - off);
        eng.forward(tokens.data() + off, b, off, (off + b == n_p) ? 1 : 0);
    }
    double tp_dt = now_s() - tp0;
    printf("[perf] Prefill: %d tok in %.3fs = %.2f t/s  (dense=%.3fs attn=%.3fs moe=%.3fs lm=%.3fs) | VmRSS=%zuMB majflt=%ld\n",
           n_p, tp_dt, n_p / tp_dt, eng.t_dense, eng.t_attn, eng.t_moe, eng.t_lmhead, get_vm_rss_mb(), get_majflt() - mf0);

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
    while (generated < n_gen && cur_pos < ctx_len - draft_k - 2) {
        if (is_stop(next_tok)) break;
        if (spec_mode == "ngram") {
            auto dtoks = draft_ngram(hist, draft_k);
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
                        goto next_ng;
                    }
                }
                next_tok = eng.argmax_logits(K);
                { std::string s = eng.tok.decode_token(next_tok); fwrite(s.data(), 1, s.size(), stdout);
                  hist.push_back(next_tok); generated++; cur_pos += K + 1; }
            next_ng: fflush(stdout); continue;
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
    if (eng.ecache.slots_per_layer > 0) {
        uint64_t h = eng.ecache.hits.load(), m = eng.ecache.misses.load();
        printf("[cache] hits=%llu misses=%llu (hit=%.1f%%)\n", (unsigned long long)h, (unsigned long long)m, 100.0 * h / std::max<uint64_t>(1, h + m));
    }
    return 0;
}
