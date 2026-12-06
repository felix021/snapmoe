#include "mc5_format.h"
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
#include <chrono>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

// ============================================================================
// Fast Multi-Threaded GGUF -> MC5 v2 Converter (Zero-Sub-Scale Formats!)
// Presets:
//   --preset q4   : All Q4_ROW (cos=0.9941, ~7.37 GB)
//   --preset q3   : Q4_ROW dense + Q3_ROW experts (cos=0.9797, ~5.67 GB)
//   --preset q25  : Unsloth Dynamic: Q4_ROW dense + blk1..2 Q4 + blk3..27 down=Q3/gu=Q2 (~4.65 GB)
//   --preset q25h : Higher-quality Unsloth Dynamic: Q4_ROW dense + blk1..3 Q4 + blk4..27 down=Q4/gu=Q2 (~5.15 GB)
//   --preset q2   : Q4_ROW dense + Q2_ROW experts (~3.97 GB)
// ============================================================================

static inline float fp16_to_f32(uint16_t h) {
    __fp16 v; memcpy(&v, &h, 2); return (float)v;
}
static inline uint64_t align_up(uint64_t x, uint64_t a) {
    return (x + a - 1) & ~(a - 1);
}

static void dequant_row_q4_k(const uint8_t *src, float *dst, int K) {
    int nb = K / 256;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = src + b * 144;
        uint16_t hd, hmin; memcpy(&hd, blk, 2); memcpy(&hmin, blk + 2, 2);
        float d = fp16_to_f32(hd), dmin = fp16_to_f32(hmin);
        const uint8_t *sc = blk + 4, *qs = blk + 16;
        auto get_sm = [&](int j, uint8_t &s, uint8_t &m) {
            if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }
            else {
                s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
                m = (sc[j + 4] >> 4)  | ((sc[j]     >> 6) << 4);
            }
        };
        float *out = dst + b * 256;
        for (int j = 0; j < 4; j++) {
            uint8_t s1, m1, s2, m2;
            get_sm(2 * j, s1, m1); get_sm(2 * j + 1, s2, m2);
            float d1 = d * s1, dm1 = dmin * m1, d2 = d * s2, dm2 = dmin * m2;
            const uint8_t *q = qs + j * 32;
            for (int l = 0; l < 32; l++) {
                out[j * 64 + l]      = d1 * (q[l] & 0xF) - dm1;
                out[j * 64 + 32 + l] = d2 * (q[l] >> 4)  - dm2;
            }
        }
    }
}

static void dequant_row_q6_k(const uint8_t *src, float *dst, int K) {
    int nb = K / 256;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = src + b * 210;
        const uint8_t *ql = blk, *qh = blk + 128;
        const int8_t *sc = (const int8_t *)(blk + 192);
        uint16_t hd; memcpy(&hd, blk + 208, 2);
        float d = fp16_to_f32(hd);
        float *y = dst + b * 256;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int8_t q1 = (int8_t)((ql[l]      & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = (int8_t)((ql[l]      >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = (int8_t)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[n + l +  0] = d * sc[is + 0] * q1;
                y[n + l + 32] = d * sc[is + 2] * q2;
                y[n + l + 64] = d * sc[is + 4] * q3;
                y[n + l + 96] = d * sc[is + 6] * q4;
            }
            ql += 64; qh += 32; sc += 8;
        }
    }
}

static size_t ggml_row_bytes(uint32_t ttype, int K) {
    if (ttype == 0)  return (size_t)K * 4;
    if (ttype == 1)  return (size_t)K * 2;
    if (ttype == 12) return (size_t)(K / 256) * 144;
    if (ttype == 14) return (size_t)(K / 256) * 210;
    fprintf(stderr, "Unsupported GGUF tensor type %u\n", ttype); exit(1);
}

static void dequant_row(const uint8_t *src, uint32_t ttype, float *dst, int K) {
    if (ttype == 0) memcpy(dst, src, (size_t)K * 4);
    else if (ttype == 1) { const uint16_t *h = (const uint16_t *)src; for (int i = 0; i < K; i++) dst[i] = fp16_to_f32(h[i]); }
    else if (ttype == 12) dequant_row_q4_k(src, dst, K);
    else if (ttype == 14) dequant_row_q6_k(src, dst, K);
}

// QuaRot Randomized Hadamard Transform (must match mc5_kernels.h bit-for-bit!)
static inline void rht_inplace(float *v, int K) {
    uint64_t state = 0x9E3779B97F4A7C15ULL ^ (uint64_t)K;
    for (int i = 0; i < K; i++) {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        if ((z ^ (z >> 31)) & 1ULL) v[i] = -v[i];
    }
    for (int h = 1; h < K; h <<= 1) {
        int step = h << 1;
        for (int i = 0; i < K; i += step) {
            for (int j = 0; j < h; j++) {
                float a = v[i + j], b = v[i + j + h];
                v[i + j] = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
    float inv = 1.0f / sqrtf((float)K);
    for (int i = 0; i < K; i++) v[i] *= inv;
}

// --- Zero-Sub-Scale Optimal Row Quantizers (POST-RHT Gaussian!) ---
static void pack_strip_q4_row(const float *W32, int K, float *row_s32, uint8_t *dst) {
    int8_t qv[32][8192];
    float rot[8192];
    for (int r = 0; r < 32; r++) {
        memcpy(rot, W32 + (size_t)r * K, (size_t)K * sizeof(float));
        rht_inplace(rot, K);
        double ss = 0;
        for (int i = 0; i < K; i++) ss += (double)rot[i] * rot[i];
        float std_w = (float)sqrt(ss / K);
        // Post-RHT rows are pure Gaussian -> optimal 4-bit Lloyd-Max step = 0.34*std (cos=0.995!)
        float sc = std::max(0.34f * std_w, 1e-12f);
        double num = 0, den = 0;
        float inv = 1.0f / sc;
        for (int i = 0; i < K; i++) {
            int q = (int)lrintf(rot[i] * inv);
            if (q < -8) q = -8;
            if (q > 7) q = 7;
            qv[r][i] = (int8_t)q;
            num += (double)rot[i] * q;
            den += (double)q * q;
        }
        row_s32[r] = (den > 0.0) ? (float)(num / den) : 0.0f;
    }
    int nk4 = K / 4;
    for (int k4 = 0; k4 < nk4; k4++) {
        uint8_t *p = dst + (size_t)k4 * 64;
        for (int mi = 0; mi < 16; mi++) {
            for (int l = 0; l < 4; l++) {
                int k = k4 * 4 + l;
                p[mi * 4 + l] = (uint8_t)(qv[mi][k] & 0xF) | (uint8_t)((qv[mi + 16][k] & 0xF) << 4);
            }
        }
    }
}

static void pack_strip_q3_row(const float *W32, int K, float *row_s32, uint8_t *dst) {
    int8_t qv[32][8192]; // values in [-4..+3]
    float rot[8192];
    for (int r = 0; r < 32; r++) {
        memcpy(rot, W32 + (size_t)r * K, (size_t)K * sizeof(float));
        rht_inplace(rot, K);
        double ss = 0;
        for (int i = 0; i < K; i++) ss += (double)rot[i] * rot[i];
        float std_w = (float)sqrt(ss / K);
        float sc = std::max(0.586f * std_w, 1e-12f);
        double num = 0, den = 0;
        float inv = 1.0f / sc;
        for (int i = 0; i < K; i++) {
            int q = (int)lrintf(rot[i] * inv);
            if (q < -4) q = -4;
            if (q > 3) q = 3;
            qv[r][i] = (int8_t)q;
            num += (double)rot[i] * q;
            den += (double)q * q;
        }
        row_s32[r] = (den > 0.0) ? (float)(num / den) : 0.0f;
    }
    // Pack in k16 blocks (4 k4 steps = 16 K-values -> 128B lo2 + 64B hi1 = 192B)
    // Two's complement 3-bit: q in [-4..3] -> lo2 = q & 3 (0..3), hi1 = (q < 0) ? 1 : 0 -> lo2 - 4*hi1 == q!
    int nk16 = K / 16;
    for (int k16 = 0; k16 < nk16; k16++) {
        uint8_t *plo = dst + (size_t)k16 * 192;
        uint8_t *phi = plo + 128;
        for (int mi = 0; mi < 16; mi++) {
            for (int l = 0; l < 4; l++) {
                int k0 = (k16 * 4 + 0) * 4 + l;
                int k1 = (k16 * 4 + 1) * 4 + l;
                int k2 = (k16 * 4 + 2) * 4 + l;
                int k3 = (k16 * 4 + 3) * 4 + l;
                int8_t a0 = qv[mi][k0], b0 = qv[mi + 16][k0];
                int8_t a1 = qv[mi][k1], b1 = qv[mi + 16][k1];
                int8_t a2 = qv[mi][k2], b2 = qv[mi + 16][k2];
                int8_t a3 = qv[mi][k3], b3 = qv[mi + 16][k3];
                plo[0  + mi * 4 + l] = (uint8_t)((a0 & 3) | ((b0 & 3) << 2) | ((a1 & 3) << 4) | ((b1 & 3) << 6));
                plo[64 + mi * 4 + l] = (uint8_t)((a2 & 3) | ((b2 & 3) << 2) | ((a3 & 3) << 4) | ((b3 & 3) << 6));
                uint8_t h = ((a0 < 0) ? 1 : 0) | ((b0 < 0) ? 2 : 0)
                          | ((a1 < 0) ? 4 : 0) | ((b1 < 0) ? 8 : 0)
                          | ((a2 < 0) ? 16 : 0) | ((b2 < 0) ? 32 : 0)
                          | ((a3 < 0) ? 64 : 0) | ((b3 < 0) ? 128 : 0);
                phi[mi * 4 + l] = h;
            }
        }
    }
}

static void pack_strip_q2_row(const float *W32, int K, float *row_s32, uint8_t *dst) {
    // Store signed 2-bit s2 in {-2, -1, 0, +1} -> reconstructed odd q = 2*s2 + 1 in {-3, -1, +1, +3}
    uint8_t sv[32][8192];
    float rot[8192];
    for (int r = 0; r < 32; r++) {
        memcpy(rot, W32 + (size_t)r * K, (size_t)K * sizeof(float));
        rht_inplace(rot, K);
        double ss = 0;
        for (int i = 0; i < K; i++) ss += (double)rot[i] * rot[i];
        float std_w = (float)sqrt(ss / K);
        float sc = std::max(0.50f * std_w, 1e-12f);
        float thr = 2.0f * sc;
        double num = 0, den = 0;
        for (int i = 0; i < K; i++) {
            int s2 = (rot[i] >= 0.0f) ? (rot[i] >= thr ? 1 : 0) : (rot[i] <= -thr ? -2 : -1);
            int q_odd = 2 * s2 + 1;
            sv[r][i] = (uint8_t)(s2 & 3);
            num += (double)rot[i] * q_odd;
            den += (double)q_odd * q_odd;
        }
        row_s32[r] = (den > 0.0) ? (float)(num / den) : 0.0f;
    }
    int nk8 = K / 8;
    for (int k8 = 0; k8 < nk8; k8++) {
        uint8_t *p = dst + (size_t)k8 * 64;
        for (int mi = 0; mi < 16; mi++) {
            for (int l = 0; l < 4; l++) {
                int k0 = (2 * k8) * 4 + l;
                int k1 = (2 * k8 + 1) * 4 + l;
                p[mi * 4 + l] = sv[mi][k0] | (sv[mi + 16][k0] << 2) | (sv[mi][k1] << 4) | (sv[mi + 16][k1] << 6);
            }
        }
    }
}

static void convert_matrix(const uint8_t *src, uint32_t src_ttype, int M, int K, uint32_t dst_qtype, uint8_t *dst) {
    size_t src_rb = ggml_row_bytes(src_ttype, K);
    float *row_scales = (float *)dst;
    uint8_t *tiles = dst + mc5_row_scales_bytes(M);
    size_t sb = mc5_strip_bytes(K, dst_qtype);
    std::vector<float> buf(32ULL * K);

    for (int mt = 0; mt < M / 32; mt++) {
        for (int r = 0; r < 32; r++)
            dequant_row(src + (size_t)(mt * 32 + r) * src_rb, src_ttype, buf.data() + (size_t)r * K, K);
        if (dst_qtype == MC5_Q2_ROW)      pack_strip_q2_row(buf.data(), K, row_scales + mt * 32, tiles + (size_t)mt * sb);
        else if (dst_qtype == MC5_Q3_ROW) pack_strip_q3_row(buf.data(), K, row_scales + mt * 32, tiles + (size_t)mt * sb);
        else                              pack_strip_q4_row(buf.data(), K, row_scales + mt * 32, tiles + (size_t)mt * sb);
    }
}

// --- Minimal GGUF Reader ---
struct GgufTensor { std::string name; std::vector<uint64_t> dims; uint32_t ttype; uint64_t offset; };
struct GgufReader {
    const uint8_t *base = nullptr; size_t file_size = 0, pos = 0;
    uint64_t data_offset = 0, alignment = 32;
    std::unordered_map<std::string, GgufTensor> tensors;
    uint32_t n_layers = 28, n_dense = 1, n_embd = 2048, n_ff = 8192, n_ff_exp = 512;
    uint32_t n_heads = 32, n_kv_heads = 2, head_dim = 128, n_experts = 160, n_experts_used = 16;
    uint32_t bos_id = 0, eos_id = 1;
    float rms_eps = 1e-6f, rope_base = 5000000.0f, exp_scale = 3.66f;
    std::vector<std::string> vocab, merges;
    std::vector<int32_t> token_types;

    template<typename T> T rd() { T v; memcpy(&v, base + pos, sizeof(T)); pos += sizeof(T); return v; }
    std::string rd_str() { uint64_t l = rd<uint64_t>(); std::string s((const char *)(base + pos), (size_t)l); pos += (size_t)l; return s; }
    void skip_val(uint32_t t) {
        if (t == 0 || t == 1 || t == 7) pos += 1;
        else if (t == 2 || t == 3) pos += 2;
        else if (t == 4 || t == 5 || t == 6) pos += 4;
        else if (t == 10 || t == 11 || t == 12) pos += 8;
        else if (t == 8) { uint64_t l = rd<uint64_t>(); pos += (size_t)l; }
        else if (t == 9) { uint32_t et = rd<uint32_t>(); uint64_t n = rd<uint64_t>(); for (uint64_t i = 0; i < n; i++) skip_val(et); }
    }
    void parse(const char *path) {
        int fd = open(path, O_RDONLY);
        if (fd < 0) { perror("open gguf"); exit(1); }
        struct stat st; fstat(fd, &st); file_size = (size_t)st.st_size;
        base = (const uint8_t *)mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (base == MAP_FAILED) { perror("mmap"); exit(1); }
        if (rd<uint32_t>() != 0x46554747) { fprintf(stderr, "Bad GGUF\n"); exit(1); }
        (void)rd<uint32_t>();
        uint64_t n_tensors = rd<uint64_t>(), n_kv = rd<uint64_t>();
        for (uint64_t i = 0; i < n_kv; i++) {
            std::string k = rd_str(); uint32_t t = rd<uint32_t>();
            if (k == "general.alignment") alignment = rd<uint32_t>();
            else if (k == "minicpm5_moe.block_count") n_layers = rd<uint32_t>();
            else if (k == "minicpm5_moe.leading_dense_block_count") n_dense = rd<uint32_t>();
            else if (k == "minicpm5_moe.embedding_length") n_embd = rd<uint32_t>();
            else if (k == "minicpm5_moe.feed_forward_length") n_ff = rd<uint32_t>();
            else if (k == "minicpm5_moe.expert_feed_forward_length") n_ff_exp = rd<uint32_t>();
            else if (k == "minicpm5_moe.attention.head_count") n_heads = rd<uint32_t>();
            else if (k == "minicpm5_moe.attention.head_count_kv") n_kv_heads = rd<uint32_t>();
            else if (k == "minicpm5_moe.attention.key_length") head_dim = rd<uint32_t>();
            else if (k == "minicpm5_moe.expert_count") n_experts = rd<uint32_t>();
            else if (k == "minicpm5_moe.expert_used_count") n_experts_used = rd<uint32_t>();
            else if (k == "minicpm5_moe.attention.layer_norm_rms_epsilon") rms_eps = rd<float>();
            else if (k == "minicpm5_moe.rope.freq_base") rope_base = rd<float>();
            else if (k == "minicpm5_moe.expert_weights_scale") exp_scale = rd<float>();
            else if (k == "tokenizer.ggml.bos_token_id") bos_id = rd<uint32_t>();
            else if (k == "tokenizer.ggml.eos_token_id") eos_id = rd<uint32_t>();
            else if (k == "tokenizer.ggml.tokens") {
                (void)rd<uint32_t>(); uint64_t n = rd<uint64_t>();
                vocab.resize((size_t)n); for (uint64_t j = 0; j < n; j++) vocab[j] = rd_str();
            } else if (k == "tokenizer.ggml.token_type") {
                (void)rd<uint32_t>(); uint64_t n = rd<uint64_t>();
                token_types.resize((size_t)n); for (uint64_t j = 0; j < n; j++) token_types[j] = rd<int32_t>();
            } else if (k == "tokenizer.ggml.merges") {
                (void)rd<uint32_t>(); uint64_t n = rd<uint64_t>();
                merges.resize((size_t)n); for (uint64_t j = 0; j < n; j++) merges[j] = rd_str();
            } else skip_val(t);
        }
        for (uint64_t i = 0; i < n_tensors; i++) {
            GgufTensor gt; gt.name = rd_str(); uint32_t nd = rd<uint32_t>();
            gt.dims.resize(nd); for (uint32_t d = 0; d < nd; d++) gt.dims[d] = rd<uint64_t>();
            gt.ttype = rd<uint32_t>(); gt.offset = rd<uint64_t>();
            tensors[gt.name] = std::move(gt);
        }
        data_offset = align_up(pos, alignment);
    }
    const GgufTensor &get(const std::string &name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) { fprintf(stderr, "Missing tensor: %s\n", name.c_str()); exit(1); }
        return it->second;
    }
    const uint8_t *ptr(const GgufTensor &gt) const { return base + data_offset + gt.offset; }
};

static void write_all(int fd, const void *buf, size_t n, uint64_t off) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t w = pwrite(fd, p + done, n - done, (off_t)(off + done));
        if (w <= 0) { perror("pwrite"); exit(1); }
        done += (size_t)w;
    }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <input.gguf> <output.mc5> [--preset q4|q3|q25|q25h|q2] [--threads 8]\n", argv[0]);
        return 1;
    }
    const char *in_path = argv[1], *out_path = argv[2];
    std::string preset = "q3";
    int n_threads = 8;
    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "--preset") == 0 && i + 1 < argc) preset = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) n_threads = atoi(argv[++i]);
    }

    auto t0 = std::chrono::steady_clock::now();
    GgufReader g;
    g.parse(in_path);

    Mc5Header hdr{};
    hdr.magic = MC5_MAGIC; hdr.version = MC5_VERSION;
    hdr.n_layers = g.n_layers; hdr.n_dense_layers = g.n_dense;
    hdr.n_embd = g.n_embd; hdr.n_ff_dense = g.n_ff; hdr.n_ff_exp = g.n_ff_exp;
    hdr.n_heads = g.n_heads; hdr.n_kv_heads = g.n_kv_heads; hdr.head_dim = g.head_dim;
    hdr.n_experts = g.n_experts; hdr.n_experts_used = g.n_experts_used;
    hdr.vocab_size = (uint32_t)g.vocab.size();
    hdr.bos_token_id = g.bos_id; hdr.eos_token_id = g.eos_id;
    hdr.rms_eps = g.rms_eps; hdr.rope_freq_base = g.rope_base; hdr.expert_weights_scale = g.exp_scale;
    hdr.dense_quant = MC5_Q4_ROW;
    hdr.lm_head_quant = MC5_Q4_ROW;

    for (uint32_t l = g.n_dense; l < g.n_layers; l++) {
        if (preset == "q4") {
            hdr.exp_gu_quant[l] = MC5_Q4_ROW; hdr.exp_dn_quant[l] = MC5_Q4_ROW;
        } else if (preset == "q3") {
            hdr.exp_gu_quant[l] = MC5_Q3_ROW; hdr.exp_dn_quant[l] = MC5_Q3_ROW;
        } else if (preset == "q25") {
            // Unsloth-style Dynamic 2.5-bit: blk1..2 Q4, blk3..27 down=Q3, gate/up=Q2
            if (l <= 2) { hdr.exp_gu_quant[l] = MC5_Q4_ROW; hdr.exp_dn_quant[l] = MC5_Q4_ROW; }
            else        { hdr.exp_gu_quant[l] = MC5_Q2_ROW; hdr.exp_dn_quant[l] = MC5_Q3_ROW; }
        } else if (preset == "q25h") {
            // Higher-quality Dynamic: blk1..3 Q4, blk4..27 down=Q4, gate/up=Q2
            if (l <= 3) { hdr.exp_gu_quant[l] = MC5_Q4_ROW; hdr.exp_dn_quant[l] = MC5_Q4_ROW; }
            else        { hdr.exp_gu_quant[l] = MC5_Q2_ROW; hdr.exp_dn_quant[l] = MC5_Q4_ROW; }
        } else {
            hdr.exp_gu_quant[l] = MC5_Q2_ROW; hdr.exp_dn_quant[l] = MC5_Q2_ROW;
        }
    }

    // 1. Serialize tokenizer
    std::vector<uint8_t> tok_blob;
    auto push_u32 = [&](uint32_t v) { size_t s = tok_blob.size(); tok_blob.resize(s + 4); memcpy(tok_blob.data() + s, &v, 4); };
    auto push_bytes = [&](const void *p, size_t n) { size_t s = tok_blob.size(); tok_blob.resize(s + n); memcpy(tok_blob.data() + s, p, n); };
    push_u32((uint32_t)g.vocab.size()); push_u32((uint32_t)g.merges.size());
    for (size_t i = 0; i < g.vocab.size(); i++) {
        push_u32((uint32_t)g.vocab[i].size());
        push_u32((uint32_t)(i < g.token_types.size() ? g.token_types[i] : 1));
        push_bytes(g.vocab[i].data(), g.vocab[i].size());
    }
    for (size_t i = 0; i < g.merges.size(); i++) {
        push_u32((uint32_t)g.merges[i].size());
        push_bytes(g.merges[i].data(), g.merges[i].size());
    }

    // 2. Section offsets
    uint64_t cur = 4096;
    hdr.off_tokenizer = cur; hdr.size_tokenizer = tok_blob.size();
    cur = align_up(cur + hdr.size_tokenizer, 4096);

    size_t embd_row_stride = align_up(4 + g.n_embd, 16);
    hdr.off_embd = cur; hdr.size_embd = (uint64_t)hdr.vocab_size * embd_row_stride;
    cur = align_up(cur + hdr.size_embd, 4096);

    uint64_t dcur = 0;
    auto alloc_d = [&](size_t sz) -> uint64_t { uint64_t r = dcur; dcur = align_up(dcur + sz, 64); return r; };
    int q_dim = g.n_heads * g.head_dim, kv_dim = g.n_kv_heads * g.head_dim;
    for (uint32_t l = 0; l < g.n_layers; l++) {
        hdr.rel_layer_dense[l] = dcur;
        alloc_d(g.n_embd * 4);
        alloc_d(mc5_matrix_bytes(q_dim, g.n_embd, hdr.dense_quant));
        alloc_d(mc5_matrix_bytes(kv_dim, g.n_embd, hdr.dense_quant));
        alloc_d(mc5_matrix_bytes(kv_dim, g.n_embd, hdr.dense_quant));
        alloc_d(mc5_matrix_bytes(q_dim, g.n_embd, hdr.dense_quant));
        alloc_d(mc5_matrix_bytes(g.n_embd, q_dim, hdr.dense_quant));
        alloc_d(g.n_embd * 4);
        if (l < g.n_dense) {
            alloc_d(mc5_matrix_bytes(g.n_ff, g.n_embd, hdr.dense_quant));
            alloc_d(mc5_matrix_bytes(g.n_ff, g.n_embd, hdr.dense_quant));
            alloc_d(mc5_matrix_bytes(g.n_embd, g.n_ff, hdr.dense_quant));
        } else {
            alloc_d((size_t)g.n_experts * g.n_embd * 4);
            alloc_d((size_t)g.n_experts * 4);
            alloc_d(mc5_matrix_bytes(g.n_ff_exp, g.n_embd, hdr.dense_quant));
            alloc_d(mc5_matrix_bytes(g.n_ff_exp, g.n_embd, hdr.dense_quant));
            alloc_d(mc5_matrix_bytes(g.n_embd, g.n_ff_exp, hdr.dense_quant));
        }
    }
    hdr.rel_output_norm = alloc_d(g.n_embd * 4);
    hdr.rel_lm_head     = alloc_d(mc5_matrix_bytes(hdr.vocab_size, g.n_embd, hdr.lm_head_quant));
    hdr.off_dense = cur; hdr.size_dense = dcur;
    cur = align_up(cur + hdr.size_dense, 4096);

    hdr.off_experts = cur;
    uint64_t ecur = 0;
    for (uint32_t l = g.n_dense; l < g.n_layers; l++) {
        hdr.rel_layer_experts[l] = ecur;
        hdr.layer_exp_sz_gu[l] = mc5_matrix_bytes(g.n_ff_exp, g.n_embd, hdr.exp_gu_quant[l]);
        hdr.layer_exp_sz_dn[l] = mc5_matrix_bytes(g.n_embd, g.n_ff_exp, hdr.exp_dn_quant[l]);
        hdr.layer_exp_stride[l] = align_up(2 * hdr.layer_exp_sz_gu[l] + hdr.layer_exp_sz_dn[l], 4096);
        ecur += (uint64_t)g.n_experts * hdr.layer_exp_stride[l];
    }
    hdr.size_experts = ecur;
    uint64_t total_size = hdr.off_experts + hdr.size_experts;

    printf("MC5 v2 preset=%s:\n  dense+head: %.2f MB\n  experts   : %.2f MB\n  RAM total : %.2f MB (excl mmap embd %.1f MB)\n",
           preset.c_str(), hdr.size_dense / 1e6, hdr.size_experts / 1e6,
           (hdr.size_dense + hdr.size_experts) / 1e6, hdr.size_embd / 1e6);

    int out_fd = open(out_path, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) { perror("open out"); exit(1); }
    if (ftruncate(out_fd, (off_t)total_size) != 0) { perror("ftruncate"); exit(1); }
    write_all(out_fd, &hdr, sizeof(hdr), 0);
    write_all(out_fd, tok_blob.data(), tok_blob.size(), hdr.off_tokenizer);

    // 3. token_embd -> Q8_ROW
    {
        const auto &gt = g.get("token_embd.weight");
        const uint8_t *src = g.ptr(gt);
        size_t srb = ggml_row_bytes(gt.ttype, g.n_embd);
        std::vector<uint8_t> embd_out(hdr.size_embd, 0);
        std::atomic<uint32_t> next_r{0};
        std::vector<std::thread> ths;
        for (int t = 0; t < n_threads; t++) {
            ths.emplace_back([&]() {
                std::vector<float> tmp(g.n_embd);
                while (true) {
                    uint32_t r0 = next_r.fetch_add(256);
                    if (r0 >= hdr.vocab_size) break;
                    uint32_t r1 = std::min(r0 + 256, hdr.vocab_size);
                    for (uint32_t r = r0; r < r1; r++) {
                        dequant_row(src + (size_t)r * srb, gt.ttype, tmp.data(), g.n_embd);
                        float amax = 0.0f;
                        for (uint32_t i = 0; i < g.n_embd; i++) amax = std::max(amax, fabsf(tmp[i]));
                        float sc = amax / 127.0f, inv = sc > 1e-12f ? 1.0f / sc : 0.0f;
                        uint8_t *dst = embd_out.data() + (size_t)r * embd_row_stride;
                        memcpy(dst, &sc, 4);
                        int8_t *q = (int8_t *)(dst + 4);
                        for (uint32_t i = 0; i < g.n_embd; i++)
                            q[i] = (int8_t)std::max(-127, std::min(127, (int)lrintf(tmp[i] * inv)));
                    }
                }
            });
        }
        for (auto &th : ths) th.join();
        write_all(out_fd, embd_out.data(), embd_out.size(), hdr.off_embd);
    }

    // 4. Dense + lm_head
    {
        std::vector<uint8_t> dense_buf(hdr.size_dense, 0);
        struct DenseTask { const GgufTensor *gt; int M, K; uint32_t qt; uint8_t *dst; bool raw_f32; };
        std::vector<DenseTask> tasks;
        for (uint32_t l = 0; l < g.n_layers; l++) {
            uint64_t p = hdr.rel_layer_dense[l];
            auto add_f32 = [&](const std::string &nm, size_t nf) {
                tasks.push_back({&g.get(nm), 1, (int)nf, MC5_F32, dense_buf.data() + p, true});
                p = align_up(p + nf * 4, 64);
            };
            auto add_mat = [&](const std::string &nm, int M, int K, uint32_t qt) {
                tasks.push_back({&g.get(nm), M, K, qt, dense_buf.data() + p, false});
                p = align_up(p + mc5_matrix_bytes(M, K, qt), 64);
            };
            std::string pfx = "blk." + std::to_string(l) + ".";
            add_f32(pfx + "attn_norm.weight", g.n_embd);
            add_mat(pfx + "attn_q.weight", q_dim, g.n_embd, hdr.dense_quant);
            add_mat(pfx + "attn_k.weight", kv_dim, g.n_embd, hdr.dense_quant);
            add_mat(pfx + "attn_v.weight", kv_dim, g.n_embd, hdr.dense_quant);
            add_mat(pfx + "attn_gate.weight", q_dim, g.n_embd, hdr.dense_quant);
            add_mat(pfx + "attn_output.weight", g.n_embd, q_dim, hdr.dense_quant);
            add_f32(pfx + "ffn_norm.weight", g.n_embd);
            if (l < g.n_dense) {
                add_mat(pfx + "ffn_gate.weight", g.n_ff, g.n_embd, hdr.dense_quant);
                add_mat(pfx + "ffn_up.weight",   g.n_ff, g.n_embd, hdr.dense_quant);
                add_mat(pfx + "ffn_down.weight", g.n_embd, g.n_ff, hdr.dense_quant);
            } else {
                add_f32(pfx + "ffn_gate_inp.weight", (size_t)g.n_experts * g.n_embd);
                add_f32(pfx + "exp_probs_b.bias", g.n_experts);
                add_mat(pfx + "ffn_gate_shexp.weight", g.n_ff_exp, g.n_embd, hdr.dense_quant);
                add_mat(pfx + "ffn_up_shexp.weight",   g.n_ff_exp, g.n_embd, hdr.dense_quant);
                add_mat(pfx + "ffn_down_shexp.weight", g.n_embd, g.n_ff_exp, hdr.dense_quant);
            }
        }
        tasks.push_back({&g.get("output_norm.weight"), 1, (int)g.n_embd, MC5_F32, dense_buf.data() + hdr.rel_output_norm, true});

        std::atomic<size_t> tidx{0};
        std::vector<std::thread> ths;
        for (int t = 0; t < n_threads; t++) {
            ths.emplace_back([&]() {
                while (true) {
                    size_t i = tidx.fetch_add(1);
                    if (i >= tasks.size()) break;
                    auto &tk = tasks[i];
                    if (tk.raw_f32) dequant_row(g.ptr(*tk.gt), tk.gt->ttype, (float *)tk.dst, tk.K);
                    else            convert_matrix(g.ptr(*tk.gt), tk.gt->ttype, tk.M, tk.K, tk.qt, tk.dst);
                }
            });
        }
        for (auto &th : ths) th.join();

        // lm_head parallel over strips
        {
            const auto &gt = g.get("output.weight");
            const uint8_t *src = g.ptr(gt);
            size_t srb = ggml_row_bytes(gt.ttype, g.n_embd);
            uint8_t *dst = dense_buf.data() + hdr.rel_lm_head;
            float *row_s = (float *)dst;
            uint8_t *tiles = dst + mc5_row_scales_bytes(hdr.vocab_size);
            size_t sb = mc5_strip_bytes(g.n_embd, hdr.lm_head_quant);
            int n_strips = hdr.vocab_size / 32;
            std::atomic<int> next_s{0};
            std::vector<std::thread> lths;
            for (int t = 0; t < n_threads; t++) {
                lths.emplace_back([&]() {
                    std::vector<float> buf(32ULL * g.n_embd);
                    while (true) {
                        int s0 = next_s.fetch_add(16);
                        if (s0 >= n_strips) break;
                        int s1 = std::min(s0 + 16, n_strips);
                        for (int s = s0; s < s1; s++) {
                            for (int r = 0; r < 32; r++)
                                dequant_row(src + (size_t)(s * 32 + r) * srb, gt.ttype, buf.data() + (size_t)r * g.n_embd, g.n_embd);
                            pack_strip_q4_row(buf.data(), g.n_embd, row_s + s * 32, tiles + (size_t)s * sb);
                        }
                    }
                });
            }
            for (auto &th : lths) th.join();
        }
        write_all(out_fd, dense_buf.data(), dense_buf.size(), hdr.off_dense);
    }

    // 5. Experts layer by layer
    for (uint32_t l = g.n_dense; l < g.n_layers; l++) {
        std::string pfx = "blk." + std::to_string(l) + ".";
        const auto &gg = g.get(pfx + "ffn_gate_exps.weight");
        const auto &gu = g.get(pfx + "ffn_up_exps.weight");
        const auto &gd = g.get(pfx + "ffn_down_exps.weight");
        size_t exp_src_g = (size_t)g.n_ff_exp * ggml_row_bytes(gg.ttype, g.n_embd);
        size_t exp_src_u = (size_t)g.n_ff_exp * ggml_row_bytes(gu.ttype, g.n_embd);
        size_t exp_src_d = (size_t)g.n_embd   * ggml_row_bytes(gd.ttype, g.n_ff_exp);
        size_t lbytes = (size_t)g.n_experts * hdr.layer_exp_stride[l];
        std::vector<uint8_t> lbuf(lbytes, 0);

        std::atomic<uint32_t> next_e{0};
        std::vector<std::thread> ths;
        for (int t = 0; t < n_threads; t++) {
            ths.emplace_back([&]() {
                while (true) {
                    uint32_t e = next_e.fetch_add(1);
                    if (e >= g.n_experts) break;
                    uint8_t *dst = lbuf.data() + (size_t)e * hdr.layer_exp_stride[l];
                    convert_matrix(g.ptr(gg) + (size_t)e * exp_src_g, gg.ttype, g.n_ff_exp, g.n_embd,   hdr.exp_gu_quant[l], dst);
                    convert_matrix(g.ptr(gu) + (size_t)e * exp_src_u, gu.ttype, g.n_ff_exp, g.n_embd,   hdr.exp_gu_quant[l], dst + hdr.layer_exp_sz_gu[l]);
                    convert_matrix(g.ptr(gd) + (size_t)e * exp_src_d, gd.ttype, g.n_embd,   g.n_ff_exp, hdr.exp_dn_quant[l], dst + 2 * hdr.layer_exp_sz_gu[l]);
                }
            });
        }
        for (auto &th : ths) th.join();
        write_all(out_fd, lbuf.data(), lbuf.size(), hdr.off_experts + hdr.rel_layer_experts[l]);
        madvise((void *)g.base, g.file_size, MADV_DONTNEED);
    }

    close(out_fd);
    munmap((void *)g.base, g.file_size);
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("DONE -> %s in %.2fs!\n", out_path, dt);
    return 0;
}
