#pragma once
// ============================================================================
// SnapMoE LookAtMyQuant: Zero-Dependency SafeTensors + Minimal JSON Parser
// ============================================================================
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace lamq {

// ============================================================================
// Minimal, fast recursive-descent JSON value (enough for all LAMQ metadata & ST headers)
// ============================================================================
struct JVal {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } type = J_NULL;
    bool b = false;
    double num = 0.0;
    int64_t i64 = 0;
    std::string str;
    std::vector<JVal> arr;
    std::unordered_map<std::string, JVal> obj;

    bool has(const std::string & k) const { return type == J_OBJ && obj.find(k) != obj.end(); }
    const JVal & at(const std::string & k) const {
        auto it = obj.find(k);
        if (it == obj.end()) throw std::runtime_error("JSON missing key: " + k);
        return it->second;
    }
    int64_t as_i64(int64_t def = 0) const { return type == J_NUM ? i64 : def; }
    int as_int(int def = 0) const { return type == J_NUM ? static_cast<int>(i64) : def; }
    double as_f64(double def = 0.0) const { return type == J_NUM ? num : def; }
    bool as_bool(bool def = false) const { return type == J_BOOL ? b : def; }
    const std::string & as_str() const { return str; }
};

class JsonParser {
    const char * p_;
    const char * end_;
    JsonParser(const char * p, const char * e) : p_(p), end_(e) {}

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) ++p_;
    }

    std::string parse_string() {
        if (p_ >= end_ || *p_ != '"') throw std::runtime_error("JSON expected '\"'");
        ++p_;
        std::string out;
        while (p_ < end_ && *p_ != '"') {
            if (*p_ == '\\' && p_ + 1 < end_) {
                ++p_;
                switch (*p_) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'u': {
                        if (p_ + 4 < end_) {
                            char hex[5] = {p_[1], p_[2], p_[3], p_[4], 0};
                            uint32_t cp = static_cast<uint32_t>(std::strtoul(hex, nullptr, 16));
                            p_ += 4;
                            if (cp < 0x80) out.push_back(static_cast<char>(cp));
                            else if (cp < 0x800) {
                                out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                            } else {
                                out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                            }
                        }
                        break;
                    }
                    default: out.push_back(*p_); break;
                }
                ++p_;
            } else {
                out.push_back(*p_++);
            }
        }
        if (p_ >= end_ || *p_ != '"') throw std::runtime_error("JSON unterminated string");
        ++p_;
        return out;
    }

    JVal parse_val() {
        skip_ws();
        if (p_ >= end_) throw std::runtime_error("JSON unexpected EOF");
        char c = *p_;
        if (c == '"') {
            JVal v; v.type = JVal::J_STR; v.str = parse_string(); return v;
        }
        if (c == '{') {
            ++p_;
            JVal v; v.type = JVal::J_OBJ;
            skip_ws();
            if (p_ < end_ && *p_ == '}') { ++p_; return v; }
            while (p_ < end_) {
                skip_ws();
                std::string k = parse_string();
                skip_ws();
                if (p_ >= end_ || *p_ != ':') throw std::runtime_error("JSON expected ':'");
                ++p_;
                v.obj.emplace(std::move(k), parse_val());
                skip_ws();
                if (p_ < end_ && *p_ == ',') { ++p_; continue; }
                if (p_ < end_ && *p_ == '}') { ++p_; break; }
                throw std::runtime_error("JSON expected ',' or '}'");
            }
            return v;
        }
        if (c == '[') {
            ++p_;
            JVal v; v.type = JVal::J_ARR;
            skip_ws();
            if (p_ < end_ && *p_ == ']') { ++p_; return v; }
            while (p_ < end_) {
                v.arr.push_back(parse_val());
                skip_ws();
                if (p_ < end_ && *p_ == ',') { ++p_; continue; }
                if (p_ < end_ && *p_ == ']') { ++p_; break; }
                throw std::runtime_error("JSON expected ',' or ']'");
            }
            return v;
        }
        if (c == 't' && end_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) {
            p_ += 4; JVal v; v.type = JVal::J_BOOL; v.b = true; return v;
        }
        if (c == 'f' && end_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) {
            p_ += 5; JVal v; v.type = JVal::J_BOOL; v.b = false; return v;
        }
        if (c == 'n' && end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) {
            p_ += 4; JVal v; v.type = JVal::J_NULL; return v;
        }
        // Number
        const char * start = p_;
        bool is_float = false;
        if (*p_ == '-') ++p_;
        while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        if (p_ < end_ && *p_ == '.') { is_float = true; ++p_; while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_; }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            is_float = true; ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        std::string tmp(start, static_cast<size_t>(p_ - start));
        JVal v; v.type = JVal::J_NUM;
        v.num = std::strtod(tmp.c_str(), nullptr);
        v.i64 = is_float ? static_cast<int64_t>(v.num) : std::strtoll(tmp.c_str(), nullptr, 10);
        return v;
    }

public:
    static JVal parse(const char * data, size_t len) {
        JsonParser jp{data, data + len};
        return jp.parse_val();
    }
    static JVal parse_file(const std::string & path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open JSON file: " + path);
        std::ostringstream ss;
        ss << f.rdbuf();
        std::string s = ss.str();
        return parse(s.data(), s.size());
    }
};

// ============================================================================
// SafeTensors Zero-Copy / Pread Loader (evicts file page cache on close!)
// ============================================================================
struct STTensor {
    std::string dtype; // "F32", "F16", "BF16", "I32", "U8", "I8", "I64"
    std::vector<int64_t> shape;
    size_t offset = 0; // relative to data_base
    size_t nbytes = 0;
    const uint8_t * ptr = nullptr;

    size_t numel() const {
        size_t n = 1;
        for (auto s : shape) n *= static_cast<size_t>(s);
        return n;
    }
};

struct SafeTensorsFile {
    int fd = -1;
    uint8_t * mapped = nullptr;
    size_t file_size = 0;
    size_t data_offset = 0;
    const uint8_t * raw_base() const { return mapped; }
    std::unordered_map<std::string, STTensor> tensors;

    SafeTensorsFile() = default;
    ~SafeTensorsFile() { close(); }
    SafeTensorsFile(const SafeTensorsFile &) = delete;
    SafeTensorsFile & operator=(const SafeTensorsFile &) = delete;

    bool open(const std::string & path) {
        close();
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st {};
        if (::fstat(fd, &st) != 0 || st.st_size < 8) { close(); return false; }
        file_size = static_cast<size_t>(st.st_size);
        void * m = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m == MAP_FAILED) { close(); return false; }
        mapped = static_cast<uint8_t *>(m);
        uint64_t hlen = 0;
        std::memcpy(&hlen, mapped, 8);
        if (8 + hlen > file_size) { close(); return false; }
        data_offset = 8 + static_cast<size_t>(hlen);
        JVal hdr = JsonParser::parse(reinterpret_cast<const char *>(mapped + 8), static_cast<size_t>(hlen));
        for (const auto & kv : hdr.obj) {
            if (kv.first == "__metadata__") continue;
            STTensor t;
            t.dtype = kv.second.at("dtype").as_str();
            for (const auto & sv : kv.second.at("shape").arr) t.shape.push_back(sv.as_i64());
            const auto & offs = kv.second.at("data_offsets").arr;
            size_t s0 = static_cast<size_t>(offs[0].as_i64());
            size_t s1 = static_cast<size_t>(offs[1].as_i64());
            if (data_offset + s1 > file_size) {
                std::fprintf(stderr, "[safetensors] File truncated: %s (need %zu, have %zu)\n",
                             path.c_str(), data_offset + s1, file_size);
                close();
                return false;
            }
            t.offset = s0;
            t.nbytes = s1 - s0;
            t.ptr = mapped + data_offset + s0;
            tensors.emplace(kv.first, std::move(t));
        }
        return true;
    }

    bool has(const std::string & name) const { return tensors.find(name) != tensors.end(); }

    const STTensor & get(const std::string & name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("SafeTensors missing tensor: " + name);
        return it->second;
    }

    void drop_page_cache() const {
        if (mapped && file_size > 0) ::madvise(mapped, file_size, MADV_DONTNEED);
        if (fd >= 0) ::posix_fadvise(fd, 0, static_cast<off_t>(file_size), POSIX_FADV_DONTNEED);
    }

    void close() {
        if (mapped && file_size > 0) {
            ::madvise(mapped, file_size, MADV_DONTNEED);
            ::munmap(mapped, file_size);
        }
        if (fd >= 0) {
            ::posix_fadvise(fd, 0, static_cast<off_t>(file_size), POSIX_FADV_DONTNEED);
            ::close(fd);
        }
        mapped = nullptr;
        fd = -1;
        file_size = 0;
        data_offset = 0;
        tensors.clear();
    }
};

// Fast BF16 / F16 conversion helpers
inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f; std::memcpy(&f, &u, 4); return f;
}

inline float fp16_to_f32(uint16_t h) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    __fp16 fp; std::memcpy(&fp, &h, 2); return static_cast<float>(fp);
#else
    uint32_t s = (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else { e = 1; while ((m & 0x400u) == 0) { m <<= 1; e--; } m &= 0x3FFu; u = s | ((e + 112) << 23) | (m << 13); }
    } else if (e == 31) u = s | 0x7F800000u | (m << 13);
    else u = s | ((e + 112) << 23) | (m << 13);
    float f; std::memcpy(&f, &u, 4); return f;
#endif
}

inline void tensor_to_f32(const STTensor & t, std::vector<float> & out) {
    size_t n = t.numel();
    out.resize(n);
    if (t.dtype == "F32") {
        std::memcpy(out.data(), t.ptr, n * 4);
    } else if (t.dtype == "BF16") {
        const uint16_t * src = reinterpret_cast<const uint16_t *>(t.ptr);
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(src[i]);
    } else if (t.dtype == "F16") {
        const uint16_t * src = reinterpret_cast<const uint16_t *>(t.ptr);
        for (size_t i = 0; i < n; ++i) out[i] = fp16_to_f32(src[i]);
    } else if (t.dtype == "I8") {
        const int8_t * src = reinterpret_cast<const int8_t *>(t.ptr);
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(src[i]);
    } else {
        throw std::runtime_error("tensor_to_f32 unsupported dtype: " + t.dtype);
    }
}

} // namespace lamq
