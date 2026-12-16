// SPDX-License-Identifier: Apache-2.0
// KISI0004 reader for bihaba-serve engines: format_minor 0, 1 (spec KISI-FORMAT 4.1) and 2 (spec 4.2, as implemented
// by the bihaba-creator reference reader ref/kisi_ref.py: QPACK, tensor digests and root hash, Ed25519 signature,
// shards, embedded files, self-test).
//
// Header-only, C++17, no dependencies beyond POSIX mmap. The whole file is mapped read-only; tensors are
// returned as pointers into the mapping (zero copy), so the payload can be handed to Metal with
// newBufferWithBytesNoCopy (payload_offset is 16384-aligned, the Apple Silicon page size).
//
// Every rule of spec section 13 is checked before the bytes it protects are used (the file is untrusted).
// open() returns false and sets error() to "RULE: message" on the first violated rule.
// Valid vs supported (spec 2.3): this reader validates the container; an engine reports "unsupported" separately.
#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "kisi_crypto.h"
#include "kisi_json.h"

namespace kisi {

constexpr uint64_t ALIGN = 16384, TENSOR_ALIGN = 64;
constexpr uint32_t MINOR_MAX = 1;   // spec 4.1 (minor 2 is accepted only once all its rules are implemented)
constexpr uint32_t NONE32 = 0xFFFFFFFFu;

enum DType : uint32_t { F32 = 0, F16 = 1, BF16 = 2, Q8_0 = 3, Q4_0_QS = 4, Q4_0_SC = 5, I32 = 6, U8 = 7, QPACK = 8 };
inline const char* dtype_name(uint32_t d) {
    static const char* n[] = {"F32", "F16", "BF16", "Q8_0", "Q4_0_QS", "Q4_0_SC", "I32", "U8", "QPACK"};
    return d < 9 ? n[d] : "?";
}
inline bool qbits_ok(uint32_t b) { return b == 2 || b == 3 || b == 4 || b == 5 || b == 6 || b == 8; }
inline const char* layer_kind_name(uint32_t k) {
    static const char* n[] = {"?", "kisi3", "delta", "attention", "eq_moe", "qdelta", "qattn"};
    return k < 7 ? n[k] : "?";
}
inline const char* role_name(uint32_t r) {
    static const char* n[] = {"?", "bos", "eos", "pad", "unk", "image_begin", "image_end", "audio_begin", "audio_end",
                              "tool_call_begin", "tool_call_end", "tool_result_begin", "tool_result_end", "turn_system",
                              "turn_user", "turn_assistant", "turn_end", "think_begin", "think_end", "interrupt"};
    return r < 20 ? n[r] : "?";
}

inline uint64_t fnv1a64(const uint8_t* p, size_t n, uint64_t h = 0xCBF29CE484222325ull) {
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 0x100000001B3ull;
    return h;
}
template <class T> inline T rd(const uint8_t* p) { T v; std::memcpy(&v, p, sizeof(T)); return v; }   // little-endian hosts
inline bool fits(uint64_t off, uint64_t n, uint64_t limit) { return off <= limit && n <= limit - off; }

// IEEE half → float, bit-exact (subnormals, ±0, ±inf, NaN payload kept like numpy).
inline float f16_to_f32(uint16_t h) {
    uint32_t s = uint32_t(h & 0x8000) << 16, e = (h >> 10) & 0x1F, m = h & 0x3FF, f;
    if (e == 0) {
        if (m == 0) f = s;
        else { e = 113; while (!(m & 0x400)) { m <<= 1; --e; } f = s | (e << 23) | ((m & 0x3FF) << 13); }
    } else if (e == 31) f = s | 0x7F800000u | (m << 13);
    else f = s | ((e + 112) << 23) | (m << 13);
    float out; std::memcpy(&out, &f, 4); return out;
}
inline float bf16_to_f32(uint16_t b) { uint32_t f = uint32_t(b) << 16; float o; std::memcpy(&o, &f, 4); return o; }

struct Tensor {
    std::string name;
    uint32_t dtype = 0, ndim = 0;
    uint64_t shape[4] = {0, 0, 0, 0};
    uint64_t offset = 0, bytes = 0;
    int32_t layer = -1;
    uint32_t shard = 0;                  // 0 = main file, k = shard k (minor 2)
    uint32_t qbits = 0, qgroup = 0;      // QPACK
    int32_t scales = -1, biases = -1;    // QPACK companions (index into tensors_list())
    bool has_sha = false; uint8_t sha256[32] = {0};
    const uint8_t* data = nullptr;       // into the mapping (main file or shard)
    uint64_t numel() const { uint64_t n = 1; for (uint32_t i = 0; i < ndim; ++i) n *= shape[i]; return n; }
    uint64_t cols() const { return shape[ndim - 1]; }
};
struct Layer { uint32_t kind, dim, heads, num_experts, expert_dim, top_k, window; uint64_t block_offset, block_bytes; };
struct Special { uint32_t role; int32_t id; std::string text; };
struct Tokenizer {
    bool present = false;
    uint32_t kind = 0, n_entries = 0, n_merges = 0, byte_fallback = 0;
    std::string teacher; uint64_t teacher_hash = 0, entries_fnv = 0;
    const uint8_t* entries = nullptr; uint64_t entries_bytes = 0;   // {u16 len, f32 score, bytes} × n_entries, then merges
    const uint8_t* merges = nullptr;                                 // {u32 a, u32 b} × n_merges
};
// Profile families 1 (qwen35) and 2 (qwen3), version 1 (spec 11); family 3 (qwen_moe_hybrid, minor 2) adds `x3`.
struct Profile3 {
    uint32_t num_experts, top_k, moe_ffn, shared_ffn, norm_topk, hc_count, hc_lowrank, ple_dim, ple_conv_k, ngram_size,
             heads_per_ngram, ix_heads, ix_kv_heads, ix_head_dim, ix_budget, ix_compress;
    uint64_t ngram_vocab_base; uint32_t output_gate, pad1; uint8_t ple_layers[32]; uint32_t mrope[3];
};
struct EmbeddedFile { std::string name; uint64_t offset, bytes; uint8_t sha256[32]; };
struct Profile {
    bool present = false, known = false;
    uint32_t family = 0, version = 0; uint64_t bytes = 0;
    uint32_t n_layers, dim, ffn, vocab, heads, kv_heads, head_dim, rot_dim, nk, nv, dk, dv, conv_k, tie, norm_plus_one,
             angle_f32, has_tokenizer, max_context, bos_id, eos_id, attn_plain, pad0;
    double eps, eps_l2, rope_theta;
    Profile3 x3{};
};

class File {
public:
    ~File() { close(); }
    File() = default;
    File(const File&) = delete;
    File& operator=(const File&) = delete;

    bool open(const std::string& path) {
        close();
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return fail("X00", "cannot open " + path);
        struct stat st{};
        if (fstat(fd, &st) != 0) { ::close(fd); return fail("X00", "cannot stat"); }
        size_ = uint64_t(st.st_size);
        if (size_ < ALIGN) { ::close(fd); return fail("H01", "file smaller than the 16384-byte header"); }
        void* m = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) return fail("X00", "mmap failed");
        base_ = static_cast<const uint8_t*>(m);
        return header() && tensors() && layers() && tokenizer() && special() && provenance() && modality() && profile();
    }
    void close() {
        if (base_) munmap(const_cast<uint8_t*>(base_), size_);
        base_ = nullptr; size_ = 0;
        tensors_.clear(); by_name_.clear(); layers_.clear(); specials_.clear();
        tok_ = Tokenizer{}; prof_ = Profile{}; prov_.clear(); err_.clear();
    }

    const std::string& error() const { return err_; }
    const uint8_t* base() const { return base_; }
    uint64_t size() const { return size_; }
    uint32_t minor() const { return minor_; }
    uint32_t n_layers() const { return n_layers_; }
    uint32_t dim() const { return dim_; }
    uint32_t heads() const { return heads_; }
    uint32_t num_experts() const { return num_experts_; }
    uint32_t vocab() const { return vocab_; }
    uint32_t modal_mask() const { return modal_mask_; }
    uint64_t meta_hash64() const { return meta_hash_; }
    uint64_t payload_offset() const { return payload_off_; }
    uint64_t payload_bytes() const { return payload_bytes_; }
    const std::vector<Tensor>& tensors_list() const { return tensors_; }
    const std::vector<Layer>& layer_table() const { return layers_; }
    const std::vector<Special>& specials() const { return specials_; }
    const Tokenizer& tok() const { return tok_; }
    const Profile& prof() const { return prof_; }
    const std::string& provenance_json() const { return prov_; }
    const uint32_t* modality_fields() const { return modal_; }
    const Tensor* find(const std::string& n) const { auto it = by_name_.find(n); return it == by_name_.end() ? nullptr : &tensors_[it->second]; }

    // Dequantised f32 values (spec 12.1: bit-exact). For a Q4_0 matrix pass the .qs tensor.
    bool values(const Tensor& t, std::vector<float>& out) const {
        const uint64_t n = t.numel();
        out.resize(n);
        const uint8_t* p = t.data;
        switch (t.dtype) {
        case F32: std::memcpy(out.data(), p, n * 4); return true;
        case F16: case Q4_0_SC: for (uint64_t i = 0; i < n; ++i) out[i] = f16_to_f32(rd<uint16_t>(p + 2 * i)); return true;
        case BF16: for (uint64_t i = 0; i < n; ++i) out[i] = bf16_to_f32(rd<uint16_t>(p + 2 * i)); return true;
        case I32: for (uint64_t i = 0; i < n; ++i) out[i] = float(rd<int32_t>(p + 4 * i)); return true;
        case U8: for (uint64_t i = 0; i < n; ++i) out[i] = float(p[i]); return true;
        case Q8_0:
            for (uint64_t g = 0; g < n / 32; ++g) {
                const float s = f16_to_f32(rd<uint16_t>(p + 34 * g));
                for (int j = 0; j < 32; ++j) out[32 * g + j] = float(int8_t(p[34 * g + 2 + j])) * s;
            }
            return true;
        case Q4_0_QS: {
            const Tensor* sc = find(t.name.substr(0, t.name.size() - 3) + ".sc");
            if (!sc) return false;
            for (uint64_t g = 0; g < n / 32; ++g) {
                const float s = f16_to_f32(rd<uint16_t>(sc->data + 2 * g));
                for (int j = 0; j < 16; ++j) {
                    const uint8_t b = p[16 * g + j];
                    out[32 * g + 2 * j] = float(int(b & 15) - 8) * s;
                    out[32 * g + 2 * j + 1] = float(int(b >> 4) - 8) * s;
                }
            }
            return true;
        }
        }
        return false;
    }
    uint64_t value_digest(const Tensor& t) const {
        std::vector<float> v;
        if (!values(t, v)) return 0;
        return fnv1a64(reinterpret_cast<const uint8_t*>(v.data()), v.size() * 4);
    }

private:
    bool fail(const char* rule, const std::string& m) { err_ = std::string(rule) + ": " + m; return false; }
    bool need(bool c, const char* rule, const std::string& m) { return c ? true : fail(rule, m); }

    bool header() {
        const uint8_t* d = base_;
        if (!need(std::memcmp(d, "KISI0004", 8) == 0, "H02", "magic is not KISI0004")) return false;
        const uint32_t version = rd<uint32_t>(d + 8);
        minor_ = rd<uint32_t>(d + 12); n_layers_ = rd<uint32_t>(d + 16); dim_ = rd<uint32_t>(d + 20);
        heads_ = rd<uint32_t>(d + 24); num_experts_ = rd<uint32_t>(d + 28); top_k_ = rd<uint32_t>(d + 36);
        vocab_ = rd<uint32_t>(d + 40); n_tensors_ = rd<uint32_t>(d + 44); preset_ = rd<uint32_t>(d + 48);
        modal_mask_ = rd<uint32_t>(d + 52);
        const uint32_t pad0 = rd<uint32_t>(d + 56), pad1 = rd<uint32_t>(d + 60);
        const uint64_t file_size = rd<uint64_t>(d + 64), meta_off = rd<uint64_t>(d + 72);
        meta_bytes_ = rd<uint64_t>(d + 80); meta_hash_ = rd<uint64_t>(d + 88);
        payload_off_ = rd<uint64_t>(d + 96); payload_bytes_ = rd<uint64_t>(d + 104);
        if (!need(version == 4, "H03", "version must be 4")) return false;
        if (!need(minor_ <= MINOR_MAX, "H04", "format_minor " + std::to_string(minor_) + " is newer than this reader (1)")) return false;
        if (!need(file_size == size_, "H05", "file_size does not match the real size")) return false;
        if (!need(n_layers_ >= 1 && n_layers_ <= 256, "H06", "n_layers out of range")) return false;
        if (!need(dim_ >= 32 && dim_ <= 16384 && dim_ % 32 == 0, "H06", "dim invalid")) return false;
        if (!need(heads_ >= 1 && dim_ % heads_ == 0, "H06", "heads does not divide dim")) return false;
        if (!need(num_experts_ <= 1024 && top_k_ <= num_experts_, "H06", "experts/top_k invalid")) return false;
        if (!need(vocab_ >= 1 && vocab_ <= (1u << 20), "H06", "vocab out of range")) return false;
        if (!need(n_tensors_ <= 65536, "H06", "n_tensors too large")) return false;
        if (!need(preset_ <= 3 && modal_mask_ <= 15 && (modal_mask_ & 1), "H06", "preset/modal_mask invalid")) return false;
        if (!need(pad0 == 0 && pad1 == 0, "H07", "header padding not zero")) return false;
        for (uint64_t i = 376; i < ALIGN; ++i) if (d[i]) return fail("H07", "header reserved bytes not zero");
        if (!need(meta_off == ALIGN && meta_bytes_ > 0 && meta_bytes_ <= (256ull << 20) && fits(meta_off, meta_bytes_, size_),
                  "H08", "meta zone outside the file")) return false;
        const uint64_t meta_end = meta_off + meta_bytes_;
        if (!need(payload_off_ % ALIGN == 0 && payload_off_ >= meta_end && fits(payload_off_, payload_bytes_, size_) &&
                  payload_off_ + payload_bytes_ == size_, "H09", "payload zone invalid")) return false;
        const uint32_t used = minor_ == 0 ? 6 : 7;
        for (int i = 0; i < 16; ++i) {
            const uint64_t o = rd<uint64_t>(d + 120 + 16 * i), n = rd<uint64_t>(d + 128 + 16 * i);
            sec_[i][0] = sec_[i][1] = 0; has_sec_[i] = false;
            if (uint32_t(i) >= used) { if (!need(o == 0 && n == 0, "H10", "unused section slot must be zero")) return false; continue; }
            if (i == 6 && o == 0 && n == 0) continue;                       // profile is optional
            if (!need(o >= meta_off && o % 8 == 0 && fits(o, n, meta_end), "H10", "section outside the meta zone")) return false;
            sec_[i][0] = o; sec_[i][1] = n; has_sec_[i] = true;
        }
        return need(fnv1a64(d + meta_off, meta_bytes_) == meta_hash_, "H11", "meta zone hash mismatch");
    }

    static uint64_t nbytes(uint32_t dt, const uint64_t* shape, uint32_t ndim) {
        if (ndim < 1 || ndim > 4) return 0;
        uint64_t n = 1;
        for (uint32_t i = 0; i < ndim; ++i) {
            const uint64_t s = shape[i];
            if (s == 0 || s > (1ull << 40) || n > (1ull << 46) / s) return 0;
            n *= s;
        }
        const uint64_t cols = shape[ndim - 1];
        switch (dt) {
        case F32: case I32: return 4 * n;
        case F16: case BF16: case Q4_0_SC: return 2 * n;
        case U8: return n;
        case Q8_0: return cols % 32 ? 0 : n / 32 * 34;
        case Q4_0_QS: return cols % 32 ? 0 : n / 2;
        }
        return 0;
    }

    bool tensors() {
        const uint64_t o = sec_[0][0], n = sec_[0][1];
        if (!need(n == uint64_t(n_tensors_) * 160, "T01", "tensor section size != n_tensors * 160")) return false;
        tensors_.resize(n_tensors_);
        for (uint32_t i = 0; i < n_tensors_; ++i) {
            const uint8_t* e = base_ + o + 160ull * i;
            uint32_t z = 0; while (z < 96 && e[z]) ++z;
            if (!need(z > 0 && z < 96, "T02", "tensor name empty or not NUL-terminated")) return false;
            for (uint32_t k = 0; k < z; ++k) if (e[k] < 0x21 || e[k] > 0x7E) return fail("T02", "tensor name has non-printable bytes");
            for (uint32_t k = z; k < 96; ++k) if (e[k]) return fail("T02", "bytes after the name's NUL not zero");
            Tensor& t = tensors_[i];
            t.name.assign(reinterpret_cast<const char*>(e), z);
            if (!need(by_name_.emplace(t.name, i).second, "T03", "duplicate tensor name " + t.name)) return false;
            t.dtype = rd<uint32_t>(e + 96); t.ndim = rd<uint32_t>(e + 100);
            for (int k = 0; k < 4; ++k) t.shape[k] = rd<uint64_t>(e + 104 + 8 * k);
            t.offset = rd<uint64_t>(e + 136); t.bytes = rd<uint64_t>(e + 144); t.layer = rd<int32_t>(e + 152);
            const uint32_t pad = rd<uint32_t>(e + 156);
            if (!need(t.dtype < 8 && pad == 0, "T04", "tensor " + t.name + ": unknown dtype or padding")) return false;
            if (!need(t.ndim >= 1 && t.ndim <= 4, "T05", "tensor " + t.name + ": ndim")) return false;
            for (uint32_t k = t.ndim; k < 4; ++k) if (t.shape[k]) return fail("T05", "tensor " + t.name + ": unused dims not zero");
            const uint64_t want = nbytes(t.dtype, t.shape, t.ndim);
            if (!need(want != 0 && want == t.bytes, "T06", "tensor " + t.name + ": bytes do not match dtype/shape")) return false;
            if (!need(t.offset % TENSOR_ALIGN == 0 && t.offset >= payload_off_ && fits(t.offset, t.bytes, size_), "T07",
                      "tensor " + t.name + " outside the payload zone")) return false;
            if (!need(t.layer >= -1 && t.layer < int32_t(n_layers_), "T08", "tensor " + t.name + ": layer index")) return false;
            t.data = base_ + t.offset;
        }
        for (const Tensor& t : tensors_) {                                   // Q4_0 siblings (spec 5.3)
            if (t.dtype != Q4_0_QS && t.dtype != Q4_0_SC) continue;
            const size_t dot = t.name.rfind('.');
            const std::string base = dot == std::string::npos ? t.name : t.name.substr(0, dot);
            const std::string suf = dot == std::string::npos ? "" : t.name.substr(dot + 1);
            const bool qs = t.dtype == Q4_0_QS;
            if (!need(suf == (qs ? "qs" : "sc"), "T09", "tensor " + t.name + ": Q4_0 suffix")) return false;
            const Tensor* o2 = find(base + (qs ? ".sc" : ".qs"));
            if (!need(o2 != nullptr, "T09", "tensor " + t.name + ": Q4_0 sibling missing")) return false;
            if (qs) {
                bool ok = o2->dtype == Q4_0_SC && o2->ndim == t.ndim;
                for (uint32_t k = 0; ok && k + 1 < t.ndim; ++k) ok = o2->shape[k] == t.shape[k];
                ok = ok && o2->shape[t.ndim - 1] == t.shape[t.ndim - 1] / 32;
                if (!need(ok, "T09", "tensor " + t.name + ": sibling .sc shape")) return false;
            }
        }
        return true;
    }

    bool layers() {
        const uint64_t o = sec_[1][0], n = sec_[1][1];
        if (!need(n == uint64_t(n_layers_) * 48, "L01", "layer section size != n_layers * 48")) return false;
        const uint32_t kmax = minor_ == 0 ? 4 : 6;
        for (uint32_t i = 0; i < n_layers_; ++i) {
            const uint8_t* e = base_ + o + 48ull * i;
            Layer L{rd<uint32_t>(e), rd<uint32_t>(e + 4), rd<uint32_t>(e + 8), rd<uint32_t>(e + 12), rd<uint32_t>(e + 16),
                    rd<uint32_t>(e + 20), rd<uint32_t>(e + 24), rd<uint64_t>(e + 32), rd<uint64_t>(e + 40)};
            const uint32_t pad = rd<uint32_t>(e + 28);
            if (!need(L.kind >= 1 && L.kind <= kmax && pad == 0, "L02", "layer kind unknown")) return false;
            if (!need(L.dim == dim_ && L.heads >= 1, "L03", "layer dim must equal header dim, heads >= 1")) return false;
            if (!need(L.num_experts <= 1024 && L.top_k <= L.num_experts, "L03", "layer experts/top_k invalid")) return false;
            if (L.kind == 1) {
                if (!need(L.block_offset % ALIGN == 0 && L.block_offset >= payload_off_ && fits(L.block_offset, L.block_bytes, size_) &&
                          L.block_bytes >= 512, "L04", "embedded KISI0003 block outside payload")) return false;
            } else if (!need(L.block_offset == 0 && L.block_bytes == 0, "L04", "block offset only for kind kisi3")) return false;
            layers_.push_back(L);
        }
        return true;
    }

    bool tokenizer() {
        const uint64_t o = sec_[2][0], n = sec_[2][1];
        if (n == 0 && minor_ >= 1) return true;
        if (!need(n >= 88, "K01", "tokenizer section too small")) return false;
        const uint8_t* h = base_ + o;
        tok_.kind = rd<uint32_t>(h); tok_.n_entries = rd<uint32_t>(h + 4); tok_.n_merges = rd<uint32_t>(h + 8);
        tok_.byte_fallback = rd<uint32_t>(h + 12); tok_.teacher_hash = rd<uint64_t>(h + 80);
        const uint8_t* te = h + 16; const void* nul = std::memchr(te, 0, 64);
        if (!need(tok_.kind <= 2 && tok_.n_entries == vocab_ && tok_.byte_fallback <= 1 && nul, "K02", "tokenizer header invalid")) return false;
        if (!need(tok_.kind == 1 || tok_.n_merges == 0, "K02", "n_merge only allowed for BPE")) return false;
        tok_.teacher.assign(reinterpret_cast<const char*>(te), static_cast<const uint8_t*>(nul) - te);
        uint64_t p = o + 88; const uint64_t end = o + n;
        for (uint32_t i = 0; i < tok_.n_entries; ++i) {
            if (!need(end - p >= 6, "K03", "tokenizer entry truncated")) return false;
            const uint16_t ln = rd<uint16_t>(base_ + p);
            if (!need(ln >= 1 && p + 6 + ln <= end, "K03", "tokenizer entry invalid")) return false;
            if (tok_.kind == 0 && !need(ln == 1 && base_[p + 6] == i, "K03", "byte tokenizer: entry i must be byte i")) return false;
            p += 6 + ln;
        }
        if (!need(end - p == 8ull * tok_.n_merges, "K04", "merge table length mismatch")) return false;
        for (uint32_t r = 0; r < tok_.n_merges; ++r)
            if (!need(rd<uint32_t>(base_ + p + 8ull * r) < tok_.n_entries && rd<uint32_t>(base_ + p + 8ull * r + 4) < tok_.n_entries,
                      "K04", "merge refers to a token outside the vocab")) return false;
        tok_.present = true;
        tok_.entries = base_ + o + 88; tok_.entries_bytes = end - (o + 88); tok_.merges = base_ + p;
        tok_.entries_fnv = fnv1a64(tok_.entries, tok_.entries_bytes);
        return true;
    }

    bool special() {
        const uint64_t o = sec_[3][0], n = sec_[3][1];
        if (!need(n % 64 == 0, "S01", "special token section not a multiple of 64")) return false;
        for (uint64_t i = 0; i < n / 64; ++i) {
            const uint8_t* e = base_ + o + 64 * i;
            const uint32_t role = rd<uint32_t>(e); const int32_t id = rd<int32_t>(e + 4);
            const void* nul = std::memchr(e + 8, 0, 56);
            if (!need(role >= 1 && role <= 19 && id >= -1 && id < int32_t(vocab_) && nul && (id >= 0 || e[8] != 0),
                      "S02", "special token invalid")) return false;
            specials_.push_back({role, id, std::string(reinterpret_cast<const char*>(e + 8), static_cast<const uint8_t*>(nul) - (e + 8))});
        }
        return true;
    }

    // Strict-enough JSON check matching Python json.loads (which also accepts NaN / Infinity literals).
    struct J {
        const uint8_t* p; const uint8_t* e; int depth = 0;
        void ws() { while (p < e && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p; }
        bool lit(const char* s) { size_t n = std::strlen(s); if (size_t(e - p) < n || std::memcmp(p, s, n)) return false; p += n; return true; }
        bool str() {
            if (p >= e || *p != '"') return false; ++p;
            while (p < e) {
                uint8_t c = *p++;
                if (c == '"') return true;
                if (c < 0x20) return false;
                if (c == '\\') {
                    if (p >= e) return false;
                    c = *p++;
                    if (c == 'u') { for (int k = 0; k < 4; ++k) { if (p >= e || !isxdigit(*p)) return false; ++p; } }
                    else if (!std::strchr("\"\\/bfnrt", c)) return false;
                }
            }
            return false;
        }
        bool num() {
            const uint8_t* s = p;
            if (p < e && *p == '-') ++p;
            if (lit("Infinity")) return true;
            if (p >= e) return false;
            if (*p == '0') ++p; else if (*p >= '1' && *p <= '9') { while (p < e && isdigit(*p)) ++p; } else return false;
            if (p < e && *p == '.') { ++p; if (p >= e || !isdigit(*p)) return false; while (p < e && isdigit(*p)) ++p; }
            if (p < e && (*p == 'e' || *p == 'E')) { ++p; if (p < e && (*p == '+' || *p == '-')) ++p; if (p >= e || !isdigit(*p)) return false; while (p < e && isdigit(*p)) ++p; }
            return p > s;
        }
        bool val() {
            if (++depth > 512) return false;
            ws(); if (p >= e) return false;
            bool ok;
            if (*p == '{') {
                ++p; ws();
                if (p < e && *p == '}') { ++p; ok = true; }
                else for (;;) { ws(); if (!str()) return false; ws(); if (p >= e || *p++ != ':') return false; if (!val()) return false; ws();
                                if (p < e && *p == ',') { ++p; continue; } if (p < e && *p == '}') { ++p; ok = true; break; } return false; }
            } else if (*p == '[') {
                ++p; ws();
                if (p < e && *p == ']') { ++p; ok = true; }
                else for (;;) { if (!val()) return false; ws(); if (p < e && *p == ',') { ++p; continue; } if (p < e && *p == ']') { ++p; ok = true; break; } return false; }
            } else if (*p == '"') ok = str();
            else ok = lit("true") || lit("false") || lit("null") || lit("NaN") || num();
            --depth; return ok;
        }
    };
    // Strict UTF-8 (like Python's decoder): no overlongs, no surrogates, nothing above U+10FFFF.
    static bool utf8_ok(const uint8_t* p, uint64_t n) {
        uint64_t i = 0;
        while (i < n) {
            const uint8_t c = p[i];
            if (c < 0x80) { ++i; continue; }
            int k; uint32_t cp;
            if ((c >> 5) == 6) { if (c < 0xC2) return false; k = 1; cp = c & 0x1F; }
            else if ((c >> 4) == 14) { k = 2; cp = c & 0x0F; }
            else if ((c >> 3) == 30) { k = 3; cp = c & 0x07; }
            else return false;
            if (n - i <= uint64_t(k)) return false;
            for (int j = 1; j <= k; ++j) { if ((p[i + j] & 0xC0) != 0x80) return false; cp = (cp << 6) | (p[i + j] & 0x3F); }
            if (k == 2 && (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF))) return false;
            if (k == 3 && (cp < 0x10000 || cp > 0x10FFFF)) return false;
            i += uint64_t(k) + 1;
        }
        return true;
    }
    bool provenance() {
        const uint64_t o = sec_[4][0], n = sec_[4][1];
        const uint8_t* p = base_ + o;
        if (!need(n >= 2 && p[0] == '{' && !std::memchr(p, 0, n), "P01", "provenance card must be a JSON object")) return false;
        if (!need(utf8_ok(p, n), "P01", "provenance card is not valid UTF-8 JSON")) return false;
        J j{p, p + n};
        const bool ok = j.val() && (j.ws(), j.p == j.e);
        if (!need(ok, "P01", "provenance card is not valid UTF-8 JSON")) return false;
        prov_.assign(reinterpret_cast<const char*>(p), n);
        return true;
    }

    bool modality() {
        const uint64_t o = sec_[5][0], n = sec_[5][1];
        if (!need(n == 128, "M01", "modality section must be 128 bytes")) return false;
        for (int i = 0; i < 32; ++i) modal_[i] = rd<uint32_t>(base_ + o + 4 * i);
        for (int i = 16; i < 32; ++i) if (modal_[i]) return fail("M01", "modality reserved words not zero");
        const uint32_t* m = modal_;
        if (modal_mask_ & 2)
            if (!need((m[0] == 1 || m[0] == 3) && m[1] >= 4 && m[1] <= 32 && m[2] >= 1 && m[2] <= 256 && m[3] == m[1] * m[1] * m[0] + 2,
                      "M02", "image slot invalid")) return false;
        if (modal_mask_ & 4)
            if (!need(m[4] >= 8000 && m[4] <= 48000 && m[5] >= 16 && m[5] <= 256 && m[7] >= 1 && m[7] <= m[6] && m[6] <= 4096 &&
                      m[8] >= 1 && m[8] <= 16 && m[9] == m[5] * m[8], "M03", "audio-in slot invalid")) return false;
        if (modal_mask_ & 8) {
            const uint32_t k = m[10];
            if (!need((k == 1 || k == 2) && m[11] >= 8000 && m[11] <= 48000 && m[15] >= 1 && m[15] <= 1000 &&
                      (k != 1 || (m[12] >= 16 && m[12] <= 256)) && (k != 2 || (m[13] >= 1 && m[13] <= 32 && m[14] >= 2 && m[14] <= 65536)),
                      "M04", "audio-out slot invalid")) return false;
        }
        return true;
    }

    bool profile() {
        if (!has_sec_[6]) return true;
        const uint64_t o = sec_[6][0], n = sec_[6][1];
        if (!need(n >= 8, "R01", "profile section too small")) return false;
        const uint8_t* p = base_ + o;
        prof_.present = true; prof_.family = rd<uint32_t>(p); prof_.version = rd<uint32_t>(p + 4); prof_.bytes = n;
        if (!(minor_ >= 1 && (prof_.family == 1 || prof_.family == 2))) return true;    // unknown family: opaque, valid
        if (!need(n == 256 && prof_.version == 1, "R02", "profile family must be 256 bytes, version 1")) return false;
        for (uint64_t i = 120; i < 256; ++i) if (p[i]) return fail("R02", "profile reserved bytes not zero");
        uint32_t u[24]; for (int i = 0; i < 24; ++i) u[i] = rd<uint32_t>(p + 4 * i);
        Profile& P = prof_;
        P.known = true;
        P.n_layers = u[2]; P.dim = u[3]; P.ffn = u[4]; P.vocab = u[5]; P.heads = u[6]; P.kv_heads = u[7]; P.head_dim = u[8];
        P.rot_dim = u[9]; P.nk = u[10]; P.nv = u[11]; P.dk = u[12]; P.dv = u[13]; P.conv_k = u[14]; P.tie = u[15];
        P.norm_plus_one = u[16]; P.angle_f32 = u[17]; P.has_tokenizer = u[18]; P.max_context = u[19]; P.bos_id = u[20];
        P.eos_id = u[21]; P.attn_plain = u[22]; P.pad0 = u[23];
        P.eps = rd<double>(p + 96); P.eps_l2 = rd<double>(p + 104); P.rope_theta = rd<double>(p + 112);
        if (!need(P.pad0 == 0 && P.n_layers == n_layers_ && P.dim == dim_ && P.vocab == vocab_ && P.heads == heads_, "R03",
                  "profile does not match the header")) return false;
        if (!need(P.tie <= 1 && P.norm_plus_one <= 1 && P.angle_f32 <= 1 && P.has_tokenizer <= 1 && P.attn_plain <= 1, "R03",
                  "profile flags must be 0 or 1")) return false;
        return need(tok_.present == bool(P.has_tokenizer), "R03", "has_tokenizer does not match section");
    }

    const uint8_t* base_ = nullptr;
    uint64_t size_ = 0, meta_bytes_ = 0, meta_hash_ = 0, payload_off_ = 0, payload_bytes_ = 0;
    uint32_t minor_ = 0, n_layers_ = 0, dim_ = 0, heads_ = 0, num_experts_ = 0, top_k_ = 0, vocab_ = 0, n_tensors_ = 0;
    uint32_t preset_ = 0, modal_mask_ = 0;
    uint64_t sec_[16][2] = {};
    bool has_sec_[16] = {};
    uint32_t modal_[32] = {};
    std::vector<Tensor> tensors_;
    std::unordered_map<std::string, uint32_t> by_name_;
    std::vector<Layer> layers_;
    std::vector<Special> specials_;
    Tokenizer tok_;
    Profile prof_;
    std::string prov_, err_;
};

}  // namespace kisi
