// SPDX-License-Identifier: Apache-2.0
// KISI0004 reader for bihaba-serve engines: format_minor 0, 1 (spec KISI-FORMAT 4.1) and 2 (spec 4.2, as implemented
// by the bihaba-creator reference reader ref/kisi_ref.py: QPACK, tensor digests and root hash, Ed25519 signature,
// shards, embedded files, self-test), 3 (spec 4.3) and, with set_reader_minor(4), 4 (spec 4.4 draft 2: QPACK nvfp4 /
// mxfp4 / mxfp8 and affine 1-bit, layer kind 7, profile family 4 inkling2_loop; rules Q01, Q03, Q05, L02, L05, R02,
// R06, H07). The default reader stays 4.3 until 4.4 is final.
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
#include <map>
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
constexpr uint32_t MINOR_MAX = 4;       // set_reader_minor(4): spec 4.4 draft 2 (minors 0 … 4)
constexpr uint32_t MINOR_DEFAULT = 3;   // spec 4.3.1 (final, 17 Dec 2026): minors 0 … 3; set_reader_minor(2) reads exactly as a 4.2 reader
constexpr uint32_t NONE32 = 0xFFFFFFFFu;

enum DType : uint32_t { F32 = 0, F16 = 1, BF16 = 2, Q8_0 = 3, Q4_0_QS = 4, Q4_0_SC = 5, I32 = 6, U8 = 7, QPACK = 8 };
inline const char* dtype_name(uint32_t d) {
    static const char* n[] = {"F32", "F16", "BF16", "Q8_0", "Q4_0_QS", "Q4_0_SC", "I32", "U8", "QPACK"};
    return d < 9 ? n[d] : "?";
}
inline bool qbits_ok(uint32_t b) { return b == 2 || b == 3 || b == 4 || b == 5 || b == 6 || b == 8; }
// 4.4 §2: QPACK qmode 1 affine (qbits 1 from minor 4), 2 nvfp4 (E2M1 codes, group 16, E4M3 scale, optional F32 global
// scale), 3 mxfp4 (E2M1, group 32, E8M0), 4 mxfp8 (E4M3 codes, group 32, E8M0)
inline const char* qmode_name(uint32_t m) { static const char* n[] = {"?", "affine", "nvfp4", "mxfp4", "mxfp8"}; return m < 5 ? n[m] : "?"; }
inline double e4m3fn(uint8_t b) {                       // bias 7, no infinity, S.1111.111 NaN
    if ((b & 0x7F) == 0x7F) return std::nan("");
    const double s = (b & 0x80) ? -1.0 : 1.0;
    const int e = (b >> 3) & 15, m = b & 7;
    return s * (e == 0 ? std::ldexp(m / 8.0, -6) : std::ldexp(1.0 + m / 8.0, e - 7));
}
inline double e8m0(uint8_t b) { return b == 0xFF ? std::nan("") : std::ldexp(1.0, int(b) - 127); }
inline double e2m1(uint32_t q) {
    static const double t[16] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0};
    return t[q & 15];
}
inline const char* layer_kind_name(uint32_t k) {
    static const char* n[] = {"?", "kisi3", "delta", "attention", "eq_moe", "qdelta", "qattn", "inkling"};
    return k < 8 ? n[k] : "?";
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
    uint32_t qmode = 0, qbits = 0, qgroup = 0;   // QPACK (qmode 1 affine, 2 nvfp4, 3 mxfp4, 4 mxfp8)
    int32_t scales = -1, biases = -1;    // QPACK companions (index into tensors_list()); affine only for biases
    int32_t gscale = -1;                 // nvfp4: F32 global scale per 2-D matrix (4.4 §2.3), or -1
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
// 4.4 §3: profile family 4 (inkling2_loop), 128-byte extension at offset 128.
struct Profile4 {
    uint32_t num_experts, top_k, shared_experts, window; uint8_t local_layers[32];
    uint32_t loop_start, loop_end, loop_passes, loop_gate_rank, d_rel, rel_extent, attn_res_block, attn_res_norm,
             vocab_unpadded, log_n_floor, flags;
    float final_softcap, gate_softcap, up_softcap, route_scale, log_alpha, qk_clip, rel_clip;
    uint32_t pad2, pad3;
    bool local(uint32_t i) const { return i < 256 && ((local_layers[i / 8] >> (i % 8)) & 1); }
};
struct EmbeddedFile { std::string name; uint64_t offset, bytes; uint8_t sha256[32]; };
struct Profile {
    bool present = false, known = false;
    uint32_t family = 0, version = 0; uint64_t bytes = 0;
    uint32_t n_layers, dim, ffn, vocab, heads, kv_heads, head_dim, rot_dim, nk, nv, dk, dv, conv_k, tie, norm_plus_one,
             angle_f32, has_tokenizer, max_context, bos_id, eos_id, attn_plain, pad0;
    double eps, eps_l2, rope_theta;
    Profile3 x3{};
    Profile4 x4{};
    // version 2 (spec 4.3 §3): one 112-byte block at 120 (families 1, 2) or 256 (family 3)
    uint32_t rope_type = 0, rope_orig_ctx = 0, mrope_section[3] = {0, 0, 0}, mrope_interleaved = 0, n_eos = 0, eos_ids[8] = {0},
             top_k = 0, mtp_layers = 0, mtp_dedicated_emb = 0, rope_flags = 0;
    float rope_factor = 1.0f, yarn_beta_fast = 0, yarn_beta_slow = 0, yarn_attn_factor = 0;
    float sampling[5] = {0, 0, 0, 0, 0};   // temperature, top_p, min_p, repetition_penalty, presence_penalty
    uint32_t sampling_bits[5] = {0, 0, 0, 0, 0};
};

class File {
public:
    ~File() { close(); }
    File() = default;
    File(const File&) = delete;
    File& operator=(const File&) = delete;

    // defer_heavy: the meta hash (H11, accidental damage; not a bounding rule), C02/C03 of embedded files other than
    // config.json, the root hash (D02) and the signature (G02) are NOT checked by open(); the caller MUST call finish() and get true before it uses the model for anything (an
    // engine runs finish() on a thread while it builds GPU buffers and joins before it reports ready). Every other
    // rule, including all bounding rules, is checked by open() as usual.
    uint32_t reader_minor() const { return reader_minor_; }
    void set_reader_minor(uint32_t m) { reader_minor_ = m < MINOR_MAX ? m : MINOR_MAX; }   // 2 = 4.2, 3 = 4.3, 4 = 4.4 draft
    bool open(const std::string& path, bool defer_heavy = false) {
        close();
        path_ = path;
        defer_ = defer_heavy;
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
        return header() && shards() && tensor_ext() && tensors() && layers() && tokenizer() && special() && provenance() &&
               modality() && profile() && check44() && files() && selftest() && root() && signature();
    }
    bool finish() {
        if (!defer_) return true;
        defer_ = false;
        if (deferred_h11_ && !need(fnv1a64(base_ + ALIGN, meta_bytes_) == meta_hash_, "H11", "meta zone hash mismatch")) return false;
        deferred_h11_ = false;
        for (const EmbeddedFile& f : deferred_files_) if (!check_file_body(f)) return false;
        deferred_files_.clear();
        return root() && signature();
    }
    void close() {
        if (base_) munmap(const_cast<uint8_t*>(base_), size_);
        deferred_files_.clear(); defer_ = false; deferred_h11_ = false;
        for (auto& sh : shards_) if (sh.base) munmap(const_cast<uint8_t*>(sh.base), sh.file_size);
        base_ = nullptr; size_ = 0;
        tensors_.clear(); by_name_.clear(); layers_.clear(); specials_.clear(); shards_.clear(); ext_.clear(); files_.clear(); qidx_.clear();
        tok_ = Tokenizer{}; prof_ = Profile{}; prov_.clear(); err_.clear(); selftest_ = JVal{}; has_selftest_ = false;
        hash_alg_ = sig_alg_ = 0; std::memset(root_, 0, 32); std::memset(sig_, 0, 64);
    }

    // Rule D03 (verify mode): every tensor's stored bytes hash to its SHA-256. Reads the whole payload.
    bool verify_payload(uint64_t* hashed = nullptr) {
        if (!need(minor_ >= 2 && hash_alg_ == 1, "D03", "file carries no tensor digests")) return false;
        uint64_t n = 0;
        for (const Tensor& t : tensors_) {
            uint8_t h[32]; sha256(t.data, t.bytes, h);
            if (!need(std::memcmp(h, t.sha256, 32) == 0, "D03", "tensor " + t.name + ": SHA-256 mismatch")) return false;
            n += t.bytes;
        }
        if (hashed) *hashed = n;
        return true;
    }
    // value_root (spec 4.3 §5): identifies the model by its values. SHA-256 of "KISI-VALUE-ROOT-1\0", the profile
    // section, [config.json name + SHA-256 when the profile is older than version 2], then every tensor not named
    // "state.*" in ascending name order: u16 name length, name, u8 dtype-name length, dtype name, u8 qbits, u16 qgroup,
    // i32 layer, u8 ndim, ndim × u64 dims, the tensor's SHA-256 (from tensor_ext when the file has digests).
    void value_root(uint8_t out[32]) const {
        Sha256 h;
        h.update("KISI-VALUE-ROOT-1\0", 18);
        if (has_sec_[6]) h.update(base_ + sec_[6][0], sec_[6][1]);
        // 4.3 §5 (A2): config.json only for a profile of family 1, 2 or 3 with version 1. No profile, or another
        // family (opaque to this reader), adds nothing.
        const bool known_family = prof_.family == 1 || prof_.family == 2 || (prof_.family == 3 && minor_ >= 2);
        if (prof_.present && known_family && prof_.version == 1) {   // family 4 is version 2 only: never config.json
            if (const EmbeddedFile* cf = file("config.json")) {
                uint8_t d[32]; sha256(base_ + cf->offset, cf->bytes, d);
                h.update("config.json\0", 12); h.update(d, 32);
            }
        }
        std::vector<const Tensor*> ts;
        for (const Tensor& t : tensors_) if (t.name.compare(0, 6, "state.") != 0) ts.push_back(&t);
        std::sort(ts.begin(), ts.end(), [](const Tensor* a, const Tensor* b) { return a->name < b->name; });
        for (const Tensor* t : ts) {
            const uint16_t nl = uint16_t(t->name.size());
            h.update(&nl, 2); h.update(t->name.data(), nl);
            const char* dn = dtype_name(t->dtype);
            const uint8_t dl = uint8_t(std::strlen(dn));
            h.update(&dl, 1); h.update(dn, dl);
            const uint8_t qb = uint8_t(t->dtype == QPACK ? t->qbits : 0);
            const uint16_t qg = uint16_t(t->dtype == QPACK ? t->qgroup : 0);
            const int32_t ly = t->layer;
            const uint8_t nd = uint8_t(t->ndim);
            h.update(&qb, 1); h.update(&qg, 2); h.update(&ly, 4);
            if (t->dtype == QPACK && t->qmode != 1) { const uint8_t qm = uint8_t(t->qmode); h.update(&qm, 1); }   // 4.4 §5
            h.update(&nd, 1);
            for (uint32_t k = 0; k < t->ndim; ++k) { const uint64_t dm = t->shape[k]; h.update(&dm, 8); }
            uint8_t ts256[32];
            if (hash_alg_ == 1 && t->has_sha) std::memcpy(ts256, t->sha256, 32);
            else sha256(t->data, t->bytes, ts256);
            h.update(ts256, 32);
        }
        h.final(out);
    }
    // Embedded state (spec 4.3 §6, rules S01 and S02): per state name "ok", "S01" or "S02". These reject the state,
    // never the file. Empty when the file has no "state.*" tensor. Written from the text of §6 and KSESI-003 §3:
    //   S01: name not [a-z0-9_]{1,32}; a part missing or unknown; dtype (delta F32 only), shape or layer (−1) other than the table;
    //        no profile of family 1, 2 or 3; pos != t − 1; t < 2. Layer kinds: 2 delta and 5 qdelta carry delta/konv,
    //        3 attention and 6 qattn carry k/v; any other kind (kisi3, eq_moe) cannot carry state.
    //   S02: the card has no "state" entry for the name, or its "value_root" is not the file's (lowercase hex).
    std::vector<std::pair<std::string, std::string>> states() const {
        std::map<std::string, std::vector<const Tensor*>> by;
        for (const Tensor& t : tensors_) {
            if (t.name.compare(0, 6, "state.") != 0) continue;
            const size_t d = t.name.find('.', 6);
            by[d == std::string::npos ? t.name.substr(6) : t.name.substr(6, d - 6)].push_back(&t);
        }
        std::vector<std::pair<std::string, std::string>> out;
        if (by.empty()) return out;
        uint8_t vr[32]; value_root(vr);
        static const char* hx = "0123456789abcdef";
        std::string vrh; for (int i = 0; i < 32; ++i) { vrh += hx[vr[i] >> 4]; vrh += hx[vr[i] & 15]; }
        JVal card; bool card_ok = false;
        if (!prov_.empty()) { JParser jp(reinterpret_cast<const uint8_t*>(prov_.data()), prov_.size()); card_ok = jp.parse(card) && card.t == JVal::OBJ; }
        const JVal* sobj = card_ok ? card.get("state") : nullptr;
        const bool fam = prof_.present && (prof_.family == 1 || prof_.family == 2 || (prof_.family == 3 && minor_ >= 2) ||
                                           (prof_.family == 4 && minor_ >= 4));   // kind 7 layers carry no state: S01
        for (const auto& kv : by) out.emplace_back(kv.first, state_rule(kv.first, kv.second, fam, sobj, vrh));
        return out;
    }
    struct Shard { std::string name; uint64_t file_size = 0; uint8_t header_sha256[32]; const uint8_t* base = nullptr; };
    uint32_t hash_alg() const { return hash_alg_; }
    uint32_t sig_alg() const { return sig_alg_; }
    const uint8_t* root_hash() const { return root_; }
    const std::vector<Shard>& shard_list() const { return shards_; }
    const std::vector<EmbeddedFile>& embedded_files() const { return files_; }
    const EmbeddedFile* file(const std::string& n) const { for (const auto& f : files_) if (f.name == n) return &f; return nullptr; }
    const uint8_t* file_data(const EmbeddedFile& f) const { return base_ + f.offset; }   // absolute offset
    bool has_selftest() const { return has_selftest_; }
    const JVal& selftest_json() const { return selftest_; }

    const std::string& error() const { return err_; }
    const uint8_t* base() const { return base_; }
    uint64_t size() const { return size_; }
    uint32_t minor() const { return minor_; }                 // the minor the file is read as (compat_minor under spec 4.5)
    uint32_t format_minor() const { return format_minor_; }
    uint32_t compat_minor() const { return compat_minor_; }
    bool compat_read() const { return compat_read_; }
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
        case QPACK: {                                                      // spec 5.6: fl32(fl32(s × q) + b), no FMA
            if (t.qmode >= 2) return values_fp(t, out);
            if (t.scales < 0 || t.biases < 0) return false;
            std::vector<float> sc, bi;
            if (!values(tensors_[t.scales], sc) || !values(tensors_[t.biases], bi)) return false;
            const uint64_t cols = t.cols(), rows = n / cols, rb = cols * t.qbits / 8, gpr = cols / t.qgroup;
            const uint32_t b = t.qbits, mask = (1u << b) - 1;
            for (uint64_t r = 0; r < rows; ++r) {
                const uint8_t* row = p + r * rb;
                for (uint64_t j = 0; j < cols; ++j) {
                    const uint64_t bit = j * b, byte = bit / 8, sh = bit % 8;
                    uint32_t w = row[byte];
                    if (sh + b > 8) w |= uint32_t(row[byte + 1]) << 8;
                    const float q = float((w >> sh) & mask);
                    const uint64_t g = r * gpr + j / t.qgroup;
                    volatile float m = sc[g] * q;                          // separate f32 rounding (no fused multiply-add)
                    out[r * cols + j] = m + bi[g];
                }
            }
            return true;
        }
        }
        return false;
    }
    // 4.4 §2.3 / §2.4: fl32(code × scale) (exact in double, one rounding), then fl32(that × G[matrix]) for nvfp4
    bool values_fp(const Tensor& t, std::vector<float>& out) const {
        if (t.scales < 0) return false;
        const uint64_t n = t.numel(), cols = t.cols(), rows = n / cols, rb = cols * t.qbits / 8, gpr = cols / t.qgroup;
        const uint8_t* p = t.data;
        const uint8_t* sb = tensors_[t.scales].data;
        double tab[256];
        for (int i = 0; i < 256; ++i) tab[i] = t.qmode == 2 ? e4m3fn(uint8_t(i)) : e8m0(uint8_t(i));
        const float* g = t.gscale >= 0 ? reinterpret_cast<const float*>(tensors_[t.gscale].data) : nullptr;
        const uint64_t per = g ? rows / (tensors_[t.gscale].bytes / 4) : 1;   // rows of one 2-D matrix
        for (uint64_t r = 0; r < rows; ++r) {
            const uint8_t* row = p + r * rb;
            float gr = 0; if (g) std::memcpy(&gr, g + r / per, 4);
            for (uint64_t j = 0; j < cols; ++j) {
                const double k = t.qbits == 4 ? e2m1((row[j / 2] >> (4 * (j & 1))) & 15) : e4m3fn(row[j]);
                float v = float(k * tab[sb[r * gpr + j / t.qgroup]]);
                if (g) v = float(double(v) * double(gr));
                out[r * cols + j] = v;
            }
        }
        return true;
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
        format_minor_ = minor_; compat_minor_ = rd<uint32_t>(d + 488); compat_read_ = false;
        if (minor_ > reader_minor_) {                                    // spec 4.5: newer file readable as compat_minor
            if (!need(compat_minor_ >= 2 && compat_minor_ <= reader_minor_, "H04", "format_minor " + std::to_string(minor_) +
                      " is newer than this reader (" + std::to_string(reader_minor_) + ") and compat_minor does not allow it")) return false;
            minor_ = compat_minor_; compat_read_ = true;
        }
        if (!need(file_size == size_, "H05", "file_size does not match the real size")) return false;
        if (!need(n_layers_ >= 1 && n_layers_ <= 256, "H06", "n_layers out of range")) return false;
        if (!need(dim_ >= 32 && dim_ <= 16384 && dim_ % 32 == 0, "H06", "dim invalid")) return false;
        // spec 4.3.4 section 12: read as minor 3, heads need not divide dim (head_dim is in the profile; Qwen3.5-27B has
        // dim 5120 and 24 heads of 256); minor 0 … 2 keep the 4.2 rule
        if (!need(heads_ >= 1 && (dim_ % heads_ == 0 || (reader_minor_ >= 3 && minor_ >= 3)), "H06",
                  "heads does not divide dim")) return false;
        if (!need(num_experts_ <= 1024 && top_k_ <= num_experts_, "H06", "experts/top_k invalid")) return false;
        if (!need(vocab_ >= 1 && vocab_ <= (1u << 20), "H06", "vocab out of range")) return false;
        if (!need(n_tensors_ <= 65536, "H06", "n_tensors too large")) return false;
        if (!need(preset_ <= 3 && modal_mask_ <= 15 && (modal_mask_ & 1), "H06", "preset/modal_mask invalid")) return false;
        if (!need(pad0 == 0 && pad1 == 0, "H07", "header padding not zero")) return false;
        if (minor_ < 2) {
            for (uint64_t i = 376; i < ALIGN; ++i) if (d[i]) return fail("H07", "header reserved bytes not zero");
        } else {                                                         // integrity fields (spec 4.4)
            hash_alg_ = rd<uint32_t>(d + 376); sig_alg_ = rd<uint32_t>(d + 416);
            const uint32_t hflags = rd<uint32_t>(d + 380), spad = rd<uint32_t>(d + 420);
            std::memcpy(root_, d + 384, 32); std::memcpy(sig_, d + 424, 64);
            if (!compat_read_) {                                         // compat read: flags, pad, bytes 492… belong to the newer minor
                bool z = hflags == 0 && spad == 0;
                // minor 0-2: compat_minor (488) is 0; minor 3+ read natively (4.3 §2): compat_minor 0 or 2 … minor − 1, then zeros
                const uint64_t from = minor_ >= 3 ? 492 : 488;
                if (minor_ >= 3) z = z && (compat_minor_ == 0 || (compat_minor_ >= 2 && compat_minor_ < minor_));
                for (uint64_t i = from; z && i < ALIGN; ++i) z = d[i] == 0;
                if (!need(z, "H07", "header reserved bytes not zero (compat_minor must be 0 in a minor 0-2 file, 0 or 2 in minor 3)")) return false;
            }
            if (!need(hash_alg_ <= 1, "D01", "hash_alg unknown")) return false;
            if (!need(hash_alg_ == 1 || all_zero(root_, 32), "D01", "root must be zero when hash_alg is 0")) return false;
            if (!need(sig_alg_ <= 1, "G01", "sig_alg unknown")) return false;
            if (!need(sig_alg_ == 1 || all_zero(sig_, 64), "G01", "signature must be zero when sig_alg is 0")) return false;
            if (!need(sig_alg_ == 0 || hash_alg_ == 1, "G01", "a signature needs hash_alg 1")) return false;
        }
        if (!need(meta_off == ALIGN && meta_bytes_ > 0 && meta_bytes_ <= (256ull << 20) && fits(meta_off, meta_bytes_, size_),
                  "H08", "meta zone outside the file")) return false;
        const uint64_t meta_end = meta_off + meta_bytes_;
        if (!need(payload_off_ % ALIGN == 0 && payload_off_ >= meta_end && fits(payload_off_, payload_bytes_, size_) &&
                  payload_off_ + payload_bytes_ == size_, "H09", "payload zone invalid")) return false;
        const uint32_t used = minor_ == 0 ? 6 : minor_ == 1 ? 7 : 11;
        for (int i = 0; i < 16; ++i) {
            const uint64_t o = rd<uint64_t>(d + 120 + 16 * i), n = rd<uint64_t>(d + 128 + 16 * i);
            sec_[i][0] = sec_[i][1] = 0; has_sec_[i] = false;
            if (uint32_t(i) >= used) {
                if (!compat_read_ && !need(o == 0 && n == 0, "H10", "unused section slot must be zero")) return false;
                continue;
            }
            if ((i == 6 || i == 8 || i == 9 || i == 10) && o == 0 && n == 0) continue;   // optional: profile, files, shards, selftest
            if (!need(o >= meta_off && o % 8 == 0 && fits(o, n, meta_end), "H10", "section outside the meta zone")) return false;
            sec_[i][0] = o; sec_[i][1] = n; has_sec_[i] = true;
        }
        if (defer_) { deferred_h11_ = true; return true; }   // FNV-1a is serial (±30 ms on 26 MB): checked in finish()
        return need(fnv1a64(d + meta_off, meta_bytes_) == meta_hash_, "H11", "meta zone hash mismatch");
    }

    static bool all_zero(const uint8_t* p, size_t n) { for (size_t i = 0; i < n; ++i) if (p[i]) return false; return true; }

    // ---- shards (spec 18) ----
    bool shards() {
        if (!has_sec_[9]) return true;
        const uint64_t o = sec_[9][0], n = sec_[9][1];
        if (!need(n >= 32, "F01", "shard section too small")) return false;
        const uint8_t* h = base_ + o;
        const uint32_t count = rd<uint32_t>(h), pad = rd<uint32_t>(h + 4);
        std::memcpy(set_id_, h + 8, 16);
        if (!need(count >= 1 && count <= 4096 && pad == 0 && all_zero(h + 24, 8), "F01", "shard section header invalid")) return false;
        if (!need(n == 32 + 160ull * count, "F01", "shard section size != 32 + 160 * count")) return false;
        const size_t slash = path_.rfind('/');
        const std::string folder = slash == std::string::npos ? std::string(".") : path_.substr(0, slash);
        for (uint32_t k = 0; k < count; ++k) {
            const uint8_t* r = h + 32 + 160ull * k;
            uint32_t z = 0; while (z < 96 && r[z]) ++z;
            bool ok = z > 0 && z < 96;
            for (uint32_t i = 0; ok && i < z; ++i) ok = r[i] >= 0x21 && r[i] <= 0x7E && r[i] != '/' && r[i] != '\\';
            ok = ok && all_zero(r + z, 96 - z);
            const std::string name(reinterpret_cast<const char*>(r), ok ? z : 0);
            ok = ok && name.size() > 7 && name.compare(name.size() - 7, 7, ".kisi4s") == 0;
            for (const auto& sh : shards_) ok = ok && sh.name != name;
            if (!need(ok, "F01", "shard " + std::to_string(k + 1) + ": name invalid")) return false;
            const uint64_t fsize = rd<uint64_t>(r + 96), poff = rd<uint64_t>(r + 104), pbytes = rd<uint64_t>(r + 112), resv = rd<uint64_t>(r + 120);
            if (!need(poff == ALIGN && fsize >= ALIGN && pbytes == fsize - ALIGN && resv == 0, "F01",
                      "shard " + std::to_string(k + 1) + ": sizes invalid")) return false;
            Shard sh; sh.name = name; sh.file_size = fsize; std::memcpy(sh.header_sha256, r + 128, 32);
            const int fd = ::open((folder + "/" + name).c_str(), O_RDONLY);
            if (!need(fd >= 0, "F02", "shard " + name + " missing or unreadable")) return false;
            struct stat st{};
            const bool st_ok = fstat(fd, &st) == 0;
            if (!st_ok || uint64_t(st.st_size) != fsize) { ::close(fd); return fail("F02", "shard " + name + ": size does not match"); }
            void* m = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
            ::close(fd);
            if (!need(m != MAP_FAILED, "F02", "shard " + name + " missing or unreadable")) return false;
            sh.base = static_cast<const uint8_t*>(m);
            shards_.push_back(sh);
            const uint8_t* b = sh.base;
            uint8_t hs[32]; sha256(b, ALIGN, hs);
            if (!need(std::memcmp(hs, sh.header_sha256, 32) == 0, "F02", "shard " + name + ": header SHA-256 mismatch")) return false;
            const bool hdr = std::memcmp(b, "KISISHD1", 8) == 0 && rd<uint32_t>(b + 8) == 4 && rd<uint32_t>(b + 12) == format_minor_ &&
                             rd<uint32_t>(b + 16) == k + 1 && rd<uint32_t>(b + 20) == count && rd<uint64_t>(b + 24) == fsize &&
                             rd<uint64_t>(b + 32) == ALIGN && rd<uint64_t>(b + 40) == pbytes && std::memcmp(b + 48, set_id_, 16) == 0 &&
                             all_zero(b + 64, ALIGN - 64);
            if (!need(hdr, "F02", "shard " + name + ": header does not match the model")) return false;
        }
        return true;
    }

    // ---- tensor_ext (spec 5.5) ----
    struct Ext { uint32_t shard; uint8_t qmode, qbits; uint16_t qgroup; uint32_t scales, biases; uint8_t sha[32]; };
    bool tensor_ext() {
        if (minor_ < 2) return true;
        const uint64_t o = sec_[7][0], n = sec_[7][1];
        if (!need(n == uint64_t(n_tensors_) * 48, "X01", "tensor_ext size != n_tensors * 48")) return false;
        ext_.resize(n_tensors_);
        for (uint32_t i = 0; i < n_tensors_; ++i) {
            const uint8_t* e = base_ + o + 48ull * i;
            Ext& x = ext_[i];
            x.shard = rd<uint32_t>(e); x.qmode = e[4]; x.qbits = e[5]; x.qgroup = rd<uint16_t>(e + 6);
            x.scales = rd<uint32_t>(e + 8); x.biases = rd<uint32_t>(e + 12); std::memcpy(x.sha, e + 16, 32);
        }
        return true;
    }

    static uint64_t nbytes(uint32_t dt, const uint64_t* shape, uint32_t ndim, uint32_t qbits = 0) {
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
        case QPACK: return ((!qbits_ok(qbits) && qbits != 1) || (cols * qbits) % 32) ? 0 : n * qbits / 8;   // qbits 1: 4.4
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
            if (!need(t.dtype < (minor_ >= 2 ? 9u : 8u) && pad == 0, "T04", "tensor " + t.name + ": unknown dtype or padding")) return false;
            if (!need(t.ndim >= 1 && t.ndim <= 4, "T05", "tensor " + t.name + ": ndim")) return false;
            for (uint32_t k = t.ndim; k < 4; ++k) if (t.shape[k]) return fail("T05", "tensor " + t.name + ": unused dims not zero");
            Ext x{0, 0, 0, 0, NONE32, NONE32, {0}};
            if (!ext_.empty()) x = ext_[i];
            if (t.dtype == QPACK) {
                if (x.qmode == 1) {
                    if (!need((qbits_ok(x.qbits) || (x.qbits == 1 && minor_ >= 4)) && (x.qgroup == 32 || x.qgroup == 64 || x.qgroup == 128), "Q01",
                              "tensor " + t.name + ": affine QPACK needs qbits 2/3/4/5/6/8 (1 from minor 4), qgroup 32/64/128")) return false;
                } else {
                    const bool fx = (x.qmode == 2 && x.qbits == 4 && x.qgroup == 16) || (x.qmode == 3 && x.qbits == 4 && x.qgroup == 32) ||
                                    (x.qmode == 4 && x.qbits == 8 && x.qgroup == 32);
                    if (!need(minor_ >= 4 && fx, "Q01", "tensor " + t.name + ": QPACK qmode " + std::to_string(x.qmode) +
                              " (minor 4: 2 nvfp4 4/16, 3 mxfp4 4/32, 4 mxfp8 8/32)")) return false;
                }
                const uint64_t want = nbytes(t.dtype, t.shape, t.ndim, x.qbits);
                if (!need(t.cols() % x.qgroup == 0 && want != 0 && want == t.bytes, "Q02",
                          "tensor " + t.name + ": cols, bits, group and bytes inconsistent")) return false;
                t.qmode = x.qmode; t.qbits = x.qbits; t.qgroup = x.qgroup;
            } else {
                if (!need(x.qmode == 0 && x.qbits == 0 && x.qgroup == 0 && x.scales == NONE32 && x.biases == NONE32, "Q04",
                          "tensor " + t.name + ": quantisation fields set on a non-QPACK tensor")) return false;
                const uint64_t want = nbytes(t.dtype, t.shape, t.ndim);
                if (!need(want != 0 && want == t.bytes, "T06", "tensor " + t.name + ": bytes do not match dtype/shape")) return false;
            }
            t.shard = x.shard;
            if (x.shard == 0) {
                if (!need(t.offset % TENSOR_ALIGN == 0 && t.offset >= payload_off_ && fits(t.offset, t.bytes, size_), "T07",
                          "tensor " + t.name + " outside the payload zone")) return false;
                t.data = base_ + t.offset;
            } else {
                if (!need(x.shard <= shards_.size(), "F03", "tensor " + t.name + ": shard does not exist")) return false;
                const Shard& sh = shards_[x.shard - 1];
                if (!need(t.offset % TENSOR_ALIGN == 0 && t.offset >= ALIGN && fits(t.offset, t.bytes, sh.file_size), "F03",
                          "tensor " + t.name + " outside the payload of its shard")) return false;
                t.data = sh.base + t.offset;
            }
            if (!need(t.layer >= -1 && t.layer < int32_t(n_layers_), "T08", "tensor " + t.name + ": layer index")) return false;
            t.has_sha = !ext_.empty(); std::memcpy(t.sha256, x.sha, 32);
            qidx_.push_back({x.scales, x.biases});
        }
        for (uint32_t i = 0; i < n_tensors_; ++i) {                          // QPACK companions (spec 5.6)
            Tensor& t = tensors_[i];
            if (t.dtype != QPACK) continue;
            const uint32_t isc = qidx_[i].first, ibi = qidx_[i].second;
            if (t.qmode != 1) {                                              // 4.4: U8 scale bytes, no biases (Q03, Q05)
                uint64_t want[4] = {0, 0, 0, 0};
                for (uint32_t k = 0; k < t.ndim; ++k) want[k] = t.shape[k];
                want[t.ndim - 1] = t.cols() / t.qgroup;
                if (!need(isc < n_tensors_ && isc != i, "Q03", "tensor " + t.name + ": scales index invalid")) return false;
                const Tensor& c = tensors_[isc];
                bool ok = c.dtype == U8 && c.ndim == t.ndim;
                for (uint32_t k = 0; ok && k < t.ndim; ++k) ok = c.shape[k] == want[k];
                if (!need(ok, "Q03", "tensor " + t.name + ": scales must be U8 of the group shape")) return false;
                t.scales = int32_t(isc);
                if (t.qmode == 2 && ibi != NONE32) {
                    if (!need(ibi < n_tensors_ && ibi != i && ibi != isc, "Q05", "tensor " + t.name + ": global scale index invalid")) return false;
                    const Tensor& gc = tensors_[ibi];
                    const uint32_t gd = t.ndim > 2 ? t.ndim - 2 : 1;           // shape[:-2], or [1] for a 2-D matrix
                    ok = gc.dtype == F32 && gc.ndim == gd;
                    for (uint32_t k = 0; ok && k < gd; ++k) ok = gc.shape[k] == (t.ndim > 2 ? t.shape[k] : 1);
                    if (!need(ok, "Q05", "tensor " + t.name + ": global scale must be F32 of shape[:-2] (or [1])")) return false;
                    t.gscale = int32_t(ibi);
                } else if (!need(ibi == NONE32, "Q03", "tensor " + t.name + ": biases must be 0xFFFFFFFF for qmode " +
                                 std::to_string(t.qmode))) return false;
                continue;
            }
            if (!need(isc != ibi, "Q03", "tensor " + t.name + ": scales and biases must be two tensors")) return false;
            uint64_t want[4] = {0, 0, 0, 0};
            for (uint32_t k = 0; k < t.ndim; ++k) want[k] = t.shape[k];
            want[t.ndim - 1] = t.cols() / t.qgroup;
            for (uint32_t idx : {isc, ibi}) {
                if (!need(idx < n_tensors_ && idx != i, "Q03", "tensor " + t.name + ": scales/biases index invalid")) return false;
                const Tensor& c = tensors_[idx];
                bool ok = (c.dtype == F16 || c.dtype == BF16 || c.dtype == F32) && c.ndim == t.ndim;
                for (uint32_t k = 0; ok && k < t.ndim; ++k) ok = c.shape[k] == want[k];
                if (!need(ok, "Q03", "tensor " + t.name + ": scales/biases must be F16/BF16/F32 of the group shape")) return false;
            }
            if (!need(tensors_[isc].dtype == tensors_[ibi].dtype, "Q03", "tensor " + t.name + ": scales and biases must share a dtype")) return false;
            t.scales = int32_t(isc); t.biases = int32_t(ibi);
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

    std::string state_rule(const std::string& nm, const std::vector<const Tensor*>& ts, bool fam, const JVal* sobj,
                           const std::string& vrh) const {
        bool name_ok = !nm.empty() && nm.size() <= 32;
        for (char c : nm) name_ok = name_ok && ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_');
        if (!name_ok || !fam) return "S01";
        const std::string pre = "state." + nm + ".";
        std::map<std::string, const Tensor*> part;
        for (const Tensor* t : ts) {
            if (t->name.size() <= pre.size() || t->name.compare(0, pre.size(), pre) != 0 || t->layer != -1) return "S01";
            part[t->name.substr(pre.size())] = t;
        }
        auto is = [](const Tensor* t, uint32_t dt, std::initializer_list<uint64_t> sh) {
            if (!t || t->dtype != dt || t->ndim != sh.size()) return false;
            uint32_t k = 0; for (uint64_t v : sh) if (t->shape[k++] != v) return false;
            return true;
        };
        auto fdt = [](const Tensor* t) { return t && (t->dtype == F32 || t->dtype == F16 || t->dtype == BF16); };
        const Tensor* ids = part.count("ids") ? part["ids"] : nullptr;
        if (!ids || ids->dtype != I32 || ids->ndim != 1 || ids->shape[0] < 2) return "S01";
        const uint64_t t = ids->shape[0];
        const Tensor* pos = part.count("pos") ? part["pos"] : nullptr;
        if (!is(pos, I32, {1}) || int64_t(rd<int32_t>(pos->data)) != int64_t(t - 1)) return "S01";
        if (!is(part.count("cek_ids") ? part["cek_ids"] : nullptr, I32, {8}) || !is(part.count("cek") ? part["cek"] : nullptr, F32, {8}))
            return "S01";
        const Profile& P = prof_;
        const uint64_t C = 2ull * P.nk * P.dk + uint64_t(P.nv) * P.dv;
        size_t expect = 4;
        for (uint32_t i = 0; i < layers_.size(); ++i) {
            const uint32_t k = layers_[i].kind;
            const std::string L = ".L" + std::to_string(i);
            if (k == 2 || k == 5) {
                const Tensor* d = part.count("delta" + L) ? part["delta" + L] : nullptr;
                const Tensor* c = part.count("konv" + L) ? part["konv" + L] : nullptr;
                if (!is(d, F32, {P.nv, P.dk, P.dv}) || !fdt(c) || !is(c, c->dtype, {C, uint64_t(P.conv_k) - 1}))   // delta F32 only (§6 item 18)
                    return "S01";
            } else if (k == 3 || k == 6) {
                const Tensor* kk = part.count("k" + L) ? part["k" + L] : nullptr;
                const Tensor* vv = part.count("v" + L) ? part["v" + L] : nullptr;
                if (!fdt(kk) || !is(kk, kk->dtype, {t - 1, P.kv_heads, P.head_dim}) ||
                    !fdt(vv) || !is(vv, vv->dtype, {t - 1, P.kv_heads, P.head_dim})) return "S01";
            } else return "S01";
            expect += 2;
        }
        if (part.size() != expect) return "S01";                          // an unknown or extra part
        const JVal* e = sobj && sobj->t == JVal::OBJ ? sobj->get(nm.c_str()) : nullptr;
        const JVal* r = e && e->t == JVal::OBJ ? e->get("value_root") : nullptr;
        if (!r || r->t != JVal::STR || r->s != vrh) return "S02";
        return "ok";
    }

    bool layers() {
        const uint64_t o = sec_[1][0], n = sec_[1][1];
        if (!need(n == uint64_t(n_layers_) * 48, "L01", "layer section size != n_layers * 48")) return false;
        const uint32_t kmax = minor_ == 0 ? 4 : minor_ >= 4 ? 7 : 6;   // 4.4: kind 7 inkling (only with family 4, L05)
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
        const bool ent_ok = minor_ < 2 ? tok_.n_entries == vocab_ : (tok_.n_entries >= 1 && tok_.n_entries <= vocab_);
        if (!need(tok_.kind <= 2 && ent_ok && tok_.byte_fallback <= 1 && nul, "K02", "tokenizer header invalid")) return false;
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
    // ---- strict JSON for files read as minor 3 (spec 4.3 §4, J01 … J03) ----
    // J01 part 1 (raw scan, works on malformed text too): BOM, UTF-8, NaN / Infinity, numbers overflowing to ±inf,
    // unpaired surrogate escapes. Returns false and sets the error.
    bool strict_raw(const uint8_t* p, uint64_t n) {
        if (!need(!(n >= 3 && p[0] == 0xEF && p[1] == 0xBB && p[2] == 0xBF), "J01", "JSON starts with a byte order mark")) return false;
        if (!need(utf8_ok(p, n), "J01", "JSON is not valid UTF-8")) return false;
        auto hexv = [&](uint64_t i, uint32_t& v) {
            if (i + 4 > n) return false;
            v = 0;
            for (int k = 0; k < 4; ++k) {
                const uint8_t c = p[i + k]; v <<= 4;
                if (c >= '0' && c <= '9') v |= c - '0'; else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
                else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10; else return false;
            }
            return true;
        };
        bool in_str = false;
        for (uint64_t i = 0; i < n; ++i) {
            const uint8_t c = p[i];
            if (in_str) {
                if (c == '"') { in_str = false; continue; }
                if (c != '\\' || i + 1 >= n) continue;
                const uint8_t e = p[++i];
                if (e != 'u') continue;
                uint32_t v;
                if (!hexv(i + 1, v)) continue;                        // syntax error: left to P01 / V01
                i += 4;
                if (v >= 0xDC00 && v <= 0xDFFF) return fail("J01", "unpaired surrogate escape in JSON string");
                if (v >= 0xD800 && v <= 0xDBFF) {
                    uint32_t w;
                    const bool pair = i + 6 < n && p[i + 1] == '\\' && p[i + 2] == 'u' && hexv(i + 3, w) && w >= 0xDC00 && w <= 0xDFFF;
                    if (!pair) return fail("J01", "unpaired surrogate escape in JSON string");
                    i += 6;
                }
                continue;
            }
            if (c == '"') { in_str = true; continue; }
            if (c == 'N' && n - i >= 3 && std::memcmp(p + i, "NaN", 3) == 0) return fail("J01", "NaN in JSON");
            if (c == 'I' && n - i >= 8 && std::memcmp(p + i, "Infinity", 8) == 0) return fail("J01", "Infinity in JSON");
            if (c == '-' || (c >= '0' && c <= '9')) {
                uint64_t j = i;
                while (j < n && (p[j] == '-' || p[j] == '+' || p[j] == '.' || p[j] == 'e' || p[j] == 'E' || (p[j] >= '0' && p[j] <= '9'))) ++j;
                if (c == '-' && j == i + 1) continue;                  // "-Infinity" is caught at 'I'
                const std::string num(reinterpret_cast<const char*>(p + i), j - i);
                const double v = std::strtod(num.c_str(), nullptr);
                if (!need(std::isfinite(v), "J01", "JSON number overflows to infinity")) return false;
                i = j - 1;
            }
        }
        return true;
    }
    // J01 part 2 (duplicate keys, compared after unescaping) and J02 (null) on the parsed tree.
    bool strict_tree(const JVal& v) {
        if (v.t == JVal::NUL) return fail("J02", "null in JSON");
        if (v.t == JVal::OBJ) {
            for (size_t i = 0; i < v.o.size(); ++i)
                for (size_t k = 0; k < i; ++k)
                    if (v.o[k].first == v.o[i].first) return fail("J01", "repeated key \"" + v.o[i].first + "\" in a JSON object");
            for (const auto& kv : v.o) if (!strict_tree(kv.second)) return false;
        } else if (v.t == JVal::ARR) {
            for (const JVal& x : v.a) if (!strict_tree(x)) return false;
        }
        return true;
    }
    bool strict_dups_first(const JVal& v) {                             // J01 (all duplicates) before J02 (any null)
        if (v.t == JVal::OBJ) {
            for (size_t i = 0; i < v.o.size(); ++i)
                for (size_t k = 0; k < i; ++k)
                    if (v.o[k].first == v.o[i].first) return fail("J01", "repeated key \"" + v.o[i].first + "\" in a JSON object");
            for (const auto& kv : v.o) if (!strict_dups_first(kv.second)) return false;
        } else if (v.t == JVal::ARR) {
            for (const JVal& x : v.a) if (!strict_dups_first(x)) return false;
        }
        return true;
    }
    bool strict_ints(const JVal& st) {                                   // J03: self-test integer fields
        auto is_int = [](const JVal* x) { return x && x->t == JVal::INT; };
        auto int_list = [&](const JVal* x) {
            if (!x || x->t != JVal::ARR) return true;                    // wrong container: V01 later
            for (const JVal& e : x->a) if (e.t != JVal::INT) return false;
            return true;
        };
        if (st.t != JVal::OBJ) return true;
        const JVal* ver = st.get("version");
        if (ver && !is_int(ver)) return fail("J03", "self-test version is not a JSON integer");
        if (const JVal* tk = st.get("tokenize"); tk && tk->t == JVal::ARR)
            for (const JVal& c : tk->a) if (c.t == JVal::OBJ && !int_list(c.get("ids"))) return fail("J03", "self-test ids are not JSON integers");
        if (const JVal* ge = st.get("generate"); ge && ge->t == JVal::ARR)
            for (const JVal& c : ge->a) {
                if (c.t != JVal::OBJ) continue;
                if (!int_list(c.get("input_ids")) || !int_list(c.get("greedy_ids"))) return fail("J03", "self-test ids are not JSON integers");
                if (const JVal* top = c.get("top"); top && top->t == JVal::ARR)
                    for (const JVal& step : top->a) if (step.t == JVal::ARR)
                        for (const JVal& pr : step.a)
                            if (pr.t == JVal::ARR && !pr.a.empty() && pr.a[0].t != JVal::INT) return fail("J03", "self-test top ids are not JSON integers");
            }
        return true;
    }

    bool provenance() {
        const uint64_t o = sec_[4][0], n = sec_[4][1];
        const uint8_t* p = base_ + o;
        if (minor_ >= 3 && !strict_raw(p, n)) return false;                // 4.3 §4: J01 before P01's other checks
        if (!need(n >= 2 && p[0] == '{' && !std::memchr(p, 0, n), "P01", "provenance card must be a JSON object")) return false;
        if (!need(utf8_ok(p, n), "P01", "provenance card is not valid UTF-8 JSON")) return false;
        J j{p, p + n};
        const bool ok = j.val() && (j.ws(), j.p == j.e);
        if (!need(ok, "P01", "provenance card is not valid UTF-8 JSON")) return false;
        prov_.assign(reinterpret_cast<const char*>(p), n);
        JVal card;
        JParser jp(p, n);
        if (!need(jp.parse(card) && card.t == JVal::OBJ, "P01", "provenance card must be a JSON object")) return false;
        if (minor_ >= 3 && !(strict_dups_first(card) && strict_tree(card))) return false;   // J01 duplicates, J02 null
        signing_ = false;
        if (minor_ >= 2) {                                                   // P02 (spec 9)
            const JVal* lic = card.get("license");
            if (!need(lic && lic->is_nonempty_str(), "P02", "provenance needs a non-empty license (SPDX expression)")) return false;
            const JVal* cr = card.get("creator");
            if (!need(!cr || cr->is_nonempty_str(), "P02", "creator must be a non-empty string")) return false;
            const JVal* data = card.get("data");
            bool dok = !data || data->t == JVal::ARR;
            if (data && dok)
                for (const JVal& x : data->a) {
                    const JVal *nm = x.t == JVal::OBJ ? x.get("name") : nullptr, *li = x.t == JVal::OBJ ? x.get("license") : nullptr;
                    dok = dok && nm && nm->is_nonempty_str() && li && li->is_nonempty_str();
                }
            if (!need(dok, "P02", "data must be a list of {name, license}")) return false;
            const JVal* sg = card.get("signing");
            if (sg && sg->t != JVal::NUL) {                                  // JSON null counts as absent (Python: None)
                signing_ = true;
                const JVal* alg = sg->t == JVal::OBJ ? sg->get("alg") : nullptr;
                const JVal* sgn = sg->t == JVal::OBJ ? sg->get("signer") : nullptr;
                const JVal* pk = sg->t == JVal::OBJ ? sg->get("public_key") : nullptr;
                bool ok2 = sg->t == JVal::OBJ && alg && alg->t == JVal::STR && alg->s == "ed25519" && sgn && sgn->is_nonempty_str();
                if (pk) ok2 = ok2 && pk->t == JVal::STR && pk->s.size() == 64 &&
                              std::all_of(pk->s.begin(), pk->s.end(), [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
                else ok2 = false;                                            // default "" has length 0
                if (!need(ok2, "P02", "signing must be {alg: ed25519, public_key: 64 lowercase hex, signer}")) return false;
                for (int i = 0; i < 32; ++i) pubkey_[i] = uint8_t(std::stoi(pk->s.substr(2 * i, 2), nullptr, 16));
            }
        }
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
        const bool f3 = minor_ >= 2 && prof_.family == 3, f4 = minor_ >= 4 && prof_.family == 4;
        if (!(minor_ >= 1 && (prof_.family == 1 || prof_.family == 2 || f3 || f4))) return true;   // unknown family: opaque, valid
        const bool v2 = prof_.version == 2;                                  // 4.3 §3: version 2 only in minor 3; 4.4: family 4 version 2 only
        if (!need(n == (f3 || f4 ? 512u : 256u) && (f4 ? v2 : (prof_.version == 1 || (v2 && minor_ >= 3))), "R02",
                  "profile family has the wrong size or version")) return false;
        const uint64_t blk = f3 || f4 ? 256 : 120;                           // version 2 common block
        // 4.3 §1 (R02): a version 2 profile never with compat_minor 2 (a 4.2 reader would open it and get RoPE / EOS wrong)
        if (!need(!v2 || compat_minor_ != 2, "R02", "profile version 2 requires compat_minor 0")) return false;
        if (f4) {                                                            // used: 0-120, 128-256, 256-368
            if (!need(all_zero(p + 120, 8) && all_zero(p + blk + 112, 512 - blk - 112), "R02", "profile reserved bytes not zero")) return false;
        } else if (f3) {
            bool z = all_zero(p + 120, 8) && all_zero(p + 252, 4);
            z = z && (v2 ? all_zero(p + blk + 112, 512 - blk - 112) : all_zero(p + 256, 256));
            if (!need(z, "R02", "profile reserved bytes not zero")) return false;
        } else if (!need(v2 ? all_zero(p + blk + 112, 256 - blk - 112) : all_zero(p + 120, 136), "R02", "profile reserved bytes not zero")) return false;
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
        if (!need(tok_.present == bool(P.has_tokenizer), "R03", "has_tokenizer does not match section")) return false;
        if (f4) return profile4(p + 128) && profile_v2(p + blk) &&
                       need(P.mtp_layers == 0, "R06", "family 4: mtp_layers must be 0 in 4.4");
        if (!f3) return !v2 || profile_v2(p + blk);
        const uint8_t* e = p + 128;
        Profile3& X = P.x3;
        uint32_t* f[] = {&X.num_experts, &X.top_k, &X.moe_ffn, &X.shared_ffn, &X.norm_topk, &X.hc_count, &X.hc_lowrank, &X.ple_dim,
                         &X.ple_conv_k, &X.ngram_size, &X.heads_per_ngram, &X.ix_heads, &X.ix_kv_heads, &X.ix_head_dim, &X.ix_budget,
                         &X.ix_compress};
        for (int i = 0; i < 16; ++i) *f[i] = rd<uint32_t>(e + 4 * i);
        X.ngram_vocab_base = rd<uint64_t>(e + 64); X.output_gate = rd<uint32_t>(e + 72); X.pad1 = rd<uint32_t>(e + 76);
        std::memcpy(X.ple_layers, e + 80, 32);
        for (int i = 0; i < 3; ++i) X.mrope[i] = rd<uint32_t>(e + 112 + 4 * i);
        bool high = false;                                                   // a ple_layers bit at or above n_layers
        for (uint32_t b = n_layers_; b < 256; ++b) high = high || ((X.ple_layers[b / 8] >> (b % 8)) & 1);
        return need(X.num_experts == num_experts_ && X.top_k == top_k_ && X.top_k >= 1 && X.top_k <= X.num_experts && X.moe_ffn >= 1 &&
                    X.norm_topk <= 1 && X.output_gate <= 1 && X.pad1 == 0 && !high &&
                    (X.ix_heads == 0 || (X.ix_compress >= 1 && X.ix_head_dim >= 1)), "R04", "family 3 MoE/extension fields invalid") &&
               (!v2 || profile_v2(p + blk));
    }

    // ---- 4.4 §3: profile family 4 (inkling2_loop), rule R06 ----
    bool profile4(const uint8_t* e) {
        Profile& P = prof_;
        Profile4& X = P.x4;
        X.num_experts = rd<uint32_t>(e); X.top_k = rd<uint32_t>(e + 4); X.shared_experts = rd<uint32_t>(e + 8); X.window = rd<uint32_t>(e + 12);
        std::memcpy(X.local_layers, e + 16, 32);
        uint32_t* u[] = {&X.loop_start, &X.loop_end, &X.loop_passes, &X.loop_gate_rank, &X.d_rel, &X.rel_extent, &X.attn_res_block,
                         &X.attn_res_norm, &X.vocab_unpadded, &X.log_n_floor, &X.flags};
        for (int i = 0; i < 11; ++i) *u[i] = rd<uint32_t>(e + 48 + 4 * i);
        float* f[] = {&X.final_softcap, &X.gate_softcap, &X.up_softcap, &X.route_scale, &X.log_alpha, &X.qk_clip, &X.rel_clip};
        for (int i = 0; i < 7; ++i) *f[i] = rd<float>(e + 92 + 4 * i);
        X.pad2 = rd<uint32_t>(e + 120); X.pad3 = rd<uint32_t>(e + 124);
        if (!need(P.rot_dim == 0 && P.nk == 0 && P.nv == 0 && P.dk == 0 && P.dv == 0 && P.tie == 0 && P.norm_plus_one == 0 &&
                  P.angle_f32 == 0 && P.attn_plain == 0 && P.rope_theta == 0 && P.eps_l2 == 0 && P.ffn >= 1,
                  "R06", "family 4: rot_dim, nk, nv, dk, dv, tie, norm_plus_one, angle_f32, attn_plain, rope_theta, eps_l2 must be 0, ffn >= 1"))
            return false;
        if (!need(X.num_experts == num_experts_ && X.top_k == top_k_ && X.top_k >= 1 && X.top_k <= X.num_experts && X.shared_experts == 0,
                  "R06", "family 4: experts / top_k / shared_experts invalid")) return false;
        if (!need(X.loop_start < X.loop_end && X.loop_end <= n_layers_ && X.loop_passes >= 1 && (X.loop_passes == 1 || X.loop_gate_rank >= 1),
                  "R06", "family 4: loop fields invalid")) return false;
        bool high = false, any = false;
        for (uint32_t b = 0; b < 256; ++b) { const bool on = X.local(b); any = any || on; high = high || (on && b >= n_layers_); }
        if (!need(!high && (!any || X.window >= 1), "R06", "family 4: local_layers / window invalid")) return false;
        for (uint32_t i = 0; i < layers_.size(); ++i)
            if (!need(layers_[i].window == (X.local(i) ? X.window : 0), "R06", "family 4: layer " + std::to_string(i) + " window")) return false;
        if (!need(X.d_rel >= 1 && X.rel_extent >= 1 && X.attn_res_block >= 1 && X.attn_res_norm <= 1 && X.vocab_unpadded >= 1 &&
                  X.vocab_unpadded <= vocab_ && (X.flags & ~3u) == 0 && X.pad2 == 0 && X.pad3 == 0, "R06",
                  "family 4: d_rel, rel_extent, attn_res, vocab_unpadded, flags or pads invalid")) return false;
        bool fin = true;
        for (float* v : f) fin = fin && std::isfinite(*v) && *v > 0.0f;
        return need(fin, "R06", "family 4: f32 fields must be finite and > 0");
    }

    // ---- 4.4: global scales finite and > 0 (Q05), kind 7 exactly with family 4 (L05), compat_minor 0 when a minor 4
    // addition is used (H07) ----
    bool check44() {
        bool uses = false;
        for (const Tensor& t : tensors_) {
            if (t.dtype == QPACK && (t.qmode != 1 || t.qbits == 1)) uses = true;
            if (t.gscale < 0) continue;
            const Tensor& g = tensors_[t.gscale];
            for (uint64_t i = 0; i < g.bytes / 4; ++i) {
                const float v = rd<float>(g.data + 4 * i);
                if (!need(std::isfinite(v) && v > 0.0f, "Q05", "tensor " + t.name + ": global scales must be finite and > 0")) return false;
            }
        }
        bool k7 = false, all7 = !layers_.empty();
        for (const Layer& l : layers_) { k7 = k7 || l.kind == 7; all7 = all7 && l.kind == 7; }
        const bool fam4 = prof_.present && prof_.known && prof_.family == 4;
        if (!need(k7 == fam4 && (!fam4 || all7), "L05", "layer kind 7 exactly with profile family 4, and then for every layer")) return false;
        if (minor_ >= 4 && !compat_read_ && (uses || fam4 || k7))
            return need(compat_minor_ == 0, "H07", "a file that uses a minor 4 addition must have compat_minor 0");
        return true;
    }

    // ---- profile version 2 (spec 4.3 §3), rule R05 ----
    static uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
    bool profile_v2(const uint8_t* b) {
        Profile& P = prof_;
        P.rope_type = rd<uint32_t>(b); P.rope_factor = rd<float>(b + 4); P.yarn_beta_fast = rd<float>(b + 8);
        P.yarn_beta_slow = rd<float>(b + 12); P.yarn_attn_factor = rd<float>(b + 16); P.rope_orig_ctx = rd<uint32_t>(b + 20);
        for (int i = 0; i < 3; ++i) P.mrope_section[i] = rd<uint32_t>(b + 24 + 4 * i);
        P.mrope_interleaved = rd<uint32_t>(b + 36); P.n_eos = rd<uint32_t>(b + 40);
        for (int i = 0; i < 8; ++i) P.eos_ids[i] = rd<uint32_t>(b + 44 + 4 * i);
        for (int i = 0; i < 5; ++i) { P.sampling[i] = rd<float>(b + 76 + 4 * i); P.sampling_bits[i] = rd<uint32_t>(b + 76 + 4 * i); }
        P.top_k = rd<uint32_t>(b + 96); P.mtp_layers = rd<uint32_t>(b + 100); P.mtp_dedicated_emb = rd<uint32_t>(b + 104);
        P.rope_flags = rd<uint32_t>(b + 108);
        // R05.1 RoPE
        const bool yarn_zero = fbits(P.yarn_beta_fast) == 0 && fbits(P.yarn_beta_slow) == 0 && fbits(P.yarn_attn_factor) == 0 &&
                               P.rope_orig_ctx == 0;
        auto pos = [](float f) { return std::isfinite(f) && f > 0.0f; };
        bool ok;
        if (P.rope_type == 0) ok = fbits(P.rope_factor) == fbits(1.0f) && yarn_zero && P.rope_flags == 0;
        else if (P.rope_type == 1) ok = pos(P.rope_factor) && yarn_zero && P.rope_flags == 0;
        else if (P.rope_type == 2) ok = pos(P.rope_factor) && pos(P.yarn_beta_fast) && pos(P.yarn_beta_slow) && pos(P.yarn_attn_factor) &&
                                        P.rope_orig_ctx > 0 && (P.rope_flags & ~1u) == 0;
        else ok = false;
        if (!need(ok, "R05", "profile v2: RoPE fields invalid (R05.1)")) return false;
        // R05.2 mrope
        const uint32_t ms = P.mrope_section[0] + P.mrope_section[1] + P.mrope_section[2];
        const bool none = P.mrope_section[0] == 0 && P.mrope_section[1] == 0 && P.mrope_section[2] == 0;
        ok = none ? P.mrope_interleaved == 0 : (2 * uint64_t(ms) == P.rot_dim && P.mrope_interleaved <= 1);
        if (ok && P.family == 3) for (int i = 0; i < 3; ++i) ok = ok && P.mrope_section[i] == P.x3.mrope[i];
        if (!need(ok, "R05", "profile v2: mrope fields invalid (R05.2)")) return false;
        // R05.3 EOS
        ok = P.n_eos <= 8;
        for (uint32_t i = 0; ok && i < 8; ++i) {
            if (i < P.n_eos) { ok = P.eos_ids[i] < vocab_; for (uint32_t j = 0; ok && j < i; ++j) ok = P.eos_ids[j] != P.eos_ids[i]; }
            else ok = P.eos_ids[i] == 0;
        }
        ok = ok && (P.n_eos >= 1 ? P.eos_ids[0] == P.eos_id : P.eos_id == NONE32);
        if (!need(ok, "R05", "profile v2: EOS list invalid (R05.3)")) return false;
        // R05.4 sampling: unset = exactly 0x7FC00000; set values finite and in range
        ok = P.top_k <= vocab_;
        for (int i = 0; ok && i < 5; ++i) {
            if (P.sampling_bits[i] == 0x7FC00000u) continue;
            const float v = P.sampling[i];
            ok = std::isfinite(v);
            if (ok && i == 0) ok = v >= 0.0f;
            if (ok && i == 1) ok = v > 0.0f && v <= 1.0f;
            if (ok && i == 2) ok = v >= 0.0f && v <= 1.0f;
            if (ok && i == 3) ok = v > 0.0f;
        }
        if (!need(ok, "R05", "profile v2: sampling defaults invalid (R05.4)")) return false;
        // R05.5 MTP layer indices
        ok = P.mtp_layers <= 256 && P.mtp_dedicated_emb <= 1 && (P.mtp_layers > 0 || P.mtp_dedicated_emb == 0);
        std::vector<bool> seen(P.mtp_layers <= 256 ? P.mtp_layers : 0, false);
        for (const Tensor& t : tensors_) {
            if (!ok) break;
            const std::string& nm = t.name;
            if (nm.compare(0, 4, "mtp.") != 0) continue;
            if (P.mtp_layers == 0) { ok = false; break; }                  // no mtp.* tensor at all
            if (nm.compare(0, 11, "mtp.layers.") != 0) continue;
            size_t i = 11, j = i;
            while (j < nm.size() && nm[j] >= '0' && nm[j] <= '9') ++j;
            const size_t nd = j - i;
            ok = nd >= 1 && nd <= 9 && !(nd > 1 && nm[i] == '0') && j < nm.size() && nm[j] == '.';
            if (!ok) break;
            const uint64_t idx = std::stoull(nm.substr(i, nd));
            ok = idx < P.mtp_layers;
            if (ok) seen[idx] = true;
        }
        for (size_t k = 0; ok && k < seen.size(); ++k) ok = seen[k];
        return need(ok, "R05", "profile v2: MTP fields or layer indices invalid (R05.5)");
    }

    // ---- embedded files (spec 17) ----
    bool files() {
        if (!has_sec_[8]) return true;
        const uint64_t o = sec_[8][0], n = sec_[8][1];
        if (!need(n >= 8, "C01", "files section too small")) return false;
        const uint32_t count = rd<uint32_t>(base_ + o), pad = rd<uint32_t>(base_ + o + 4);
        if (!need(count >= 1 && count <= 1024 && pad == 0 && n >= 8 + 144ull * count, "C01", "files section header invalid")) return false;
        std::vector<std::pair<uint64_t, uint64_t>> ranges;
        for (uint32_t k = 0; k < count; ++k) {
            const uint8_t* r = base_ + o + 8 + 144ull * k;
            uint32_t z = 0; while (z < 96 && r[z]) ++z;
            bool ok = z > 0 && z < 96;
            for (uint32_t i = 0; ok && i < z; ++i) ok = r[i] >= 0x21 && r[i] <= 0x7E && r[i] != '\\';
            ok = ok && all_zero(r + z, 96 - z);
            const std::string name(reinterpret_cast<const char*>(r), ok ? z : 0);
            if (ok) {                                                       // '/'-separated parts: none empty, '.' or '..'
                size_t a = 0;
                for (;;) {
                    const size_t b = name.find('/', a);
                    const std::string part = name.substr(a, b == std::string::npos ? std::string::npos : b - a);
                    ok = ok && !part.empty() && part != "." && part != "..";
                    if (b == std::string::npos) break;
                    a = b + 1;
                }
            }
            for (const auto& f : files_) ok = ok && f.name != name;
            if (!need(ok, "C01", "file " + std::to_string(k) + ": name invalid")) return false;
            const uint64_t off = rd<uint64_t>(r + 96), nb = rd<uint64_t>(r + 104);
            if (!need(off >= 8 + 144ull * count && off % 8 == 0 && fits(off, nb, n), "C01", "file " + name + " outside the section")) return false;
            ranges.push_back({off, off + nb});
            EmbeddedFile ef{name, o + off, nb, {0}};
            std::memcpy(ef.sha256, r + 112, 32);
            if (defer_ && name != "config.json") deferred_files_.push_back(ef);   // config.json: needed at load, checked now
            else if (!check_file_body(ef)) return false;
            files_.push_back(ef);
        }
        std::sort(ranges.begin(), ranges.end());
        for (size_t i = 1; i < ranges.size(); ++i)
            if (!need(ranges[i - 1].second <= ranges[i].first, "C01", "embedded files overlap")) return false;
        return true;
    }

    bool check_file_body(const EmbeddedFile& ef) {                     // C02 (SHA-256) and C03 (JSON / UTF-8)
        const std::string& name = ef.name;
        const uint8_t* body = base_ + ef.offset;
        const uint64_t nb = ef.bytes;
        uint8_t h[32]; sha256(body, nb, h);
        if (!need(std::memcmp(h, ef.sha256, 32) == 0, "C02", "file " + name + ": SHA-256 mismatch")) return false;
        const size_t sl = name.rfind('/');
        const std::string bn = sl == std::string::npos ? name : name.substr(sl + 1);
        if (bn == "config.json" || bn == "generation_config.json" || bn == "tokenizer.json" || bn == "tokenizer_config.json") {
            // validasi tanpa membangun pohon (tokenizer.json bisa > 10 MB): sama dengan json.loads + isinstance(dict)
            J j{body, body + nb};
            j.ws();
            const bool obj = j.p < j.e && *j.p == '{' && j.val() && (j.ws(), j.p == j.e);
            if (!need(utf8_ok(body, nb) && obj, "C03", "file " + name + " must be a UTF-8 JSON object")) return false;
        } else if (name.size() >= 6 && name.compare(name.size() - 6, 6, ".jinja") == 0) {
            if (!need(utf8_ok(body, nb), "C03", "file " + name + " must be UTF-8")) return false;
        }
        return true;
    }

    // ---- self-test (spec 19), same type rules as Python json + isinstance ----
    static bool is_id_list(const JVal* x) {
        if (!x || x->t != JVal::ARR) return false;
        for (const JVal& v : x->a) if (v.t != JVal::INT) return false;
        return true;
    }
    static bool is_num(const JVal* x) { return x && x->is_num_finite(); }
    bool selftest() {
        if (!has_sec_[10]) return true;
        const uint8_t* p = base_ + sec_[10][0];
        const uint64_t n = sec_[10][1];
        JVal st; JParser jp(p, n);
        if (minor_ >= 3 && !strict_raw(p, n)) return false;
        if (!need(utf8_ok(p, n) && jp.parse(st), "V01", "selftest is not UTF-8 JSON")) return false;
        if (minor_ >= 3 && !(strict_dups_first(st) && strict_tree(st) && strict_ints(st))) return false;
        const JVal* ver = st.t == JVal::OBJ ? st.get("version") : nullptr;
        const bool v1 = ver && ((ver->t == JVal::INT && !ver->i_big && ver->i == 1) || (ver->t == JVal::FLT && ver->f == 1.0) ||
                                (ver->t == JVal::BOOL && ver->b));          // Python: 1 == 1.0 == True
        if (!need(v1, "V01", "selftest must be an object with version 1")) return false;
        static const JVal empty_arr = [] { JVal a; a.t = JVal::ARR; return a; }();
        const JVal* tk = st.get("tokenize"); if (!tk) tk = &empty_arr;
        const JVal* ch = st.get("chat"); if (!ch) ch = &empty_arr;
        const JVal* ge = st.get("generate"); if (!ge) ge = &empty_arr;
        bool ok = tk->t == JVal::ARR;
        for (size_t i = 0; ok && i < tk->a.size(); ++i) {
            const JVal& c = tk->a[i];
            ok = c.t == JVal::OBJ && c.get("text") && c.get("text")->t == JVal::STR && is_id_list(c.get("ids"));
        }
        if (!need(ok, "V01", "tokenize cases must be {text, ids}")) return false;
        ok = ch->t == JVal::ARR;
        for (size_t i = 0; ok && i < ch->a.size(); ++i) {
            const JVal& c = ch->a[i];
            const JVal* ms = c.t == JVal::OBJ ? c.get("messages") : nullptr;
            ok = ms && ms->t == JVal::ARR;
            for (size_t j = 0; ok && j < ms->a.size(); ++j) {
                const JVal& m = ms->a[j];
                ok = m.t == JVal::OBJ && m.get("role") && m.get("role")->t == JVal::STR && m.get("content") && m.get("content")->t == JVal::STR;
            }
            const JVal* agp = ok ? c.get("add_generation_prompt") : nullptr;
            ok = ok && (!agp || agp->t == JVal::BOOL) && c.get("text") && c.get("text")->t == JVal::STR;
        }
        if (!need(ok, "V01", "chat cases must be {messages, add_generation_prompt, text}")) return false;
        if (!need(ge->t == JVal::ARR, "V01", "generate must be a list")) return false;
        for (const JVal& c : ge->a) {
            const JVal* in = c.t == JVal::OBJ ? c.get("input_ids") : nullptr;
            const JVal* gr = in ? c.get("greedy_ids") : nullptr;
            const JVal* top = in ? c.get("top") : nullptr;
            const JVal* mm = in ? c.get("min_margin") : nullptr;
            const JVal* at = in ? c.get("atol") : nullptr;
            const bool cok = is_id_list(in) && !in->a.empty() && is_id_list(gr) && top && top->t == JVal::ARR && is_num(mm) && is_num(at) &&
                             mm->num() >= 0 && at->num() >= 0;
            if (!need(cok, "V01", "generate cases must be {input_ids, greedy_ids, top, min_margin, atol}")) return false;
            if (!need(top->a.size() == gr->a.size(), "V02", "one top list per generated token")) return false;
            for (size_t k = 0; k < top->a.size(); ++k) {
                const JVal& step = top->a[k];
                bool sok = step.t == JVal::ARR && step.a.size() >= 2;
                for (size_t j = 0; sok && j < step.a.size(); ++j) {
                    const JVal& e = step.a[j];
                    sok = e.t == JVal::ARR && e.a.size() == 2 && e.a[0].t == JVal::INT && e.a[1].is_num_finite();
                }
                if (!need(sok, "V02", "top lists must hold at least two [id, logit] pairs")) return false;
                bool sorted = true;
                for (size_t j = 1; j < step.a.size(); ++j) sorted = sorted && step.a[j - 1].a[1].num() >= step.a[j].a[1].num();
                const JVal &t0 = step.a[0].a[0], &g = gr->a[k];
                const bool same = !t0.i_big && !g.i_big && t0.i == g.i;
                if (!need(sorted && same, "V02", "top lists must be sorted and start with the greedy token")) return false;
            }
        }
        auto in_vocab = [&](const JVal& v) { return !v.i_big && v.i >= 0 && v.i < int64_t(vocab_); };
        ok = true;
        for (const JVal& c : tk->a) for (const JVal& v : c.get("ids")->a) ok = ok && in_vocab(v);
        for (const JVal& c : ge->a) {
            for (const JVal& v : c.get("input_ids")->a) ok = ok && in_vocab(v);
            for (const JVal& v : c.get("greedy_ids")->a) ok = ok && in_vocab(v);
            for (const JVal& step : c.get("top")->a) for (const JVal& e : step.a) ok = ok && in_vocab(e.a[0]);
        }
        if (!need(ok, "V02", "selftest token id outside the vocab")) return false;
        selftest_ = std::move(st); has_selftest_ = true;
        return true;
    }

    // ---- root hash and signature (spec 15) ----
    void compute_root(uint8_t out[32]) const {
        Sha256 h;
        uint8_t hdr[ALIGN];
        std::memcpy(hdr, base_, ALIGN);
        std::memset(hdr + 384, 0, 104);
        h.update(hdr, ALIGN);
        h.update(base_ + ALIGN, meta_bytes_);
        h.final(out);
    }
    bool root() {
        if (minor_ < 2 || defer_) return true;
        if (hash_alg_ == 1) {
            for (const Tensor& t : tensors_) if (!need(!all_zero(t.sha256, 32), "D01", "hash_alg 1 needs a SHA-256 for every tensor")) return false;
            uint8_t r[32]; compute_root(r);
            return need(std::memcmp(r, root_, 32) == 0, "D02", "root hash mismatch");
        }
        for (const Tensor& t : tensors_) if (!need(all_zero(t.sha256, 32), "D01", "tensor digests present but hash_alg is 0")) return false;
        return true;
    }
    bool signature() {
        if (minor_ < 2 || defer_) return true;
        if (!need((sig_alg_ == 1) == signing_, "G01", "sig_alg and provenance.signing must agree")) return false;
        if (sig_alg_ != 1) return true;
        uint8_t msg[48];
        std::memcpy(msg, "KISI0004 root v1", 16); std::memcpy(msg + 16, root_, 32);
        return need(ed25519_verify(pubkey_, msg, 48, sig_), "G02", "Ed25519 signature does not verify");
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
    std::string prov_, err_, path_;
    uint32_t hash_alg_ = 0, sig_alg_ = 0, format_minor_ = 0, compat_minor_ = 0, reader_minor_ = MINOR_DEFAULT;
    bool compat_read_ = false;
    uint8_t root_[32] = {0}, sig_[64] = {0}, set_id_[16] = {0}, pubkey_[32] = {0};
    bool signing_ = false, has_selftest_ = false, defer_ = false, deferred_h11_ = false;
    std::vector<EmbeddedFile> deferred_files_;
    std::vector<Shard> shards_;
    std::vector<Ext> ext_;
    std::vector<std::pair<uint32_t, uint32_t>> qidx_;
    std::vector<EmbeddedFile> files_;
    JVal selftest_;
};

}  // namespace kisi
