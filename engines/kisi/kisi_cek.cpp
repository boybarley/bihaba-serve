// SPDX-License-Identifier: Apache-2.0
// kisi_cek: check / dump a KISI0004 file with the bihaba-serve reader (engines/kisi/kisi_reader.h).
//   kisi_cek check FILE   → exit 0 when valid (spec 4.1, minors 0–1), else 1 with "RULE: message" on stderr
//   kisi_cek dump FILE    → the conformance kit's Level-2 JSON (shapes, dtypes, layers, value digests)
#include "kisi_reader.h"
#include <cstdio>
#include <string>

static std::string esc(const std::string& s) {         // JSON string; invalid UTF-8 bytes → U+FFFD
    std::string o = "\"";
    const uint8_t* p = reinterpret_cast<const uint8_t*>(s.data());
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const uint8_t c = p[i];
        if (c < 0x80) {
            if (c == '"') o += "\\\"";
            else if (c == '\\') o += "\\\\";
            else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
            else o += char(c);
            ++i;
            continue;
        }
        const int k = ((c >> 5) == 6 && c >= 0xC2) ? 1 : (c >> 4) == 14 ? 2 : ((c >> 3) == 30 && c <= 0xF4) ? 3 : -1;
        bool ok = k > 0 && n - i > size_t(k);
        for (int j = 1; ok && j <= k; ++j) ok = (p[i + j] & 0xC0) == 0x80;
        if (ok) { o.append(s, i, size_t(k) + 1); i += size_t(k) + 1; }
        else { o += "\xEF\xBF\xBD"; ++i; }
    }
    return o + "\"";
}
static std::string hex64(uint64_t v) { char b[20]; std::snprintf(b, sizeof b, "%016llx", (unsigned long long)v); return b; }
static std::string num(double v) { char b[40]; std::snprintf(b, sizeof b, "%.17g", v); return b; }
static std::string q(const char* s) { return std::string("\"") + s + "\""; }

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: kisi_cek check|dump FILE\n"); return 2; }
    kisi::File f;
    if (!f.open(argv[2])) { std::fprintf(stderr, "%s\n", f.error().c_str()); return 1; }
    if (std::string(argv[1]) == "check") {
        std::printf("ok: KISI0004 minor %u, %zu tensors\n", f.minor(), f.tensors_list().size());
        return 0;
    }
    std::string o = "{";
    o += q("format") + ":" + q("KISI0004");
    o += "," + q("minor") + ":" + std::to_string(f.minor());
    o += "," + q("n_layers") + ":" + std::to_string(f.n_layers());
    o += "," + q("dim") + ":" + std::to_string(f.dim());
    o += "," + q("heads") + ":" + std::to_string(f.heads());
    o += "," + q("num_experts") + ":" + std::to_string(f.num_experts());
    o += "," + q("vocab") + ":" + std::to_string(f.vocab());
    o += "," + q("modal_mask") + ":" + std::to_string(f.modal_mask());
    o += "," + q("meta_hash64") + ":" + q(hex64(f.meta_hash64()).c_str());
    o += "," + q("layers") + ":[";
    for (size_t i = 0; i < f.layer_table().size(); ++i) o += (i ? "," : "") + q(kisi::layer_kind_name(f.layer_table()[i].kind));
    o += "]," + q("tokenizer") + ":";
    const kisi::Tokenizer& t = f.tok();
    if (!t.present) o += "null";
    else {
        static const char* kinds[] = {"byte", "bpe", "unigram"};
        o += "{" + q("kind") + ":" + q(kinds[t.kind]) + "," + q("n_entries") + ":" + std::to_string(t.n_entries) + "," +
             q("byte_fallback") + ":" + (t.byte_fallback ? "true" : "false") + "," + q("teacher") + ":" + esc(t.teacher) + "," +
             q("teacher_hash64") + ":" + q(hex64(t.teacher_hash).c_str()) + "," + q("n_merges") + ":" + std::to_string(t.n_merges) +
             "," + q("entries_fnv1a64") + ":" + q(hex64(t.entries_fnv).c_str()) + "}";
    }
    o += "," + q("special_tokens") + ":[";
    for (size_t i = 0; i < f.specials().size(); ++i) {
        const auto& s = f.specials()[i];
        o += std::string(i ? "," : "") + "{" + q("role") + ":" + q(kisi::role_name(s.role)) + "," + q("id") + ":" +
             std::to_string(s.id) + "," + q("text") + ":" + esc(s.text) + "}";
    }
    static const char* mk[] = {"vis_channels", "vis_patch", "vis_grid_max", "vis_in_dim", "ai_sample_rate", "ai_n_mel", "ai_win",
                               "ai_hop", "ai_frames_per_token", "ai_in_dim", "ao_kind", "ao_sample_rate", "ao_n_mel",
                               "ao_n_codebook", "ao_codebook", "ao_frame_rate"};
    o += "]," + q("modality") + ":{";
    for (int i = 0; i < 16; ++i) o += std::string(i ? "," : "") + q(mk[i]) + ":" + std::to_string(f.modality_fields()[i]);
    o += "}," + q("profile") + ":";
    const kisi::Profile& P = f.prof();
    if (!P.present) o += "null";
    else if (!P.known)
        o += "{" + q("family") + ":" + q(("unknown:" + std::to_string(P.family)).c_str()) + "," + q("version") + ":" +
             std::to_string(P.version) + "," + q("bytes") + ":" + std::to_string(P.bytes) + "}";
    else {
        const uint32_t u[] = {P.version, P.n_layers, P.dim, P.ffn, P.vocab, P.heads, P.kv_heads, P.head_dim, P.rot_dim, P.nk, P.nv,
                              P.dk, P.dv, P.conv_k, P.tie, P.norm_plus_one, P.angle_f32, P.has_tokenizer, P.max_context,
                              P.bos_id, P.eos_id, P.attn_plain, P.pad0};
        static const char* pk[] = {"version", "n_layers", "dim", "ffn", "vocab", "heads", "kv_heads", "head_dim", "rot_dim", "nk", "nv",
                                   "dk", "dv", "conv_k", "tie", "norm_plus_one", "angle_f32", "has_tokenizer", "max_context",
                                   "bos_id", "eos_id", "attn_plain", "pad0"};
        o += "{" + q("family") + ":" + q(P.family == 1 ? "qwen35" : "qwen3");
        for (int i = 0; i < 23; ++i) o += "," + q(pk[i]) + ":" + std::to_string(u[i]);
        o += "," + q("eps") + ":" + num(P.eps) + "," + q("eps_l2") + ":" + num(P.eps_l2) + "," + q("rope_theta") + ":" + num(P.rope_theta) + "}";
    }
    o += "," + q("provenance") + ":" + f.provenance_json() + "," + q("tensors") + ":[";
    std::vector<const kisi::Tensor*> ts;
    for (const auto& x : f.tensors_list()) ts.push_back(&x);
    std::sort(ts.begin(), ts.end(), [](const kisi::Tensor* a, const kisi::Tensor* b) { return a->name < b->name; });
    for (size_t i = 0; i < ts.size(); ++i) {
        const kisi::Tensor& x = *ts[i];
        o += std::string(i ? "," : "") + "{" + q("name") + ":" + esc(x.name) + "," + q("dtype") + ":" + q(kisi::dtype_name(x.dtype)) +
             "," + q("shape") + ":[";
        for (uint32_t k = 0; k < x.ndim; ++k) o += (k ? "," : "") + std::to_string(x.shape[k]);
        o += "]," + q("layer") + ":" + std::to_string(x.layer) + "," + q("raw_fnv1a64") + ":" + q(hex64(kisi::fnv1a64(x.data, x.bytes)).c_str()) +
             "," + q("value_fnv1a64") + ":" + q(hex64(f.value_digest(x)).c_str()) + "}";
    }
    o += "]}";
    std::puts(o.c_str());
    return 0;
}
