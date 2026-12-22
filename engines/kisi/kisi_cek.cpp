// SPDX-License-Identifier: Apache-2.0
// kisi_cek: check / dump a KISI0004 file with the bihaba-serve reader (engines/kisi/kisi_reader.h).
//   kisi_cek check FILE   → exit 0 when valid (spec 4.3, minors 0–3; --spek 4.2 / 4.4), else 1 with "RULE: message" on stderr
//   kisi_cek verify FILE  → check, then hash every tensor's bytes against its SHA-256 (rule D03)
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
static std::string hex(const uint8_t* p, size_t n) { std::string o; char b[3]; for (size_t i = 0; i < n; ++i) { std::snprintf(b, 3, "%02x", p[i]); o += b; } return o; }
static bool zero(const uint8_t* p, size_t n) { for (size_t i = 0; i < n; ++i) if (p[i]) return false; return true; }

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: kisi_cek check|verify|dump FILE [--spek 4.2|4.3|4.4]\n"); return 2; }
    kisi::File f;
    std::string spek = "4.3";                                  // default: a 4.3 reader (minors 0 … 3); 4.4 = draft 2
    for (int i = 3; i + 1 < argc; ++i) if (std::string(argv[i]) == "--spek") spek = argv[i + 1];
    if (spek != "4.2" && spek != "4.3" && spek != "4.4") { std::fprintf(stderr, "--spek must be 4.2, 4.3 or 4.4\n"); return 2; }
    f.set_reader_minor(spek == "4.2" ? 2 : spek == "4.3" ? 3 : 4);
    if (!f.open(argv[2])) { std::fprintf(stderr, "%s\n", f.error().c_str()); return 1; }
    if (std::string(argv[1]) == "check") {
        std::printf("ok: KISI0004 minor %u, %zu tensors\n", f.minor(), f.tensors_list().size());
        return 0;
    }
    if (std::string(argv[1]) == "verify") {
        uint64_t n = 0;
        if (!f.verify_payload(&n)) { std::fprintf(stderr, "%s\n", f.error().c_str()); return 1; }
        std::printf("ok: %zu tensors, %llu bytes verified\n", f.tensors_list().size(), (unsigned long long)n);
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
        o += "{" + q("family") + ":" + q(P.family == 1 ? "qwen35" : P.family == 2 ? "qwen3" : P.family == 3 ? "qwen_moe_hybrid" : "inkling2_loop");
        for (int i = 0; i < 23; ++i) o += "," + q(pk[i]) + ":" + std::to_string(u[i]);
        o += "," + q("eps") + ":" + num(P.eps) + "," + q("eps_l2") + ":" + num(P.eps_l2) + "," + q("rope_theta") + ":" + num(P.rope_theta);
        if (P.family == 3) {
            const kisi::Profile3& X = P.x3;
            const uint32_t v3[] = {X.num_experts, X.top_k, X.moe_ffn, X.shared_ffn, X.norm_topk, X.hc_count, X.hc_lowrank, X.ple_dim,
                                   X.ple_conv_k, X.ngram_size, X.heads_per_ngram, X.ix_heads, X.ix_kv_heads, X.ix_head_dim, X.ix_budget,
                                   X.ix_compress, X.output_gate, X.mrope[0], X.mrope[1], X.mrope[2]};
            static const char* k3[] = {"num_experts", "top_k", "moe_ffn", "shared_ffn", "norm_topk", "hc_count", "hc_lowrank", "ple_dim",
                                       "ple_conv_k", "ngram_size", "heads_per_ngram", "ix_heads", "ix_kv_heads", "ix_head_dim", "ix_budget",
                                       "ix_compress", "output_gate", "mrope0", "mrope1", "mrope2"};
            for (int i = 0; i < 20; ++i) o += "," + q(k3[i]) + ":" + std::to_string(v3[i]);
            o += "," + q("ngram_vocab_base") + ":" + std::to_string(X.ngram_vocab_base) + "," + q("ple_layers") + ":[";
            bool first = true;
            for (uint32_t b = 0; b < f.n_layers(); ++b)
                if ((X.ple_layers[b / 8] >> (b % 8)) & 1) { o += (first ? "" : ",") + std::to_string(b); first = false; }
            o += "]";
        }
        if (P.family == 4) {                                    // 4.4 §3, key names as in kit 5
            const kisi::Profile4& X = P.x4;
            const uint32_t v4[] = {X.num_experts, X.top_k, X.shared_experts, X.window, X.loop_start, X.loop_end, X.loop_passes,
                                   X.loop_gate_rank, X.d_rel, X.rel_extent, X.attn_res_block, X.attn_res_norm, X.vocab_unpadded,
                                   X.log_n_floor, X.flags & 1, (X.flags >> 1) & 1};
            static const char* k4[] = {"num_experts", "top_k", "shared_experts", "window", "loop_start", "loop_end", "loop_passes",
                                       "loop_gate_rank", "d_rel", "rel_extent", "attn_res_block", "attn_res_norm", "vocab_unpadded",
                                       "log_n_floor", "use_gate_bias", "value_norm_no_gamma"};
            for (int i = 0; i < 16; ++i) o += "," + q(k4[i]) + ":" + std::to_string(v4[i]);
            const float f4[] = {X.final_softcap, X.gate_softcap, X.up_softcap, X.route_scale, X.log_alpha, X.qk_clip, X.rel_clip};
            static const char* kf[] = {"final_softcap", "gate_softcap", "up_softcap", "route_scale", "log_alpha", "qk_clip", "rel_clip"};
            for (int i = 0; i < 7; ++i) o += "," + q(kf[i]) + ":" + num(double(f4[i]));
            o += "," + q("local_layers") + ":[";
            bool first = true;
            for (uint32_t b = 0; b < f.n_layers(); ++b) if (X.local(b)) { o += (first ? "" : ",") + std::to_string(b); first = false; }
            o += "]";
        }
        if (P.version >= 2) {                                   // 4.3 §3, key names as in the kit MANIFEST (Level 2)
            auto fl = [](uint32_t bits, float v) { return bits == 0x7FC00000u ? std::string("null") : num(double(v)); };
            static const char* rt[] = {"default", "linear", "yarn"};
            o += "," + q("rope_type") + ":" + q(P.rope_type < 3 ? rt[P.rope_type] : "?") + "," + q("rope_factor") + ":" + num(double(P.rope_factor));
            if (P.rope_type == 2)
                o += "," + q("yarn_beta_fast") + ":" + num(double(P.yarn_beta_fast)) + "," + q("yarn_beta_slow") + ":" + num(double(P.yarn_beta_slow)) +
                     "," + q("yarn_attn_factor") + ":" + num(double(P.yarn_attn_factor)) + "," + q("rope_orig_ctx") + ":" + std::to_string(P.rope_orig_ctx) +
                     "," + q("yarn_truncate") + ":" + std::to_string(P.rope_flags & 1);
            o += "," + q("mrope_section") + ":[" + std::to_string(P.mrope_section[0]) + "," + std::to_string(P.mrope_section[1]) + "," +
                 std::to_string(P.mrope_section[2]) + "]," + q("mrope_interleaved") + ":" + std::to_string(P.mrope_interleaved);
            o += "," + q("eos_ids") + ":[";
            for (uint32_t i = 0; i < P.n_eos; ++i) o += (i ? "," : "") + std::to_string(P.eos_ids[i]);
            static const char* sk[] = {"temperature", "top_p", "min_p", "repetition_penalty", "presence_penalty"};
            o += "]";
            for (int i = 0; i < 5; ++i) o += "," + q(sk[i]) + ":" + fl(P.sampling_bits[i], P.sampling[i]);
            o += "," + q("top_k") + ":" + std::to_string(P.top_k) + "," + q("mtp_layers") + ":" + std::to_string(P.mtp_layers) + "," +
                 q("mtp_dedicated_emb") + ":" + std::to_string(P.mtp_dedicated_emb);
        }
        o += "}";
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
             "," + q("value_fnv1a64") + ":" + q(hex64(f.value_digest(x)).c_str());
        if (f.minor() >= 2) {
            o += "," + q("shard") + ":" + std::to_string(x.shard) + "," + q("sha256") + ":" +
                 (zero(x.sha256, 32) ? std::string("null") : q(hex(x.sha256, 32).c_str()));
            if (x.dtype == kisi::QPACK) {
                o += "," + q("quant") + ":{" + q("mode") + ":" + q(kisi::qmode_name(x.qmode)) + "," + q("bits") + ":" + std::to_string(x.qbits) + "," +
                     q("group") + ":" + std::to_string(x.qgroup) + "," + q("scales") + ":" + esc(f.tensors_list()[x.scales].name) + "," +
                     q("biases") + ":" + (x.biases >= 0 ? esc(f.tensors_list()[x.biases].name) : std::string("null"));
                if (x.qmode == 2)
                    o += "," + q("global_scale") + ":" + (x.gscale >= 0 ? esc(f.tensors_list()[x.gscale].name) : std::string("null"));
                o += "}";
            }
        }
        o += "}";
    }
    o += "]";
    if (f.reader_minor() >= 3) { uint8_t vr[32]; f.value_root(vr); o += "," + q("value_root") + ":" + q(hex(vr, 32).c_str()); }
    if (f.reader_minor() >= 3) {                                      // 4.3 §6: "states" only when the file has state.*
        const auto st = f.states();
        if (!st.empty()) {
            o += "," + q("states") + ":{";
            for (size_t i = 0; i < st.size(); ++i) o += (i ? "," : "") + q(st[i].first.c_str()) + ":" + q(st[i].second.c_str());
            o += "}";
        }
    }
    if (f.minor() >= 2) {
        o += "," + q("hash_alg") + ":" + std::to_string(f.hash_alg()) + "," + q("root") + ":" +
             (f.hash_alg() ? q(hex(f.root_hash(), 32).c_str()) : std::string("null")) + "," + q("signed") + ":" + (f.sig_alg() == 1 ? "true" : "false");
        o += "," + q("shards") + ":[";
        for (size_t i = 0; i < f.shard_list().size(); ++i) o += (i ? "," : "") + esc(f.shard_list()[i].name);
        o += "]," + q("files") + ":{";
        std::vector<const kisi::EmbeddedFile*> fs;
        for (const auto& e : f.embedded_files()) fs.push_back(&e);
        std::sort(fs.begin(), fs.end(), [](const kisi::EmbeddedFile* a, const kisi::EmbeddedFile* b) { return a->name < b->name; });
        for (size_t i = 0; i < fs.size(); ++i)
            o += (i ? "," : "") + esc(fs[i]->name) + ":{" + q("bytes") + ":" + std::to_string(fs[i]->bytes) + "," + q("sha256") + ":" +
                 q(hex(fs[i]->sha256, 32).c_str()) + "}";
        o += "}," + q("selftest") + ":";
        if (!f.has_selftest()) o += "null";
        else {
            const kisi::JVal& st = f.selftest_json();
            auto cnt = [&](const char* k) { const kisi::JVal* v = st.get(k); return std::to_string(v ? v->a.size() : 0); };
            o += "{" + q("tokenize") + ":" + cnt("tokenize") + "," + q("chat") + ":" + cnt("chat") + "," + q("generate") + ":" + cnt("generate") + "}";
        }
        if (f.compat_read())
            o += "," + q("format_minor") + ":" + std::to_string(f.format_minor()) + "," + q("compat_minor") + ":" + std::to_string(f.compat_minor());
    }
    o += "}";
    std::puts(o.c_str());
    return 0;
}
