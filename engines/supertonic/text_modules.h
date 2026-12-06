// bihaba-serve — text encoder & duration predictor Supertonic 3 (CPU, Accelerate) (Created by Boy Barley, Bihaba — Team Pasai Aceh)
//
// Keduanya kecil (9.0M dan 0.86M parameter) dan dipanggil sekali per ucapan atas ±100 token, jadi dijalankan di CPU
// (cblas_sgemm, AMX) — milidetik — sementara GPU dipakai untuk vector estimator dan vocoder. Spesifikasi dari
// graph_text_encoder.txt dan graph_duration_predictor.txt:
//   text encoder: char_embedder (8322 × 256) → 6 × ConvNeXt (k5, dilasi 1 1 2 2 4 4, bantalan edge simetris, FFN 1024)
//     → 4 × lapis encoder VITS (atensi relatif jendela 4: 4 kepala × 64, q / √64, emb_rel_k/v [9, 64] dibagi
//       semua kepala; pasca-LN; FFN 1024 ReLU) → + keluaran ConvNeXt
//     → speech_prompted_text_encoder: a1 = Attn1(x0); x1 = x0 + a1; a2 = Attn2(x1); out = LN(x0 + a2)
//       (2 kepala × 128, kunci = tanh(W_k · style_key konstanta), nilai = W_v · style_ttl, skor / 16)
//   duration predictor: [sentence_token; char_embedder (8322 × 64)] → 6 × ConvNeXt (k5, dilasi 1) → 2 × lapis encoder
//     VITS (2 kepala × 32) → + ConvNeXt → token 0 → proj_out (64 → 64, tanpa bias) → [·, style_dp (128)]
//     → Linear 192 → 128 → PReLU → Linear 128 → 1 → exp = durasi (detik)
// Batch 1: text_mask selalu penuh, jadi semua perkalian mask adalah identitas (diperiksa oleh pemanggil).
#pragma once
#include "vocoder.h"
#include <Accelerate/Accelerate.h>

namespace stcpu {

// Y[M, N] = X[M, K] · Wᵀ (+ b), W [N, K]
inline void lin_t(const float* X, int M, int K, const float* W, int N, const float* b, float* Y) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0f, X, K, W, K, 0.0f, Y, N);
    if (b) for (int i = 0; i < M; ++i) for (int j = 0; j < N; ++j) Y[size_t(i) * N + j] += b[j];
}
// Y[M, N] = X[M, K] · W (+ b), W [K, N] (MatMul ONNX)
inline void lin_n(const float* X, int M, int K, const float* W, int N, const float* b, float* Y) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1.0f, X, K, W, N, 0.0f, Y, N);
    if (b) for (int i = 0; i < M; ++i) for (int j = 0; j < N; ++j) Y[size_t(i) * N + j] += b[j];
}
inline void layernorm(float* x, int M, int C, const float* w, const float* b, float eps) {
    for (int i = 0; i < M; ++i) {
        float* r = x + size_t(i) * C;
        double s = 0; for (int c = 0; c < C; ++c) s += r[c];
        const float mean = float(s / C);
        double q = 0; for (int c = 0; c < C; ++c) { const double d = r[c] - mean; q += d * d; }
        const float inv = 1.0f / std::sqrt(float(q / C) + eps);
        for (int c = 0; c < C; ++c) r[c] = (r[c] - mean) * inv * w[c] + b[c];
    }
}
inline float gelu_erf(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.7071067811865476f)); }
inline void softmax(float* x, int n) {
    float mx = x[0]; for (int i = 1; i < n; ++i) mx = std::max(mx, x[i]);
    double s = 0; for (int i = 0; i < n; ++i) { x[i] = std::exp(x[i] - mx); s += x[i]; }
    const float inv = float(1.0 / s); for (int i = 0; i < n; ++i) x[i] *= inv;
}

struct Loader {
    StSafetensors st; std::string err; std::vector<int64_t> sh;
    bool open(const std::string& p) { if (!st.open_file(p)) { err = st.err; return false; } return true; }
    bool rd(const std::string& k, size_t expect, std::vector<float>& v) {
        if (!st.read_f32(k, v, sh)) { err = st.err; return false; }
        if (expect && v.size() != expect) { err = k + ": ukuran " + std::to_string(v.size()) + " ≠ " + std::to_string(expect); return false; }
        return true;
    }
};

struct Cnx {
    int C = 0, F = 0, K = 5, dil = 1, padL = 2;
    std::vector<float> dw_w, dw_b, ln_w, ln_b, w1, b1, w2, b2, gamma;
    bool load(Loader& ld, const std::string& p, int c, int f, int k, int d) {
        C = c; F = f; K = k; dil = d; padL = (K - 1) * d / 2;   // bantalan edge simetris
        return ld.rd(p + "dwconv.weight", size_t(C) * K, dw_w) && ld.rd(p + "dwconv.bias", C, dw_b) &&
               ld.rd(p + "norm.norm.weight", C, ln_w) && ld.rd(p + "norm.norm.bias", C, ln_b) &&
               ld.rd(p + "pwconv1.weight", size_t(F) * C, w1) && ld.rd(p + "pwconv1.bias", F, b1) &&
               ld.rd(p + "pwconv2.weight", size_t(C) * F, w2) && ld.rd(p + "pwconv2.bias", C, b2) &&
               ld.rd(p + "gamma", C, gamma);
    }
    void run(std::vector<float>& h, int L) const {   // h [L, C], di tempat
        std::vector<float> y(size_t(L) * C), f(size_t(L) * F), z(size_t(L) * C);
        for (int t = 0; t < L; ++t) for (int c = 0; c < C; ++c) {
            float a = dw_b[size_t(c)];
            for (int k = 0; k < K; ++k) {
                const int ts = std::min(std::max(t - padL + k * dil, 0), L - 1);
                a += dw_w[size_t(c) * K + k] * h[size_t(ts) * C + c];
            }
            y[size_t(t) * C + c] = a;
        }
        layernorm(y.data(), L, C, ln_w.data(), ln_b.data(), 1e-6f);
        lin_t(y.data(), L, C, w1.data(), F, b1.data(), f.data());
        for (auto& x : f) x = gelu_erf(x);
        lin_t(f.data(), L, F, w2.data(), C, b2.data(), z.data());
        for (int t = 0; t < L; ++t) for (int c = 0; c < C; ++c) h[size_t(t) * C + c] += gamma[size_t(c)] * z[size_t(t) * C + c];
    }
};

// Lapis encoder VITS: atensi relatif (jendela W) + pasca-LN + FFN ReLU (conv k1)
struct RelLayer {
    int C = 0, H = 0, D = 0, F = 0, W = 4;
    std::vector<float> wq, bq, wk, bk, wv, bv, wo, bo, ek, ev, n1w, n1b, w1, b1, w2, b2, n2w, n2b;
    bool load(Loader& ld, const std::string& p, int l, int c, int h, int f) {
        C = c; H = h; D = c / h; F = f;
        const std::string a = p + "attn_layers." + std::to_string(l) + ".", fl = p + "ffn_layers." + std::to_string(l) + ".";
        const std::string n1 = p + "norm_layers_1." + std::to_string(l) + ".norm.", n2 = p + "norm_layers_2." + std::to_string(l) + ".norm.";
        if (!(ld.rd(a + "conv_q.weight", size_t(C) * C, wq) && ld.rd(a + "conv_q.bias", C, bq) &&
              ld.rd(a + "conv_k.weight", size_t(C) * C, wk) && ld.rd(a + "conv_k.bias", C, bk) &&
              ld.rd(a + "conv_v.weight", size_t(C) * C, wv) && ld.rd(a + "conv_v.bias", C, bv) &&
              ld.rd(a + "conv_o.weight", size_t(C) * C, wo) && ld.rd(a + "conv_o.bias", C, bo) &&
              ld.rd(a + "emb_rel_k", 0, ek) && ld.rd(a + "emb_rel_v", 0, ev) &&
              ld.rd(n1 + "weight", C, n1w) && ld.rd(n1 + "bias", C, n1b) && ld.rd(n2 + "weight", C, n2w) && ld.rd(n2 + "bias", C, n2b) &&
              ld.rd(fl + "conv_1.weight", size_t(F) * C, w1) && ld.rd(fl + "conv_1.bias", F, b1) &&
              ld.rd(fl + "conv_2.weight", size_t(C) * F, w2) && ld.rd(fl + "conv_2.bias", C, b2))) return false;
        if (ek.size() % size_t(D) || ek.size() != ev.size() || (ek.size() / D) % 2 == 0) { ld.err = a + "emb_rel: bentuk tak terduga"; return false; }
        W = int(ek.size() / D) / 2;
        return true;
    }
    void run(std::vector<float>& x, int L) const {   // x [L, C], di tempat
        std::vector<float> q(size_t(L) * C), k(size_t(L) * C), v(size_t(L) * C), o(size_t(L) * C, 0.0f), y(size_t(L) * C);
        lin_t(x.data(), L, C, wq.data(), C, bq.data(), q.data());
        lin_t(x.data(), L, C, wk.data(), C, bk.data(), k.data());
        lin_t(x.data(), L, C, wv.data(), C, bv.data(), v.data());
        const float sc = std::sqrt(float(D));
        for (auto& e : q) e /= sc;
        std::vector<float> s(static_cast<size_t>(L));
        for (int h = 0; h < H; ++h) for (int i = 0; i < L; ++i) {
            const float* qi = q.data() + size_t(i) * C + size_t(h) * D;
            for (int j = 0; j < L; ++j) {
                const float* kj = k.data() + size_t(j) * C + size_t(h) * D;
                float a = 0; for (int d = 0; d < D; ++d) a += qi[d] * kj[d];
                const int r = j - i;
                if (r >= -W && r <= W) { const float* e = ek.data() + size_t(r + W) * D; float b = 0; for (int d = 0; d < D; ++d) b += qi[d] * e[d]; a += b; }
                s[size_t(j)] = a;
            }
            softmax(s.data(), L);
            float* oi = o.data() + size_t(i) * C + size_t(h) * D;
            for (int j = 0; j < L; ++j) {
                const float p = s[size_t(j)];
                const float* vj = v.data() + size_t(j) * C + size_t(h) * D;
                for (int d = 0; d < D; ++d) oi[d] += p * vj[d];
                const int r = j - i;
                if (r >= -W && r <= W) { const float* e = ev.data() + size_t(r + W) * D; for (int d = 0; d < D; ++d) oi[d] += p * e[d]; }
            }
        }
        lin_t(o.data(), L, C, wo.data(), C, bo.data(), y.data());
        for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
        layernorm(x.data(), L, C, n1w.data(), n1b.data(), 1e-6f);
        std::vector<float> f(size_t(L) * F);
        lin_t(x.data(), L, C, w1.data(), F, b1.data(), f.data());
        for (auto& e : f) e = std::max(e, 0.0f);
        lin_t(f.data(), L, F, w2.data(), C, b2.data(), y.data());
        for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
        layernorm(x.data(), L, C, n2w.data(), n2b.data(), 1e-6f);
    }
};

}  // namespace stcpu

struct StTextEncoder {
    static constexpr int C = 256, F = 1024, NS = 50, SH = 2, SD = 128, VOCAB = 8322;
    std::string err;
    std::vector<float> emb;
    std::vector<stcpu::Cnx> cnx;
    std::vector<stcpu::RelLayer> enc;
    struct SAttn { std::vector<float> wq, bq, wk, bk, wv, bv, wo, bo, key; } sa[2];   // key = tanh(W_k · style_key + b) [50, 256]
    std::vector<float> ln_w, ln_b;
    bool load(const std::string& path) {
        stcpu::Loader ld;
        if (!ld.open(path)) { err = ld.err; return false; }
        const std::string P = "tts.ttl.text_encoder.";
        const int dil[6] = {1, 1, 2, 2, 4, 4};   // dari graf
        bool ok = ld.rd(P + "text_embedder.char_embedder.weight", size_t(VOCAB) * C, emb);
        cnx.resize(6); enc.resize(4);
        for (int i = 0; ok && i < 6; ++i) ok = cnx[size_t(i)].load(ld, P + "convnext.convnext." + std::to_string(i) + ".", C, F, 5, dil[i]);
        for (int l = 0; ok && l < 4; ++l) ok = enc[size_t(l)].load(ld, P + "attn_encoder.", l, C, 4, F);
        std::vector<float> skey;
        ok = ok && ld.rd("tts.ttl.style_encoder.style_token_layer.style_key", size_t(NS) * C, skey);
        const std::string S = "tts.ttl.speech_prompted_text_encoder.";
        for (int a = 0; ok && a < 2; ++a) {
            const std::string b = S + "attention" + std::to_string(a + 1) + ".";
            const int base = 3680 + 4 * a;   // onnx::MatMul_3680.. (q, k, v, out_fc), dari graf
            SAttn& s = sa[a];
            ok = ld.rd("onnx::MatMul_" + std::to_string(base), size_t(C) * C, s.wq) && ld.rd(b + "W_query.linear.bias", C, s.bq) &&
                 ld.rd("onnx::MatMul_" + std::to_string(base + 1), size_t(C) * C, s.wk) && ld.rd(b + "W_key.linear.bias", C, s.bk) &&
                 ld.rd("onnx::MatMul_" + std::to_string(base + 2), size_t(C) * C, s.wv) && ld.rd(b + "W_value.linear.bias", C, s.bv) &&
                 ld.rd("onnx::MatMul_" + std::to_string(base + 3), size_t(C) * C, s.wo) && ld.rd(b + "out_fc.linear.bias", C, s.bo);
            if (ok) {
                s.key.assign(size_t(NS) * C, 0.0f);
                stcpu::lin_n(skey.data(), NS, C, s.wk.data(), C, s.bk.data(), s.key.data());
                for (auto& e : s.key) e = std::tanh(e);
            }
        }
        ok = ok && ld.rd(S + "norm.norm.weight", C, ln_w) && ld.rd(S + "norm.norm.bias", C, ln_b);
        if (!ok) err = ld.err;
        return ok;
    }
    // atensi gaya: q dari x [L, C], kunci tetap, nilai = W_v · style [50, C]
    void style_attn(const SAttn& s, const std::vector<float>& x, const std::vector<float>& val, int L, std::vector<float>& out) const {
        std::vector<float> q(size_t(L) * C), o(size_t(L) * C, 0.0f), sc(NS);
        stcpu::lin_n(x.data(), L, C, s.wq.data(), C, s.bq.data(), q.data());
        for (int h = 0; h < SH; ++h) for (int i = 0; i < L; ++i) {
            const float* qi = q.data() + size_t(i) * C + size_t(h) * SD;
            for (int j = 0; j < NS; ++j) {
                const float* kj = s.key.data() + size_t(j) * C + size_t(h) * SD;
                float a = 0; for (int d = 0; d < SD; ++d) a += qi[d] * kj[d];
                sc[size_t(j)] = a / 16.0f;   // √256, dari graf
            }
            stcpu::softmax(sc.data(), NS);
            float* oi = o.data() + size_t(i) * C + size_t(h) * SD;
            for (int j = 0; j < NS; ++j) { const float* vj = val.data() + size_t(j) * C + size_t(h) * SD; for (int d = 0; d < SD; ++d) oi[d] += sc[size_t(j)] * vj[d]; }
        }
        out.assign(size_t(L) * C, 0.0f);
        stcpu::lin_n(o.data(), L, C, s.wo.data(), C, s.bo.data(), out.data());
    }
    // ids [L] (indeks unicode), style_ttl [50, 256] → text_emb [256, L]
    bool run(const std::vector<int>& ids, const std::vector<float>& style, std::vector<float>& out) {
        const int L = int(ids.size());
        if (L <= 0 || int(style.size()) != NS * C) { err = "masukan text encoder tidak sesuai"; return false; }
        std::vector<float> h(size_t(L) * C);
        for (int t = 0; t < L; ++t) {
            if (ids[size_t(t)] < 0 || ids[size_t(t)] >= VOCAB) { err = "id karakter di luar kosakata"; return false; }
            memcpy(h.data() + size_t(t) * C, emb.data() + size_t(ids[size_t(t)]) * C, C * 4);
        }
        for (const auto& c : cnx) c.run(h, L);
        std::vector<float> x = h;
        for (const auto& l : enc) l.run(x, L);
        for (size_t i = 0; i < x.size(); ++i) x[i] += h[i];                 // x0 = encoder + ConvNeXt
        std::vector<float> a1, a2, x1(x.size()), v1(size_t(NS) * C), v2(size_t(NS) * C);
        stcpu::lin_n(style.data(), NS, C, sa[0].wv.data(), C, sa[0].bv.data(), v1.data());
        stcpu::lin_n(style.data(), NS, C, sa[1].wv.data(), C, sa[1].bv.data(), v2.data());
        style_attn(sa[0], x, v1, L, a1);
        for (size_t i = 0; i < x.size(); ++i) x1[i] = x[i] + a1[i];
        style_attn(sa[1], x1, v2, L, a2);
        for (size_t i = 0; i < x.size(); ++i) x1[i] = x[i] + a2[i];         // residu ke x0 (bukan x1), sesuai graf
        stcpu::layernorm(x1.data(), L, C, ln_w.data(), ln_b.data(), 1e-6f);
        out.assign(size_t(C) * L, 0.0f);
        for (int t = 0; t < L; ++t) for (int c = 0; c < C; ++c) out[size_t(c) * L + t] = x1[size_t(t) * C + c];
        return true;
    }
};

struct StDurationPredictor {
    static constexpr int C = 64, F = 256, VOCAB = 8322, SDP = 128, HID = 128;
    std::string err;
    std::vector<float> emb, tok, proj, w0, b0, w1, b1, prelu;
    std::vector<stcpu::Cnx> cnx;
    std::vector<stcpu::RelLayer> enc;
    bool load(const std::string& path) {
        stcpu::Loader ld;
        if (!ld.open(path)) { err = ld.err; return false; }
        const std::string P = "tts.dp.sentence_encoder.";
        bool ok = ld.rd(P + "text_embedder.char_embedder.weight", size_t(VOCAB) * C, emb) && ld.rd(P + "sentence_token", C, tok) &&
                  ld.rd(P + "proj_out.net.weight", size_t(C) * C, proj);
        cnx.resize(6); enc.resize(2);
        for (int i = 0; ok && i < 6; ++i) ok = cnx[size_t(i)].load(ld, P + "convnext.convnext." + std::to_string(i) + ".", C, F, 5, 1);
        for (int l = 0; ok && l < 2; ++l) ok = enc[size_t(l)].load(ld, P + "attn_encoder.", l, C, 2, F);
        ok = ok && ld.rd("tts.dp.predictor.layers.0.weight", size_t(HID) * (C + SDP), w0) && ld.rd("tts.dp.predictor.layers.0.bias", HID, b0) &&
             ld.rd("tts.dp.predictor.layers.1.weight", HID, w1) && ld.rd("tts.dp.predictor.layers.1.bias", 1, b1) &&
             ld.rd("tts.dp.predictor.activation.weight", 1, prelu);
        if (!ok) err = ld.err;
        return ok;
    }
    // ids [L], style_dp [8, 16] → durasi (detik, sebelum dibagi kecepatan)
    bool run(const std::vector<int>& ids, const std::vector<float>& style_dp, float& dur) {
        const int L = int(ids.size()) + 1;
        if (L <= 1 || int(style_dp.size()) != SDP) { err = "masukan duration predictor tidak sesuai"; return false; }
        std::vector<float> h(size_t(L) * C);
        memcpy(h.data(), tok.data(), C * 4);
        for (int t = 1; t < L; ++t) {
            const int id = ids[size_t(t - 1)];
            if (id < 0 || id >= VOCAB) { err = "id karakter di luar kosakata"; return false; }
            memcpy(h.data() + size_t(t) * C, emb.data() + size_t(id) * C, C * 4);
        }
        for (const auto& c : cnx) c.run(h, L);
        std::vector<float> x = h;
        for (const auto& l : enc) l.run(x, L);
        float feat[C + SDP], p[C];
        for (int c = 0; c < C; ++c) p[c] = x[size_t(c)] + h[size_t(c)];   // token 0: encoder + ConvNeXt
        for (int o = 0; o < C; ++o) { float a = 0; for (int i = 0; i < C; ++i) a += proj[size_t(o) * C + i] * p[i]; feat[o] = a; }
        for (int i = 0; i < SDP; ++i) feat[C + i] = style_dp[size_t(i)];
        double y = b1[0];
        for (int o = 0; o < HID; ++o) {
            double a = b0[size_t(o)];
            for (int i = 0; i < C + SDP; ++i) a += double(w0[size_t(o) * (C + SDP) + i]) * feat[i];
            if (a < 0) a *= prelu[0];
            y += double(w1[size_t(o)]) * a;
        }
        dur = float(std::exp(y));
        return true;
    }
};
