// bihaba-mage — Krea 2 text encoder (Qwen3-VL-4B, text part) in fp32 on the CPU. Portable C++ (no Metal): the engine and
// the Linux check (scripts/krea/cek_te32.py) use the same code. Created by Boy Barley (Bihaba — Team Pasai Aceh)
//
// Why not the Metal text encoder: it keeps the residual in fp16, 0.3% away from the fp32 truth, and the 8 sampler steps
// amplify that to 33 dB (2026-12-25; threshold 40). A picture takes 150 s, so about a second on the CPU is free.
// Weights: MLX affine 4 / 8-bit, group 64, dequantized and rounded to bf16 as the official loader does (and as the DiT
// here does), a few rows at a time: no copy of the model is kept.
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif

namespace te32 {

struct Tensor { const void* p = nullptr; std::vector<int> shape; std::string dtype; };      // p == nullptr: not in the file
using Get = std::function<Tensor(const std::string&)>;
struct Cfg { int D = 2560, Hq = 32, Hk = 8, hd = 128, F = 9728, nl = 36; float eps = 1e-6f; double theta = 5e6; };

inline float bf16_round(float v) {                                                          // ties to even
    uint32_t u; std::memcpy(&u, &v, 4);
    u += 0x7FFFu + ((u >> 16) & 1u); u &= 0xFFFF0000u;
    std::memcpy(&v, &u, 4);
    return v;
}
inline float f16_f32(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float a = e == 0 ? std::ldexp(float(m), -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp(float(m + 1024), e - 25);
    return h >> 15 ? -a : a;
}
inline float value(const Tensor& t, size_t i) {
    if (t.dtype == "F32") { float f; std::memcpy(&f, (const char*)t.p + i * 4, 4); return f; }
    uint16_t h; std::memcpy(&h, (const char*)t.p + i * 2, 2);
    if (t.dtype == "F16") return f16_f32(h);
    const uint32_t u = uint32_t(h) << 16; float f; std::memcpy(&f, &u, 4); return f;          // BF16
}
inline bool is_float(const Tensor& t) { return t.dtype == "F32" || t.dtype == "F16" || t.dtype == "BF16"; }

template <class F> void parallel(int n, F f) {                                              // f(i) for i < n, any order
    const int nt = std::max(1, std::min<int>(n, int(std::thread::hardware_concurrency())));
    std::atomic<int> next{0};
    auto work = [&] { for (int i; (i = next.fetch_add(1)) < n;) f(i); };
    std::vector<std::thread> th;
    for (int t = 1; t < nt; ++t) th.emplace_back(work);
    work();
    for (auto& t : th) t.join();
}

// Weight matrix [N][K] of `name`, readable row by row
struct Mat {
    Tensor w, s, b; int N = 0, K = 0, bits = 0;                                             // bits 0: plain float
    std::string load(const Get& get, const std::string& name) {
        w = get(name + ".weight"); s = get(name + ".scales");
        if (!w.p || w.shape.size() != 2) return name + ".weight tidak ada";
        N = w.shape[0];
        if (!s.p) { K = w.shape[1]; return is_float(w) ? "" : name + ": dtype " + w.dtype; }
        b = get(name + ".biases");
        if (!b.p || w.dtype != "U32" || s.shape != b.shape || !is_float(s) || !is_float(b)) return name + ": format kuantisasi tak dikenal";
        K = s.shape[1] * 64; bits = int(int64_t(w.shape[1]) * 32 / K);
        return (bits == 4 || bits == 8) && int64_t(bits) * K == int64_t(w.shape[1]) * 32 ? "" : name + ": bits tidak dikenal";
    }
    void row(int n, float* o) const {
        if (!bits) { for (int k = 0; k < K; ++k) o[k] = bf16_round(value(w, size_t(n) * K + k)); return; }
        const uint8_t* q = (const uint8_t*)w.p + size_t(n) * K * bits / 8;                  // little endian: value j at bit j * bits
        for (int g = 0; g < K / 64; ++g) {
            const float sc = value(s, size_t(n) * (K / 64) + g), bi = value(b, size_t(n) * (K / 64) + g);
            for (int j = g * 64; j < g * 64 + 64; ++j) {
                const int c = bits == 8 ? q[j] : (q[j >> 1] >> ((j & 1) * 4)) & 15;
                const float t = float(c) * sc;                                             // two roundings, like q * s + b in torch
                o[j] = bf16_round(t + bi);
            }
        }
    }
};

inline void gemm(int M, int N, int K, const float* X, const float* W, float* Y, int ldy) {  // Y = X * W^T
#if defined(__APPLE__) || defined(TE32_CBLAS)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0f, X, K, W, K, 0.0f, Y, ldy);
#else
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            float a[16] = {0};
            const float *x = X + size_t(m) * K, *w = W + size_t(n) * K;
            for (int k = 0; k + 16 <= K; k += 16) for (int j = 0; j < 16; ++j) a[j] += x[k + j] * w[k + j];
            float t = 0; for (float v : a) t += v;
            Y[size_t(m) * ldy + n] = t;
        }
#endif
}
inline std::vector<float> mul(const std::vector<float>& X, int M, const Mat& W) {
    std::vector<float> Y(size_t(M) * W.N);
    const int B = 32;
    parallel((W.N + B - 1) / B, [&](int i) {
        thread_local std::vector<float> buf;
        const int n0 = i * B, nb = std::min(B, W.N - n0);
        buf.resize(size_t(B) * W.K);
        for (int r = 0; r < nb; ++r) W.row(n0 + r, buf.data() + size_t(r) * W.K);
        gemm(M, nb, W.K, X.data(), buf.data(), Y.data() + n0, W.N);
    });
    return Y;
}
inline void rms(const float* x, const std::vector<float>& w, float eps, float* o) {
    double s = 0;
    for (size_t i = 0; i < w.size(); ++i) s += double(x[i]) * x[i];
    const float r = float(1.0 / std::sqrt(s / double(w.size()) + double(eps)));
    for (size_t i = 0; i < w.size(); ++i) o[i] = x[i] * r * w[i];
}

// hidden_states[h] (HF numbering: residual after h layers, no final norm) for every h in `sel`, tokens drop.. -> out
// [T - drop][sel][D]. Returns an error text or "".
inline std::string encode(const Get& get, const Cfg& c, const std::vector<int32_t>& ids, const std::vector<int>& sel, int drop,
                          std::vector<float>& out) {
    const int T = int(ids.size()), D = c.D;
    std::string pre = "?";
    for (const char* p : {"language_model.", "model.language_model.", "language_model.model.", "model.", ""})
        if (get(std::string(p) + "embed_tokens.weight").p) { pre = p; break; }
    if (pre == "?") return "text encoder: embed_tokens tidak ditemukan";
    if (drop < 0 || drop >= T || sel.empty() || c.Hq % c.Hk) return "text encoder: argumen salah";
    const int last = *std::max_element(sel.begin(), sel.end());
    if (last > c.nl || *std::min_element(sel.begin(), sel.end()) < 0) return "text encoder: lapis di luar model";
    Mat emb;
    std::string err = emb.load(get, pre + "embed_tokens");
    if (!err.empty()) return err;
    if (emb.K != D) return "text encoder: hidden_size tidak cocok";
    std::vector<float> h(size_t(T) * D);
    for (int t = 0; t < T; ++t) {
        if (ids[t] < 0 || ids[t] >= emb.N) return "text encoder: token di luar vocab";
        emb.row(ids[t], h.data() + size_t(t) * D);
    }
    const int half = c.hd / 2, rep = c.Hq / c.Hk;
    std::vector<float> cs(size_t(T) * half), sn(size_t(T) * half);
    for (int i = 0; i < half; ++i) {
        const float f = float(1.0 / std::pow(c.theta, double(2 * i) / c.hd));               // inv_freq is fp32
        for (int t = 0; t < T; ++t) { const float a = float(t) * f; cs[size_t(t) * half + i] = std::cos(a); sn[size_t(t) * half + i] = std::sin(a); }
    }
    out.assign(size_t(T - drop) * sel.size() * D, 0.0f);
    auto take = [&](int k) {
        for (size_t j = 0; j < sel.size(); ++j)
            if (sel[j] == k) for (int t = drop; t < T; ++t)
                std::memcpy(out.data() + (size_t(t - drop) * sel.size() + j) * D, h.data() + size_t(t) * D, size_t(D) * 4);
    };
    take(0);
    auto vec = [&](const std::string& n, int len, std::vector<float>& v) {
        const Tensor t = get(n + ".weight");
        if (!t.p || t.shape != std::vector<int>{len} || !is_float(t)) return false;
        v.resize(len);
        for (int i = 0; i < len; ++i) v[i] = bf16_round(value(t, i));
        return true;
    };
    std::vector<float> x(h.size()), n1, n2, qn, kn;
    for (int l = 0; l < last; ++l) {
        const std::string p = pre + "layers." + std::to_string(l) + ".", a = p + "self_attn.", m = p + "mlp.";
        Mat wq, wk, wv, wo, mg, mu, md;
        for (const auto& e : {wq.load(get, a + "q_proj"), wk.load(get, a + "k_proj"), wv.load(get, a + "v_proj"), wo.load(get, a + "o_proj"),
                              mg.load(get, m + "gate_proj"), mu.load(get, m + "up_proj"), md.load(get, m + "down_proj")}) if (!e.empty()) return e;
        if (!vec(p + "input_layernorm", D, n1) || !vec(p + "post_attention_layernorm", D, n2) || !vec(a + "q_norm", c.hd, qn) || !vec(a + "k_norm", c.hd, kn))
            return p + "norm tidak ada";
        if (wq.N != c.Hq * c.hd || wk.N != c.Hk * c.hd || wv.N != wk.N || wo.N != D || wo.K != wq.N || wq.K != D || mg.N != md.K || mu.N != mg.N || md.N != D)
            return p + "bentuk tidak cocok";
        for (int t = 0; t < T; ++t) rms(&h[size_t(t) * D], n1, c.eps, &x[size_t(t) * D]);
        std::vector<float> q = mul(x, T, wq), k = mul(x, T, wk), v = mul(x, T, wv), o(q.size());
        auto prep = [&](std::vector<float>& z, int heads, const std::vector<float>& w) {
            parallel(T, [&](int t) {
                std::vector<float> y(c.hd);
                for (int j = 0; j < heads; ++j) {
                    float* r = &z[(size_t(t) * heads + j) * c.hd];
                    rms(r, w, c.eps, y.data());
                    for (int i = 0; i < half; ++i) {
                        const float C = cs[size_t(t) * half + i], S = sn[size_t(t) * half + i];
                        r[i] = y[i] * C - y[i + half] * S; r[i + half] = y[i + half] * C + y[i] * S;
                    }
                }
            });
        };
        prep(q, c.Hq, qn); prep(k, c.Hk, kn);
        const float sc = 1.0f / std::sqrt(float(c.hd));
        parallel(c.Hq, [&](int j) {                                                         // causal attention, one head
            std::vector<float> w(T);
            for (int t = 0; t < T; ++t) {
                const float* Q = &q[(size_t(t) * c.Hq + j) * c.hd];
                float mx = -INFINITY; double z = 0;
                for (int u = 0; u <= t; ++u) {
                    const float* K = &k[(size_t(u) * c.Hk + j / rep) * c.hd];
                    float d = 0; for (int i = 0; i < c.hd; ++i) d += Q[i] * K[i];
                    w[u] = d * sc; mx = std::max(mx, w[u]);
                }
                for (int u = 0; u <= t; ++u) { w[u] = std::exp(w[u] - mx); z += w[u]; }
                float* O = &o[(size_t(t) * c.Hq + j) * c.hd];
                std::fill(O, O + c.hd, 0.0f);
                for (int u = 0; u <= t; ++u) {
                    const float f = float(w[u] / z), *V = &v[(size_t(u) * c.Hk + j / rep) * c.hd];
                    for (int i = 0; i < c.hd; ++i) O[i] += f * V[i];
                }
            }
        });
        std::vector<float> y = mul(o, T, wo);
        for (size_t i = 0; i < h.size(); ++i) h[i] += y[i];
        for (int t = 0; t < T; ++t) rms(&h[size_t(t) * D], n2, c.eps, &x[size_t(t) * D]);
        std::vector<float> g = mul(x, T, mg), u = mul(x, T, mu);
        for (size_t i = 0; i < g.size(); ++i) g[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i];
        y = mul(g, T, md);
        for (size_t i = 0; i < h.size(); ++i) h[i] += y[i];
        take(l + 1);
    }
    for (float f : out) if (!std::isfinite(f)) return "text encoder: hasil bukan bilangan";
    return "";
}

}  // namespace te32
