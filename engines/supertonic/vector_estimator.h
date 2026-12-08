// bihaba-serve — vector estimator Supertonic 3 (flow matching, 64M) di Metal (Created by Boy Barley, Bihaba — Team Pasai Aceh)
//
// Spesifikasi dibaca dari graph_vector_estimator.txt (1004 node, 64.01M parameter). Satu panggilan = satu langkah Euler:
//   out = (x + (1/total) · (C3 · v_cond − C4 · v_uncond)) · m          (CFG di dalam graf; C3, C4 dari bobot)
// Dua cabang (batch 2): cond (teks, gaya: kunci = konstanta "Expand", nilai = style_ttl) dan uncond (token khusus).
// v = proj_out(f(proj_in(x))) · m, dengan f per grup g = 0..3 (blok 6g .. 6g+5), lalu last_convnext (4 × ConvNeXt):
//   6g   : 4 × ConvNeXt (dwconv k5, dilasi 1 2 4 8, bantalan edge dari graf), LayerNorm eps 1e-6, GELU erf, gamma
//   6g+1 : + Linear(64 → 512)(t_emb), t_emb = MLP(sin|cos(t · C2 · C3[32])) 64 → 256 (Mish) → 64
//   6g+2 : 1 × ConvNeXt dilasi 1
//   6g+3 : atensi silang ke teks: q 512 dari h, k/v 512 dari text_emb (256), kepala dari graf (head_shape),
//          RoPE setengah-putar dengan sudut (posisi / panjang) · theta, skor / C51 → softmax → out_fc → +residu → LN
//   6g+4 : 1 × ConvNeXt dilasi 1
//   6g+5 : atensi ke 50 token gaya: q 256 (2 kepala × 128), k = tanh(W_k · kunci), v = W_v · nilai → out_fc 256 → 512
//          → +residu → LN
// Semua blok mengalikan dengan mask laten m per baris. Tata letak [baris, kanal]; baris = cabang · L + t.
// Per ucapan (sekali untuk semua langkah, CPU/Accelerate): K/V teks (+RoPE) dan K/V gaya kedua cabang.
// Per langkah (GPU): sisanya. GEMM float32 (st_gemm_f32) — jalur presisi dulu; jalur half menyusul bila perlu.
#pragma once
#include "vocoder.h"
#include <Accelerate/Accelerate.h>
#include <map>

struct StVectorEstimator {
    static constexpr int LD = 144, C = 512, F = 2048, TD = 256, NS = 50, KDW = 5, TE = 64, TH = 256;
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    std::string err;
    double load_ms = 0.0;
    id<MTLComputePipelineState> pso_gf = nil, pso_gfs = nil, pso_dwln = nil, pso_resg = nil, pso_row = nil, pso_rope = nil, pso_attn = nil, pso_ln = nil;

    struct Cnx { id<MTLBuffer> dw_w, dw_b, ln_w, ln_b, pw1_w, pw1_b, pw2_w, pw2_b, gamma; int dil, padL; };
    struct TxtAttn { id<MTLBuffer> wq, bq, wo, bo, ln_w, ln_b; std::vector<float> wk, bk, wv, bv; };    // wk/wv [in, out] (CPU)
    struct StyAttn { id<MTLBuffer> wq, bq, wo, bo, ln_w, ln_b; std::vector<float> wk, bk, wv, bv; };
    std::vector<Cnx> cnx;                 // urutan eksekusi: per grup 4 + 1 + 1, lalu 4 (last_convnext)
    TxtAttn ta[4];
    StyAttn sa[4];
    std::vector<float> tl_w[4], tl_b[4];  // Linear t_emb → 512, [64, 512] (in, out)
    std::vector<float> te_w0, te_b0, te_w2, te_b2, te_c3;   // MLP waktu (Gemm transB: [out, in])
    float te_c2 = 1.0f, c51 = 1.0f, cfg_c3 = 1.0f, cfg_c4 = 0.0f;
    std::vector<float> theta, incr, tok_text, tok_skey, tok_sval, skey_cond;
    int H = 0, D = 0, half = 0, sH = 2, sD = 128;
    id<MTLBuffer> w_pi = nil, w_po = nil;

    // keadaan per ucapan
    int L = 0, Lt = 0;
    std::vector<float> mask;              // [L]
    id<MTLBuffer> b_tk[4] = {}, b_tv[4] = {}, b_sk[4] = {}, b_sv[4] = {}, b_m = nil, b_cs = nil, b_sn = nil;

    id<MTLBuffer> fbuf(size_t n) { return [dev newBufferWithLength:std::max<size_t>(n * 4, 16) options:MTLResourceStorageModeShared]; }
    id<MTLBuffer> f32_buf(const std::vector<float>& v) {
        id<MTLBuffer> b = fbuf(v.size());
        if (!v.empty()) memcpy([b contents], v.data(), v.size() * 4);
        return b;
    }
    static std::vector<float> transpose(const std::vector<float>& w, int rows, int cols) {   // [rows, cols] → [cols, rows]
        std::vector<float> o(w.size());
        for (int r = 0; r < rows; ++r) for (int c = 0; c < cols; ++c) o[size_t(c) * rows + r] = w[size_t(r) * cols + c];
        return o;
    }
    // C[M, N] = A[M, K] · W[K, N] (+ b)   (CPU, Accelerate)
    static void mm(const float* A, int M, int K, const float* W, int N, const float* b, float* Cm) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1.0f, A, K, W, N, 0.0f, Cm, N);
        if (b) for (int i = 0; i < M; ++i) for (int j = 0; j < N; ++j) Cm[size_t(i) * N + j] += b[j];
    }

    bool load(const std::string& weights_path, id<MTLDevice> d) {
        auto t0 = std::chrono::high_resolution_clock::now();
        dev = d; queue = [dev newCommandQueue];
        @autoreleasepool {
            const std::string ss = st_find_shader("supertonic_kernels.metal");
            if (ss.empty()) { err = "supertonic_kernels.metal tidak ditemukan (BIHABA_SHADER_DIR)"; return false; }
            NSError* e = nil;
            NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:ss.c_str()] encoding:NSUTF8StringEncoding error:nil];
            MTLCompileOptions* opt = [MTLCompileOptions new];
            opt.preprocessorMacros = @{@"ST_ACT": @"float"};
            id<MTLLibrary> lib = src ? [dev newLibraryWithSource:src options:opt error:&e] : nil;
            if (!lib) { err = "kompilasi " + ss + " gagal: " + (e ? [[e localizedDescription] UTF8String] : "berkas tidak terbaca"); return false; }
            auto mk = [&](NSString* n) -> id<MTLComputePipelineState> {
                id<MTLFunction> f = [lib newFunctionWithName:n];
                return f ? [dev newComputePipelineStateWithFunction:f error:nil] : nil;
            };
            pso_gf = mk(@"st_gemm_f32"); pso_gfs = mk(@"st_gemm_f32_sg"); pso_dwln = mk(@"st_dwconv_ln"); pso_resg = mk(@"st_res_gamma"); pso_row = mk(@"st_row_add_mask");
            pso_rope = mk(@"st_rope"); pso_attn = mk(@"st_attn"); pso_ln = mk(@"st_add_ln");
            if (const char* g = getenv("BIHABA_ST_GEMM")) if (!strcmp(g, "naive")) pso_gfs = nil;   // banding A/B
            if (!pso_gf || !pso_dwln || !pso_resg || !pso_row || !pso_rope || !pso_attn || !pso_ln) { err = "PSO kernel vector estimator gagal"; return false; }

            StSafetensors st;
            if (!st.open_file(weights_path)) { err = st.err; return false; }
            std::vector<float> v; std::vector<int64_t> sh;
            auto rd = [&](const std::string& k, size_t expect) -> bool {
                if (!st.read_f32(k, v, sh)) { err = st.err; return false; }
                if (expect && v.size() != expect) { err = k + ": ukuran " + std::to_string(v.size()) + " ≠ " + std::to_string(expect); return false; }
                return true;
            };
            const std::string P = "vector_estimator.tts.ttl.vector_field.", G = "/vector_estimator/vector_field/";
            // bantalan dwconv per dilasi (ONNX Pad: [b0, b1, b2, e0, e1, e2] → kiri b2, kanan e2)
            int padL_of[4] = {0, 0, 0, 0};
            for (int i = 0; i < 4; ++i) {
                if (!rd(G + "main_blocks.0/convnext." + std::to_string(i) + "/dwconv/Cast_output_0", 6)) return false;
                const int dil = 1 << i, l = int(v[2]), r = int(v[5]);
                if (l < 0 || r < 0 || l + r != (KDW - 1) * dil) { err = "bantalan dwconv tak terduga"; return false; }
                padL_of[i] = l;
            }
            auto load_cnx = [&](const std::string& b, int dil_idx) -> bool {
                Cnx k; k.dil = 1 << dil_idx; k.padL = padL_of[dil_idx];
                if (!rd(b + "gamma", C)) return false; k.gamma = f32_buf(v);
                if (!rd(b + "dwconv.weight", size_t(C) * KDW)) return false; k.dw_w = f32_buf(v);
                if (!rd(b + "dwconv.bias", C)) return false; k.dw_b = f32_buf(v);
                if (!rd(b + "norm.norm.weight", C)) return false; k.ln_w = f32_buf(v);
                if (!rd(b + "norm.norm.bias", C)) return false; k.ln_b = f32_buf(v);
                if (!rd(b + "pwconv1.weight", size_t(F) * C)) return false; k.pw1_w = f32_buf(v);
                if (!rd(b + "pwconv1.bias", F)) return false; k.pw1_b = f32_buf(v);
                if (!rd(b + "pwconv2.weight", size_t(C) * F)) return false; k.pw2_w = f32_buf(v);
                if (!rd(b + "pwconv2.bias", C)) return false; k.pw2_b = f32_buf(v);
                cnx.push_back(k);
                return true;
            };
            // bobot MatMul tanpa nama (onnx::MatMul_*), dipetakan dari graf: dasar grup + offset
            const int mm_base[4] = {3384, 3429, 3474, 3519};
            auto mmname = [&](int g, int off) { return "onnx::MatMul_" + std::to_string(mm_base[g] + off); };
            for (int g = 0; g < 4; ++g) {
                const std::string mb = P + "main_blocks.";
                for (int i = 0; i < 4; ++i) if (!load_cnx(mb + std::to_string(6 * g) + ".convnext." + std::to_string(i) + ".", i)) return false;
                if (!load_cnx(mb + std::to_string(6 * g + 2) + ".convnext.0.", 0)) return false;
                if (!load_cnx(mb + std::to_string(6 * g + 4) + ".convnext.0.", 0)) return false;
                if (!rd(mmname(g, 0), size_t(TE) * C)) return false; tl_w[g] = v;
                if (!rd(mb + std::to_string(6 * g + 1) + ".linear.linear.bias", C)) return false; tl_b[g] = v;
                {   TxtAttn& a = ta[g];
                    const std::string b = mb + std::to_string(6 * g + 3) + ".";
                    if (!rd(mmname(g, 6), size_t(C) * C)) return false; a.wq = f32_buf(transpose(v, C, C));
                    if (!rd(b + "attn.W_query.linear.bias", C)) return false; a.bq = f32_buf(v);
                    if (!rd(mmname(g, 7), size_t(TD) * C)) return false; a.wk = v;
                    if (!rd(b + "attn.W_key.linear.bias", C)) return false; a.bk = v;
                    if (!rd(mmname(g, 8), size_t(TD) * C)) return false; a.wv = v;
                    if (!rd(b + "attn.W_value.linear.bias", C)) return false; a.bv = v;
                    if (!rd(mmname(g, 15), size_t(C) * C)) return false; a.wo = f32_buf(transpose(v, C, C));
                    if (!rd(b + "attn.out_fc.linear.bias", C)) return false; a.bo = f32_buf(v);
                    if (!rd(b + "norm.norm.weight", C)) return false; a.ln_w = f32_buf(v);
                    if (!rd(b + "norm.norm.bias", C)) return false; a.ln_b = f32_buf(v); }
                {   StyAttn& a = sa[g];
                    const std::string b = mb + std::to_string(6 * g + 5) + ".";
                    if (!rd(mmname(g, 21), size_t(C) * TD)) return false; a.wq = f32_buf(transpose(v, C, TD));
                    if (!rd(b + "attention.W_query.linear.bias", TD)) return false; a.bq = f32_buf(v);
                    if (!rd(mmname(g, 22), size_t(TD) * TD)) return false; a.wk = v;
                    if (!rd(b + "attention.W_key.linear.bias", TD)) return false; a.bk = v;
                    if (!rd(mmname(g, 23), size_t(TD) * TD)) return false; a.wv = v;
                    if (!rd(b + "attention.W_value.linear.bias", TD)) return false; a.bv = v;
                    if (!rd(mmname(g, 24), size_t(TD) * C)) return false; a.wo = f32_buf(transpose(v, TD, C));
                    if (!rd(b + "attention.out_fc.linear.bias", C)) return false; a.bo = f32_buf(v);
                    if (!rd(b + "norm.norm.weight", C)) return false; a.ln_w = f32_buf(v);
                    if (!rd(b + "norm.norm.bias", C)) return false; a.ln_b = f32_buf(v); }
            }
            for (int i = 0; i < 4; ++i) if (!load_cnx(P + "last_convnext.convnext." + std::to_string(i) + ".", 0)) return false;
            if (!rd(P + "proj_in.net.weight", size_t(C) * LD)) return false; w_pi = f32_buf(v);    // [512, 144] = [N, K]
            if (!rd(P + "proj_out.net.weight", size_t(LD) * C)) return false; w_po = f32_buf(v);   // [144, 512]
            if (!rd(P + "time_encoder.mlp.0.linear.weight", size_t(TH) * TE)) return false; te_w0 = v;
            if (!rd(P + "time_encoder.mlp.0.linear.bias", TH)) return false; te_b0 = v;
            if (!rd(P + "time_encoder.mlp.2.linear.weight", size_t(TE) * TH)) return false; te_w2 = v;
            if (!rd(P + "time_encoder.mlp.2.linear.bias", TE)) return false; te_b2 = v;
            if (!rd(G + "time_encoder/sinusoidal/Constant_2_output_0", 1)) return false; te_c2 = v[0];
            if (!rd(G + "time_encoder/sinusoidal/Constant_3_output_0", TE / 2)) return false; te_c3 = v;
            if (!rd(G + "main_blocks.3/attn/Constant_51_output_0", 1)) return false; c51 = v[0];
            if (!rd("/Constant_3_output_0", 1)) return false; cfg_c3 = v[0];
            if (!rd("/Constant_4_output_0", 1)) return false; cfg_c4 = v[0];
            if (!rd(P + "main_blocks.3.attn.theta", 0)) return false; theta = v;
            if (!rd(P + "main_blocks.3.attn.increments", 0)) return false; incr = v;
            if (!rd(G + "main_blocks.3/attn/Split/webgpu_head_shape", 2)) return false; H = int(v[0]); D = int(v[1]);
            if (!rd(G + "main_blocks.3/attn/Mul_8_output_0", 1)) return false; half = int(v[0]);
            if (!rd(G + "main_blocks.3/attn/Mul_9_output_0", 1)) return false;
            if (H * D != C || D > 128 || 2 * half != D || int(v[0]) != D || int(theta.size()) != half) {
                err = "bentuk kepala atensi teks tak terduga: H " + std::to_string(H) + " D " + std::to_string(D) + " half " + std::to_string(half) +
                      " Mul_9 " + std::to_string(int(v[0])) + " theta " + std::to_string(theta.size());
                return false;
            }
            if (!rd(G + "main_blocks.5/attention/Constant_6_output_0", 2)) return false;
            if (int(v[0]) != int(v[1]) || int(v[0]) + int(v[1]) != TD) { err = "pembagian kepala atensi gaya tak terduga"; return false; }
            sH = 2; sD = int(v[0]);
            if (!rd("vector_estimator.tts.ttl.uncond_masker.text_special_token", TD)) return false; tok_text = v;
            if (!rd("vector_estimator.tts.ttl.uncond_masker.style_key_special_token", size_t(NS) * TD)) return false; tok_skey = v;
            if (!rd("vector_estimator.tts.ttl.uncond_masker.style_value_special_token", size_t(NS) * TD)) return false; tok_sval = v;
            if (!rd("/vector_estimator/Expand_output_0", size_t(NS) * TD)) return false; skey_cond = v;
        }
        load_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        return true;
    }

    // Per ucapan: text_emb [256, Lt], style_ttl [50, 256], latent_mask [L]. text_mask diasumsikan penuh (batch 1).
    bool prepare(const std::vector<float>& text_emb, int lt, const std::vector<float>& style, const std::vector<float>& lmask) {
        Lt = lt; L = int(lmask.size());
        if (Lt <= 0 || Lt > 1024 || int(text_emb.size()) != TD * Lt) { err = "text_emb harus [256, Lt], Lt ≤ 1024"; return false; }
        if (int(style.size()) != NS * TD) { err = "style_ttl harus [50, 256]"; return false; }
        if (L <= 0 || L > int(incr.size()) || Lt > int(incr.size())) { err = "panjang di luar tabel posisi (" + std::to_string(incr.size()) + ")"; return false; }
        mask = lmask;
        double msum = 0; for (float x : mask) msum += x;
        if (msum <= 0) { err = "latent_mask kosong"; return false; }
        // teks kedua cabang [2·Lt, 256]: cond = text_embᵀ, uncond = token khusus
        std::vector<float> txt(size_t(2) * Lt * TD);
        for (int j = 0; j < Lt; ++j) for (int c = 0; c < TD; ++c) {
            txt[size_t(j) * TD + c] = text_emb[size_t(c) * Lt + j];
            txt[size_t(Lt + j) * TD + c] = tok_text[size_t(c)];
        }
        // RoPE: sudut = (posisi / panjang) · theta (float, seperti graf)
        auto table = [&](int n, float len, std::vector<float>& cs, std::vector<float>& sn) {
            cs.assign(size_t(n) * half, 0.0f); sn.assign(size_t(n) * half, 0.0f);
            for (int t = 0; t < n; ++t) {
                const float pos = incr[size_t(t)] / len;
                for (int j = 0; j < half; ++j) { const float a = pos * theta[size_t(j)]; cs[size_t(t) * half + j] = cosf(a); sn[size_t(t) * half + j] = sinf(a); }
            }
        };
        std::vector<float> qcs, qsn, kcs, ksn;
        table(L, float(msum), qcs, qsn);
        table(Lt, float(Lt), kcs, ksn);
        b_cs = f32_buf(qcs); b_sn = f32_buf(qsn);
        std::vector<float> m2(size_t(2) * L);
        for (int t = 0; t < L; ++t) m2[size_t(t)] = m2[size_t(L + t)] = mask[size_t(t)];
        b_m = f32_buf(m2);
        // gaya kedua cabang [2·50, 256]: kunci (cond = konstanta graf, uncond = token), nilai (cond = style_ttl, uncond = token)
        std::vector<float> skey(size_t(2) * NS * TD), sval(size_t(2) * NS * TD);
        std::copy(skey_cond.begin(), skey_cond.end(), skey.begin()); std::copy(tok_skey.begin(), tok_skey.end(), skey.begin() + NS * TD);
        std::copy(style.begin(), style.end(), sval.begin()); std::copy(tok_sval.begin(), tok_sval.end(), sval.begin() + NS * TD);
        std::vector<float> K(size_t(2) * Lt * C), V(size_t(2) * Lt * C), sk(size_t(2) * NS * TD), sv(size_t(2) * NS * TD);
        for (int g = 0; g < 4; ++g) {
            mm(txt.data(), 2 * Lt, TD, ta[g].wk.data(), C, ta[g].bk.data(), K.data());
            mm(txt.data(), 2 * Lt, TD, ta[g].wv.data(), C, ta[g].bv.data(), V.data());
            for (int r = 0; r < 2 * Lt; ++r) {   // RoPE kunci (posisi teks)
                const int t = r % Lt;
                for (int h = 0; h < H; ++h) {
                    float* x = K.data() + size_t(r) * C + size_t(h) * D;
                    for (int j = 0; j < half; ++j) {
                        const float c = kcs[size_t(t) * half + j], s = ksn[size_t(t) * half + j], x1 = x[j], x2 = x[half + j];
                        x[j] = x1 * c - x2 * s; x[half + j] = x1 * s + x2 * c;
                    }
                }
            }
            b_tk[g] = f32_buf(K); b_tv[g] = f32_buf(V);
            mm(skey.data(), 2 * NS, TD, sa[g].wk.data(), TD, sa[g].bk.data(), sk.data());
            for (auto& x : sk) x = std::tanh(x);
            mm(sval.data(), 2 * NS, TD, sa[g].wv.data(), TD, sa[g].bv.data(), sv.data());
            b_sk[g] = f32_buf(sk); b_sv[g] = f32_buf(sv);
        }
        return true;
    }

    // embedding waktu t = cur / total → [64]
    void time_emb(float t, std::vector<float>& out) const {
        std::vector<float> e(TE), h(TH);
        for (int j = 0; j < TE / 2; ++j) { const float a = t * te_c2 * te_c3[size_t(j)]; e[size_t(j)] = sinf(a); e[size_t(TE / 2 + j)] = cosf(a); }
        for (int o = 0; o < TH; ++o) {
            double s = te_b0[size_t(o)];
            for (int i = 0; i < TE; ++i) s += double(te_w0[size_t(o) * TE + i]) * e[size_t(i)];
            const double sp = s > 20.0 ? s : std::log1p(std::exp(s));
            h[size_t(o)] = float(s * std::tanh(sp));            // Mish
        }
        out.assign(TE, 0.0f);
        for (int o = 0; o < TE; ++o) {
            double s = te_b2[size_t(o)];
            for (int i = 0; i < TH; ++i) s += double(te_w2[size_t(o) * TH + i]) * h[size_t(i)];
            out[size_t(o)] = float(s);
        }
    }

    void gemm(id<MTLComputeCommandEncoder> e, int epi, id<MTLBuffer> A, id<MTLBuffer> W, id<MTLBuffer> bias, id<MTLBuffer> Cb, int M, int N, int K) {
        struct { int M, N, K, epi, has_bias; } q{M, N, K, epi, bias ? 1 : 0};
        [e setComputePipelineState:(pso_gfs ? pso_gfs : pso_gf)];
        [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:W offset:0 atIndex:1];
        [e setBuffer:(bias ? bias : A) offset:0 atIndex:2]; [e setBuffer:Cb offset:0 atIndex:3];
        [e setBytes:&q length:sizeof(q) atIndex:4];
        if (pso_gfs)
            [e dispatchThreadgroups:MTLSizeMake(NSUInteger((N + 31) / 32), NSUInteger((M + 31) / 32), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        else
            [e dispatchThreadgroups:MTLSizeMake(NSUInteger((N + 15) / 16), NSUInteger((M + 15) / 16), 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }

    // Satu langkah: x [144, L] → out [144, L]
    bool step(const std::vector<float>& x, float cur, float total, std::vector<float>& out, double* gpu_ms = nullptr,
              std::map<std::string, double>* prof = nullptr) {
        if (L <= 0) { err = "prepare() belum dipanggil"; return false; }
        if (int(x.size()) != LD * L) { err = "noisy_latent harus [144, L]"; return false; }
        const int R = 2 * L;
        std::vector<float> temb; time_emb(cur / total, temb);
        id<MTLBuffer> b_x0 = fbuf(size_t(R) * LD), b_h = fbuf(size_t(R) * C), b_ln = fbuf(size_t(R) * C), b_f = fbuf(size_t(R) * F);
        id<MTLBuffer> b_y = fbuf(size_t(R) * C), b_q = fbuf(size_t(R) * C), b_o = fbuf(size_t(R) * C), b_v = fbuf(size_t(R) * LD);
        id<MTLBuffer> b_tvec[4];
        for (int g = 0; g < 4; ++g) {
            std::vector<float> tv(C);
            for (int o = 0; o < C; ++o) {
                double s = tl_b[g][size_t(o)];
                for (int i = 0; i < TE; ++i) s += double(temb[size_t(i)]) * tl_w[g][size_t(i) * C + o];
                tv[size_t(o)] = float(s);
            }
            b_tvec[g] = f32_buf(tv);
        }
        {   float* p = (float*)[b_x0 contents];
            for (int b = 0; b < 2; ++b) for (int t = 0; t < L; ++t) for (int c = 0; c < LD; ++c)
                p[size_t(b * L + t) * LD + c] = x[size_t(c) * L + t]; }
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        // profil (prof != nullptr): tiap pergantian kategori menutup command buffer dan mencatat waktu GPU-nya.
        // Hanya untuk mengukur; jalur biasa satu command buffer per langkah.
        std::string cat = "proj_in/out";
        double prof_sum = 0;
        auto mark = [&](const char* next) {
            if (!prof || cat == next) return;
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            const double t = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            (*prof)[cat] += t; prof_sum += t;
            cb = [queue commandBuffer]; e = [cb computeCommandEncoder]; cat = next;
        };
        auto row_mask = [&](id<MTLBuffer> vec) {
            mark("residu/mask");
            struct { int R, C, has_vec; } p{R, C, vec ? 1 : 0};
            [e setComputePipelineState:pso_row];
            [e setBuffer:b_h offset:0 atIndex:0]; [e setBuffer:(vec ? vec : b_h) offset:0 atIndex:1]; [e setBuffer:b_m offset:0 atIndex:2];
            [e setBytes:&p length:sizeof(p) atIndex:3];
            [e dispatchThreads:MTLSizeMake(NSUInteger(R) * C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };
        auto convnext = [&](const Cnx& k) {
            struct { int T, C, dil, K, padL; float eps; } dp{L, C, k.dil, KDW, k.padL, 1e-6f};
            mark("dwconv+LN");
            [e setComputePipelineState:pso_dwln];
            [e setBuffer:b_h offset:0 atIndex:0]; [e setBuffer:k.dw_w offset:0 atIndex:1]; [e setBuffer:k.dw_b offset:0 atIndex:2];
            [e setBuffer:k.ln_w offset:0 atIndex:3]; [e setBuffer:k.ln_b offset:0 atIndex:4]; [e setBuffer:b_ln offset:0 atIndex:5];
            [e setBytes:&dp length:sizeof(dp) atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(NSUInteger(R), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            mark("GEMM ConvNeXt (pw1+GELU, pw2)");
            gemm(e, 2, b_ln, k.pw1_w, k.pw1_b, b_f, R, F, C);
            gemm(e, 0, b_f, k.pw2_w, k.pw2_b, b_y, R, C, F);
            mark("residu/mask");
            struct { int R, C, use_mask; } rp{R, C, 1};
            [e setComputePipelineState:pso_resg];
            [e setBuffer:b_h offset:0 atIndex:0]; [e setBuffer:b_y offset:0 atIndex:1]; [e setBuffer:k.gamma offset:0 atIndex:2];
            [e setBuffer:b_m offset:0 atIndex:3]; [e setBytes:&rp length:sizeof(rp) atIndex:4];
            [e dispatchThreads:MTLSizeMake(NSUInteger(R) * C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };
        auto attend = [&](id<MTLBuffer> k, id<MTLBuffer> v, int Lk, int nh, int hd, int ld) {
            struct { int L, Lk, H, D, ld, kv_ld; float scale; } ap{L, Lk, nh, hd, ld, ld, c51};
            mark("atensi (skor+softmax+V)");
            [e setComputePipelineState:pso_attn];
            [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:k offset:0 atIndex:1]; [e setBuffer:v offset:0 atIndex:2];
            [e setBuffer:b_o offset:0 atIndex:3]; [e setBytes:&ap length:sizeof(ap) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(NSUInteger(R), NSUInteger(nh), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };
        auto add_ln = [&](id<MTLBuffer> w, id<MTLBuffer> b) {
            struct { int C; float eps; } lp{C, 1e-6f};
            mark("residu+LN atensi");
            [e setComputePipelineState:pso_ln];
            [e setBuffer:b_h offset:0 atIndex:0]; [e setBuffer:b_y offset:0 atIndex:1]; [e setBuffer:b_m offset:0 atIndex:2];
            [e setBuffer:w offset:0 atIndex:3]; [e setBuffer:b offset:0 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(NSUInteger(R), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };
        gemm(e, 0, b_x0, w_pi, nil, b_h, R, C, LD);
        row_mask(nil);
        size_t ci = 0;
        for (int g = 0; g < 4; ++g) {
            for (int i = 0; i < 4; ++i) convnext(cnx[ci++]);
            row_mask(b_tvec[g]);
            convnext(cnx[ci++]);
            {   const TxtAttn& a = ta[g];   // atensi teks + RoPE kueri
                mark("GEMM proyeksi atensi");
                gemm(e, 0, b_h, a.wq, a.bq, b_q, R, C, C);
                struct { int R, L, H, D, half, ld; } rp{R, L, H, D, half, C};
                mark("RoPE");
                [e setComputePipelineState:pso_rope];
                [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_cs offset:0 atIndex:1]; [e setBuffer:b_sn offset:0 atIndex:2];
                [e setBytes:&rp length:sizeof(rp) atIndex:3];
                [e dispatchThreads:MTLSizeMake(NSUInteger(H * half), NSUInteger(R), 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                attend(b_tk[g], b_tv[g], Lt, H, D, C);
                mark("GEMM proyeksi atensi");
                gemm(e, 0, b_o, a.wo, a.bo, b_y, R, C, C);
                add_ln(a.ln_w, a.ln_b); }
            convnext(cnx[ci++]);
            {   const StyAttn& a = sa[g];   // atensi gaya
                mark("GEMM proyeksi atensi");
                gemm(e, 0, b_h, a.wq, a.bq, b_q, R, TD, C);
                attend(b_sk[g], b_sv[g], NS, sH, sD, TD);
                mark("GEMM proyeksi atensi");
                gemm(e, 0, b_o, a.wo, a.bo, b_y, R, C, TD);
                add_ln(a.ln_w, a.ln_b); }
        }
        for (int i = 0; i < 4; ++i) convnext(cnx[ci++]);
        mark("proj_in/out");
        gemm(e, 0, b_h, w_po, nil, b_v, R, LD, C);
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) { err = std::string("GPU: ") + [[cb.error localizedDescription] UTF8String]; return false; }
        if (prof) { const double t = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0; (*prof)[cat] += t; prof_sum += t; }
        if (gpu_ms) *gpu_ms = prof ? prof_sum : (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        const float* vv = (const float*)[b_v contents];
        const float inv_total = 1.0f / total;
        out.assign(size_t(LD) * L, 0.0f);
        for (int c = 0; c < LD; ++c) for (int t = 0; t < L; ++t) {
            const float m = mask[size_t(t)];
            const float vc = vv[size_t(t) * LD + c] * m, vu = vv[size_t(L + t) * LD + c] * m;
            out[size_t(c) * L + t] = (x[size_t(c) * L + t] + inv_total * (vc * cfg_c3 - vu * cfg_c4)) * m;
        }
        return true;
    }
};
