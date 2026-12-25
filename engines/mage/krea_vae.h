// bihaba-mage — Qwen-Image VAE decoder for Krea 2 (included by main.mm). Created by Boy Barley (Bihaba — Team Pasai Aceh)
//
// diffusers AutoencoderKLQwenImage (z 16, base 96, mult 1 2 4 4, 2 + 1 residual blocks per level) decoding a single
// frame: the causal padding puts zeros in the two earlier time slots, so a 3x3x3 kernel reduces to its last time slice,
// and the temporal upsampling convolutions are skipped on the first frame. Weights: vae/diffusion_pytorch_model.safetensors
// (F32), stored as fp16 GEMM matrices. Largest state: 1024x1024x96 fp32 (403 MB), three of them.

#include "te32.h"

// Krea 2 text encoder (te32.h) over the model's own file, which stays mapped: pages come and go with memory pressure.
struct KTeks {
    Safet f; te32::Cfg c;
    void buka(const std::string& dir) {
        const std::string d = dir + "/text_encoder";
        if (!f.open(d + "/model.safetensors")) die("tidak bisa membuka " + d + "/model.safetensors");
        NSData* j = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:(d + "/config.json").c_str()]];
        NSDictionary* o = j ? [NSJSONSerialization JSONObjectWithData:j options:0 error:nil] : nil;
        if ([o[@"text_config"] isKindOfClass:[NSDictionary class]]) o = o[@"text_config"];
        if (![o isKindOfClass:[NSDictionary class]] || !o[@"hidden_size"]) die("text encoder Krea: config.json tidak terbaca");
        c.D = [o[@"hidden_size"] intValue]; c.Hq = [o[@"num_attention_heads"] intValue]; c.Hk = [o[@"num_key_value_heads"] intValue];
        c.hd = o[@"head_dim"] ? [o[@"head_dim"] intValue] : c.D / c.Hq; c.nl = [o[@"num_hidden_layers"] intValue];
        if (o[@"rms_norm_eps"]) c.eps = [o[@"rms_norm_eps"] floatValue];
        id rp = o[@"rope_theta"];
        for (NSString* k in @[@"rope_parameters", @"rope_scaling"])
            if (!rp && [o[k] isKindOfClass:[NSDictionary class]]) rp = o[k][@"rope_theta"];
        if (rp) c.theta = [rp doubleValue];
    }
    // ids -> hidden states of the 12 layers after the 34 template tokens, [T - 34][12][D]
    std::string jalan(const std::vector<int32_t>& ids, std::vector<float>& out) const {
        const Safet& F = f;
        return te32::encode([&F](const std::string& n) {
            te32::Tensor t;
            NSDictionary* d = F.get(n);
            if (!d) return t;
            t.p = F.ptr(d); t.dtype = [d[@"dtype"] UTF8String];
            for (NSNumber* v in (NSArray*)d[@"shape"]) t.shape.push_back([v intValue]);
            return t;
        }, c, ids, {2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35}, 34, out);
    }
};

struct KvRes { id<MTLBuffer> n1, n2; Lin c1, c2, sc; int Cin, C; };
struct KVae {
    Lin pq, cin, cout, up[3], q, k, v, o;
    id<MTLBuffer> an, nout, ones;
    KvRes mid[2], blk[4][3];
};
// convolution weight [N][C](1)[kh][kw] -> GEMM matrix [N'][K'] with columns tap * C + c; N' even, K' multiple of 32
static Lin kv_conv(Eng& e, const Safet& f, const std::string& nama, int r0 = 0, int nr = 0) {
    NSDictionary *w = f.get(nama + ".weight"), *b = f.get(nama + ".bias");
    if (!w || !b) die("tensor tidak ada: " + nama);
    if (std::string([w[@"dtype"] UTF8String]) != "F32") die(nama + ": dtype bukan F32");
    NSArray* sh = w[@"shape"];
    const int nd = int(sh.count), N0 = [sh[0] intValue], C = [sh[1] intValue], kh = [sh[nd - 1] intValue];
    const int kt = nd == 5 ? [sh[2] intValue] : 1, taps = kh * kh;
    if ((kh != 1 && kh != 3) || [sh[nd - 2] intValue] != kh) die(nama + ": bentuk kernel");
    if (!nr) nr = N0;
    Lin L;
    L.N = nr + (nr & 1);
    L.K = (taps * C + 31) / 32 * 32;
    L.w = [e.dev newBufferWithLength:size_t(L.N) * L.K * 2 options:MTLResourceStorageModeShared];
    L.b = [e.dev newBufferWithLength:size_t(L.N) * 4 options:MTLResourceStorageModeShared];
    memset(L.w.contents, 0, L.w.length); memset(L.b.contents, 0, L.b.length);
    const float *src = (const float*)f.ptr(w), *bs = (const float*)f.ptr(b);
    __fp16* d = (__fp16*)L.w.contents;
    for (int n = 0; n < nr; ++n) {
        ((float*)L.b.contents)[n] = bs[r0 + n];
        for (int c = 0; c < C; ++c)
            for (int t = 0; t < taps; ++t)                          // last time slice
                d[size_t(n) * L.K + t * C + c] = __fp16(src[((size_t(r0 + n) * C + c) * kt + (kt - 1)) * taps + t]);
    }
    return L;
}
static void muat_kvae(Eng& e, const std::string& dir, KVae& V) {
    Safet f;
    const std::string path = dir + "/vae/diffusion_pytorch_model.safetensors";
    if (!f.open(path)) die("tidak bisa membuka " + path);
    auto res = [&](const std::string& b) {
        KvRes r;
        r.n1 = vek_f32(e, f, b + "norm1.gamma"); r.n2 = vek_f32(e, f, b + "norm2.gamma");
        r.c1 = kv_conv(e, f, b + "conv1"); r.c2 = kv_conv(e, f, b + "conv2");
        r.Cin = int(r.n1.length / 4); r.C = int(r.n2.length / 4);
        if (f.get(b + "conv_shortcut.weight")) r.sc = kv_conv(e, f, b + "conv_shortcut");
        else if (r.Cin != r.C) die(b + ": conv_shortcut tidak ada");
        return r;
    };
    V.pq = kv_conv(e, f, "post_quant_conv"); V.cin = kv_conv(e, f, "decoder.conv_in"); V.cout = kv_conv(e, f, "decoder.conv_out");
    V.nout = vek_f32(e, f, "decoder.norm_out.gamma");
    for (int i = 0; i < 2; ++i) V.mid[i] = res("decoder.mid_block.resnets." + std::to_string(i) + ".");
    const std::string a = "decoder.mid_block.attentions.0.";
    V.an = vek_f32(e, f, a + "norm.gamma");
    V.q = kv_conv(e, f, a + "to_qkv", 0, 384); V.k = kv_conv(e, f, a + "to_qkv", 384, 384); V.v = kv_conv(e, f, a + "to_qkv", 768, 384);
    V.o = kv_conv(e, f, a + "proj");
    for (int i = 0; i < 4; ++i) {
        const std::string u = "decoder.up_blocks." + std::to_string(i) + ".";
        for (int j = 0; j < 3; ++j) V.blk[i][j] = res(u + "resnets." + std::to_string(j) + ".");
        if (i < 3) V.up[i] = kv_conv(e, f, u + "upsamplers.0.resample.1");
    }
    std::vector<float> one(384, 1.0f);
    V.ones = salin(e, one.data(), one.size() * 4);
    munmap(f.base, f.size);
}

// z [16][h][w] (normalized latent) -> RGB float 0..255 (clamped) [8h][8w][3]. h, w: latent size, h * w <= 16384.
static std::vector<float> kvae_decode(Eng& e, const KVae& V, const float* z, int h, int w) {
    static const float mean[16] = {-0.7571f, -0.7089f, -0.9113f, 0.1075f, -0.1745f, 0.9653f, -0.1517f, 1.5508f,
                                   0.4134f, -0.0715f, 0.5517f, -0.3632f, -0.1922f, -0.9497f, 0.2503f, -0.2921f};
    static const float stdv[16] = {2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
                                   3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.916f};
    if (h * w > 16384 || (h * w) % 32) die("VAE Krea: ukuran latent tidak didukung");
    const size_t P0 = size_t(h) * w, besar = P0 * 64 * 96 * 4;      // 8h x 8w x 96; every other state is smaller
    auto buf = [&](size_t n) { return [e.dev newBufferWithLength:n options:MTLResourceStorageModeShared]; };
    id<MTLBuffer> H = buf(besar), T1 = buf(besar), T2 = buf(besar);
    const size_t A_maks = 192u << 20;
    const size_t rs_maks = std::max<size_t>(P0 * 4, A_maks / (864 * 2));                 // rows per band
    id<MTLBuffer> A = buf(A_maks), rs = buf(rs_maks * 4), mx = buf(64);
    float* z0 = (float*)T1.contents;
    for (size_t i = 0; i < P0; ++i) for (int c = 0; c < 16; ++c) z0[i * 16 + c] = z[c * P0 + i] * stdv[c] + mean[c];

    id<MTLCommandBuffer> cb = [e.q commandBuffer];
    Enc E{e, [cb computeCommandEncoder]};
    auto potong = [&](bool tunggu) {
        [E.c endEncoding]; [cb commit];
        if (tunggu) { [cb waitUntilCompleted]; if (cb.error) die(std::string("VAE Krea: ") + [[cb.error localizedDescription] UTF8String]); return; }
        cb = [e.q commandBuffer]; E.c = [cb computeCommandEncoder];
    };
    auto disp = [&](const char* fn, size_t n) {
        [E.c setComputePipelineState:e.ps[fn]];
        [E.c dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    };
    auto absmax = [&](id<MTLBuffer> X, size_t n, int slot) {
        const uint32_t one = 1, nn = uint32_t(n);
        [E.c setBuffer:mx offset:slot * 4 atIndex:0]; [E.c setBytes:&one length:4 atIndex:1]; disp("zero_u32", 1);
        [E.c setBuffer:X offset:0 atIndex:0]; [E.c setBuffer:mx offset:slot * 4 atIndex:1]; [E.c setBytes:&nn length:4 atIndex:2];
        disp("absmax_f32", 65536);
    };
    // convolution of X (H0 x W0 x Cin, read through a 2x upsampling when up = 2) -> Y [out pixels][L.N]
    auto conv = [&](id<MTLBuffer> X, int H0, int W0, int Cin, const Lin& L, int taps, id<MTLBuffer> Y, int up = 1) {
        absmax(X, size_t(H0) * W0 * Cin, 0);
        const int ho = H0 * up, wo = W0 * up;
        const int pita = std::max(1, std::min<int>(ho, int(std::min(A_maks / (size_t(wo) * L.K * 2), rs_maks / wo))));
        for (int y0 = 0; y0 < ho; y0 += pita) {
            const int r = std::min(pita, ho - y0);
            struct { uint32_t h, w, C, K, y0, rows, up, taps; } p{uint32_t(ho), uint32_t(wo), uint32_t(Cin), uint32_t(L.K),
                                                                  uint32_t(y0), uint32_t(r), uint32_t(up), uint32_t(taps)};
            [E.c setBuffer:X offset:0 atIndex:0]; [E.c setBuffer:mx offset:0 atIndex:1]; [E.c setBuffer:A offset:0 atIndex:2];
            [E.c setBytes:&p length:sizeof p atIndex:3]; disp("kvae_col", size_t(r) * wo * (L.K / 4));
            const uint32_t nr = uint32_t(r * wo);
            [E.c setBuffer:mx offset:0 atIndex:0]; [E.c setBuffer:rs offset:0 atIndex:1]; [E.c setBytes:&nr length:4 atIndex:2];
            disp("fill_scale", nr);
            E.gemm(A, 0, rs, 0, L, Y, size_t(y0) * wo * L.N * 4, r * wo);
        }
    };
    auto norm = [&](id<MTLBuffer> X, id<MTLBuffer> g, id<MTLBuffer> Y, size_t P, int C, bool silu) {
        struct { uint32_t P, C, silu, pad; } p{uint32_t(P), uint32_t(C), silu ? 1u : 0u, 0};
        [E.c setComputePipelineState:e.ps["kvae_norm"]];
        [E.c setBuffer:X offset:0 atIndex:0]; [E.c setBuffer:g offset:0 atIndex:1]; [E.c setBuffer:Y offset:0 atIndex:2];
        [E.c setBytes:&p length:sizeof p atIndex:3];
        [E.c dispatchThreadgroups:MTLSizeMake((P + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    };
    auto resnet = [&](const KvRes& R, int hh, int ww) {
        const size_t P = size_t(hh) * ww;
        norm(H, R.n1, T1, P, R.Cin, true); conv(T1, hh, ww, R.Cin, R.c1, 9, T2);
        if (R.Cin != R.C) { conv(H, hh, ww, R.Cin, R.sc, 1, T1); std::swap(H, T1); }
        norm(T2, R.n2, T2, P, R.C, true); conv(T2, hh, ww, R.C, R.c2, 9, T1);
        E.gate(H, V.ones, 0, T1, int(P), R.C);
    };
    conv(T1, h, w, 16, V.pq, 1, T2);
    conv(T2, h, w, 16, V.cin, 9, H);
    resnet(V.mid[0], h, w);
    {   // single-head attention over all pixels, D 384; keys centered (softmax unchanged, see kcenter)
        const int P = int(P0), C = 384, B = std::min(1024, P);
        const size_t n4 = P0 * C * 4;
        id<MTLBuffer> Q = buf(n4), Kb = buf(n4), Vb = buf(n4), KH = buf(n4 / 2), VT = buf(n4 / 2), m = buf(C * 4), Sc = buf(size_t(B) * P * 4);
        auto rows = [&](id<MTLBuffer> X, size_t xo, int R, int Cc, uint32_t mode, float eps) {
            struct { uint32_t C, mode; float eps; uint32_t pad; } p{uint32_t(Cc), mode, eps, 0};
            [E.c setComputePipelineState:e.ps[Cc > 12288 ? "rows_half64" : "rows_half"]];
            [E.c setBuffer:X offset:xo atIndex:0]; [E.c setBuffer:X offset:0 atIndex:1]; [E.c setBuffer:X offset:0 atIndex:2];
            [E.c setBuffer:A offset:0 atIndex:3]; [E.c setBuffer:rs offset:0 atIndex:4]; [E.c setBytes:&p length:sizeof p atIndex:5];
            [E.c dispatchThreadgroups:MTLSizeMake(R, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };
        auto rs_kali = [&](int slot, int R) {
            const uint32_t n = uint32_t(R);
            [E.c setBuffer:rs offset:0 atIndex:0]; [E.c setBuffer:mx offset:slot * 4 atIndex:1]; [E.c setBytes:&n length:4 atIndex:2];
            disp("rs_mul", n);
        };
        norm(H, V.an, T1, P0, C, false);
        rows(T1, 0, P, C, 0, 0.0f);
        E.gemm(A, 0, rs, 0, V.q, Q, 0, P); E.gemm(A, 0, rs, 0, V.k, Kb, 0, P); E.gemm(A, 0, rs, 0, V.v, Vb, 0, P);
        const uint32_t pc[2] = {uint32_t(P), uint32_t(C)}, npc = uint32_t(P * C);
        [E.c setComputePipelineState:e.ps["col_mean"]];
        [E.c setBuffer:Kb offset:0 atIndex:0]; [E.c setBuffer:m offset:0 atIndex:1]; [E.c setBytes:pc length:8 atIndex:2];
        [E.c dispatchThreadgroups:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [E.c setBuffer:Kb offset:0 atIndex:0]; [E.c setBuffer:m offset:0 atIndex:1]; [E.c setBytes:pc length:8 atIndex:2];
        disp("kvae_sub", npc);
        absmax(Kb, npc, 1); absmax(Vb, npc, 2);
        [E.c setBuffer:Kb offset:0 atIndex:0]; [E.c setBuffer:mx offset:4 atIndex:1]; [E.c setBuffer:KH offset:0 atIndex:2];
        [E.c setBytes:&npc length:4 atIndex:3]; disp("scale_half", npc);
        [E.c setBuffer:Vb offset:0 atIndex:0]; [E.c setBuffer:mx offset:8 atIndex:1]; [E.c setBuffer:VT offset:0 atIndex:2];
        [E.c setBytes:pc length:8 atIndex:3]; disp("transpose_half", npc);
        Lin Kl; Kl.N = P; Kl.K = C; Kl.w = KH;
        Lin Vl; Vl.N = C; Vl.K = P; Vl.w = VT;
        for (int r0 = 0; r0 < P; r0 += B) {
            const int R = std::min(B, P - r0);
            rows(Q, size_t(r0) * C * 4, R, C, 0, 0.0f); rs_kali(1, R);
            E.gemm(A, 0, rs, 0, Kl, Sc, 0, R);
            rows(Sc, 0, R, P, 11, 1.0f / std::sqrt(float(C))); rs_kali(2, R);
            E.gemm(A, 0, rs, 0, Vl, T2, size_t(r0) * C * 4, R);
        }
        rows(T2, 0, P, C, 0, 0.0f);
        E.gemm(A, 0, rs, 0, V.o, T1, 0, P);
        E.gate(H, V.ones, 0, T1, P, C);
        potong(false);
    }
    resnet(V.mid[1], h, w);
    int hh = h, ww = w;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 3; ++j) resnet(V.blk[i][j], hh, ww);
        if (i < 3) {
            conv(H, hh, ww, V.blk[i][2].C, V.up[i], 9, T1, 2);
            std::swap(H, T1);
            hh *= 2; ww *= 2;
        }
        potong(false);
    }
    const size_t P = size_t(hh) * ww;
    norm(H, V.nout, T1, P, 96, true);
    conv(T1, hh, ww, 96, V.cout, 9, T2);
    potong(true);
    std::vector<float> rgb(P * 3);
    const float* o = (const float*)T2.contents;                      // [P][4], the 4th column is padding
    for (size_t i = 0; i < P; ++i)
        for (int c = 0; c < 3; ++c) rgb[i * 3 + c] = (std::min(1.0f, std::max(-1.0f, o[i * 4 + c])) * 0.5f + 0.5f) * 255.0f;
    return rgb;
}
static bool tulis_png(const std::string& path, const uint8_t* rgb, int W, int H);
// PSNR of the truncated image (as the official .byte()) against the truth, and the PNG
static double kvae_nilai(const std::vector<float>& rgb, const std::vector<float>& ref, const std::string& png, int W, int H, int* maks) {
    if (rgb.size() != ref.size()) die("bentuk rgb8 acuan");
    std::vector<uint8_t> b(rgb.size());
    double se = 0; *maks = 0;
    for (size_t i = 0; i < rgb.size(); ++i) {
        b[i] = uint8_t(rgb[i]);
        const int d = int(b[i]) - int(ref[i]);
        se += double(d) * d; *maks = std::max(*maks, std::abs(d));
    }
    if (!png.empty() && !tulis_png(png, b.data(), W, H)) die("PNG gagal ditulis: " + png);
    return se > 0 ? 10 * std::log10(255.0 * 255.0 / (se / double(rgb.size()))) : 99.0;
}
// --uji-krea-vae MODEL_DIR T32_DIR: decode the truth's latent. Thresholds (set before measuring): >= 50 dB against the
// fp32 image, <= 2.0 s (official PyTorch MPS bf16 3.6 s).
static int uji_krea_vae(Eng& e, const std::string& model, const std::string& acuan) {
    Acuan A;
    if (!A.buka(acuan)) die("index.json tidak ada di " + acuan);
    KVae V;
    auto t0 = std::chrono::steady_clock::now();
    muat_kvae(e, model, V);
    auto det = [](auto a) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count(); };
    printf("== VAE Krea 2 (Qwen-Image): dimuat %.1f s\n", det(t0));
    const std::vector<int> s = A.bentuk("z");
    const std::vector<float> z = A.baca("z"), ref = A.baca("rgb8");
    if (s.size() != 3 || s[0] != 16) die("bentuk z acuan");
    kvae_decode(e, V, z.data(), s[1], s[2]);
    t0 = std::chrono::steady_clock::now();
    const std::vector<float> rgb = kvae_decode(e, V, z.data(), s[1], s[2]);
    const double dt = det(t0);
    int mk = 0;
    const double db = kvae_nilai(rgb, ref, "krea_vae_1024.png", s[2] * 8, s[1] * 8, &mk);
    const bool ok = db >= 50 && dt <= 2.0;
    printf("  %.2f dB terhadap fp32 (ambang 50), selisih maks %d/255, %.2f s (ambang 2.0; resmi 3.6)\n", db, mk, dt);
    printf("▸ uji-krea-vae: %s (gambar: krea_vae_1024.png)\n", ok ? "LULUS" : "GAGAL");
    return ok ? 0 : 1;
}
