// bihaba-serve — vocoder Supertonic 3 di Metal (Created by Boy Barley, Bihaba — Team Pasai Aceh)
//
// Spesifikasi dibaca dari graph_vocoder.txt (vocoder.onnx, 401 node, 25.34M parameter):
//   latent [B, 144, L] / normalizer.scale → reshape [B, 24, 6, L] → transpose [B, 24, L, 6] → [B, 24, 6L]
//   · latent_std + latent_mean (per kanal 24)
//   embed: Pad edge kiri 6 → Conv1d 24 → 512, k7
//   10 × ConvNeXt (dilasi 1 2 4 1 2 4 1 1 1 1): Pad edge kiri 6·dil → dwconv k7 → LayerNorm kanal (eps 1e-6)
//        → pwconv1 512 → 2048 → GELU erf → pwconv2 2048 → 512 → · gamma → + residu
//   final_norm: BatchNorm inferensi (eps 1e-5)
//   head: Pad edge kiri 2 → Conv1d 512 → 2048, k3 → PReLU (1 kemiringan) → Conv1d 2048 → 512, k1 tanpa bias
//   → transpose [B, 6L, 512] → reshape [B, 6L·512]   (hop 512 sampel, 44.1 kHz)
// Semua konvolusi kausal → tata letak [T, C] + im2col + GEMM half (akumulasi float). Residu tetap float.
// f32 = true: jalur presisi (bobot & aktivasi GEMM float32, st_gemm_f32) untuk membandingkan galat half.
#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

static inline uint16_t st_f16_bits(float f) { __fp16 h = (__fp16)f; uint16_t u; memcpy(&u, &h, 2); return u; }

// ─── safetensors satu berkas (nama tensor apa adanya, mis. nama initializer ONNX) ────────────────────────────
struct StSafetensors {
    void* map = nullptr; size_t len = 0; uint64_t data_off = 0; NSDictionary* header = nil; std::string err;
    ~StSafetensors() { if (map) munmap(map, len); }
    bool open_file(const std::string& path) {
        const int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) { err = "tidak bisa membuka " + path; return false; }
        struct stat st; fstat(fd, &st);
        len = size_t(st.st_size);
        map = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (map == MAP_FAILED) { map = nullptr; err = "mmap gagal: " + path; return false; }
        uint64_t hl = 0; memcpy(&hl, map, 8);
        if (8 + hl > len) { err = "header safetensors rusak: " + path; return false; }
        data_off = 8 + hl;
        NSData* hd = [NSData dataWithBytesNoCopy:(uint8_t*)map + 8 length:hl freeWhenDone:NO];
        header = [NSJSONSerialization JSONObjectWithData:hd options:0 error:nil];
        if (!header) { err = "header safetensors rusak: " + path; return false; }
        return true;
    }
    bool has(const std::string& k) const { return header[[NSString stringWithUTF8String:k.c_str()]] != nil; }
    bool read_f32(const std::string& key, std::vector<float>& out, std::vector<int64_t>& shape) {
        NSDictionary* info = header[[NSString stringWithUTF8String:key.c_str()]];
        if (!info) { err = "tensor tidak ada: " + key; return false; }
        NSArray* offs = info[@"data_offsets"];
        const uint8_t* p = (const uint8_t*)map + data_off + [offs[0] unsignedLongLongValue];
        shape.clear(); size_t n = 1;
        for (NSNumber* d in info[@"shape"]) { shape.push_back([d longLongValue]); n *= size_t([d longLongValue]); }
        const std::string dt = [info[@"dtype"] UTF8String];
        out.resize(n);
        if (dt == "F32") memcpy(out.data(), p, n * 4);
        else if (dt == "F16") { const uint16_t* q = (const uint16_t*)p; for (size_t i = 0; i < n; ++i) { __fp16 h; memcpy(&h, &q[i], 2); out[i] = float(h); } }
        else if (dt == "I64") { const int64_t* q = (const int64_t*)p; for (size_t i = 0; i < n; ++i) out[i] = float(q[i]); }
        else { err = "dtype " + dt + " belum didukung untuk " + key; return false; }
        return true;
    }
};

// ─── .npy / .npz (np.savez tanpa kompresi) — float32 / int64 / float64 C-order, dibaca sebagai float ──────────────────────────────────────────
inline bool st_parse_npy(const uint8_t* d, size_t n, std::vector<float>& v, std::vector<long>& shape) {
    if (n < 10 || memcmp(d, "\x93NUMPY", 6)) return false;
    size_t hl, p;
    if (d[6] == 1) { uint16_t h; memcpy(&h, d + 8, 2); hl = h; p = 10; }
    else { uint32_t h; memcpy(&h, d + 8, 4); hl = h; p = 12; }
    if (p + hl > n) return false;
    const std::string hdr((const char*)d + p, hl);
    const int kind = hdr.find("'<f4'") != std::string::npos ? 0 : hdr.find("'<i8'") != std::string::npos ? 1 :
                     hdr.find("'<f8'") != std::string::npos ? 2 : -1;   // float32 / int64 / float64 → float
    if (kind < 0 || hdr.find("'fortran_order': False") == std::string::npos) return false;
    const size_t a = hdr.find('(', hdr.find("shape")), b = hdr.find(')', a);
    if (a == std::string::npos || b == std::string::npos) return false;
    shape.clear(); size_t cnt = 1;
    const std::string s = hdr.substr(a + 1, b - a - 1);
    for (size_t i = 0; i < s.size();) {
        while (i < s.size() && !isdigit((unsigned char)s[i])) ++i;
        if (i >= s.size()) break;
        long x = 0; while (i < s.size() && isdigit((unsigned char)s[i])) x = x * 10 + (s[i++] - '0');
        shape.push_back(x); cnt *= size_t(x);
    }
    p += hl;
    const size_t es = kind == 0 ? 4 : 8;
    if (p + cnt * es > n) return false;
    v.resize(cnt);
    if (kind == 0) memcpy(v.data(), d + p, cnt * 4);
    else if (kind == 1) for (size_t i = 0; i < cnt; ++i) { int64_t x; memcpy(&x, d + p + i * 8, 8); v[i] = float(x); }
    else for (size_t i = 0; i < cnt; ++i) { double x; memcpy(&x, d + p + i * 8, 8); v[i] = float(x); }
    return true;
}

inline bool st_read_file(const std::string& path, std::vector<uint8_t>& out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    out.clear(); uint8_t buf[1 << 16]; size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) out.insert(out.end(), buf, buf + n);
    fclose(f);
    return true;
}

inline bool st_npz_get(const std::vector<uint8_t>& z, const std::string& key, std::vector<float>& v, std::vector<long>& shape) {
    const std::string want = key + ".npy";
    for (size_t p = 0; p + 30 <= z.size(); ++p) {
        if (z[p] != 'P' || z[p + 1] != 'K' || z[p + 2] != 3 || z[p + 3] != 4) continue;
        uint16_t method, nl, el;
        memcpy(&method, &z[p + 8], 2); memcpy(&nl, &z[p + 26], 2); memcpy(&el, &z[p + 28], 2);
        if (p + 30 + nl + el > z.size() || nl != want.size()) continue;
        if (memcmp(&z[p + 30], want.data(), nl)) continue;
        if (method != 0) return false;   // np.savez_compressed tidak didukung
        const size_t d = p + 30 + nl + el;
        return st_parse_npy(z.data() + d, z.size() - d, v, shape);
    }
    return false;
}

inline std::string st_find_shader(const char* name) {
    auto exists = [](const std::string& p) { struct stat st; return stat(p.c_str(), &st) == 0; };
    if (const char* e = getenv("BIHABA_SHADER_DIR")) { const std::string p = std::string(e) + "/" + name; if (exists(p)) return p; }
    NSString* exe = [[NSBundle mainBundle] executablePath];
    if (exe) {
        const std::string d = [[exe stringByDeletingLastPathComponent] UTF8String];
        for (const std::string& p : {d + "/" + name, d + "/../share/bihaba-serve/" + name}) if (exists(p)) return p;
    }
    return "";
}

// ─── vocoder ─────────────────────────────────────────────────────────────────────────────────────────────────
struct StVocoder {
    static constexpr int LD = 24, CF = 6, C = 512, F = 2048, HOP = 512, KIN = 7, KHEAD = 3;
    static constexpr int DIL[10] = {1, 2, 4, 1, 2, 4, 1, 1, 1, 1};   // dari graph_vocoder.txt (tidak tersimpan di bobot)
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    std::string err;
    double load_ms = 0.0;
    // bawaan f32: identik dengan ONNX (cos 1.000000, SNR 87.5 dB, 212× real-time); half: cos 0.999809, SNR 34.2 dB,
    // 516× real-time. Vocoder dipanggil sekali per ucapan, jadi presisi dipilih. Set sebelum load().
    bool f32 = true;
    id<MTLComputePipelineState> pso_gf = nil, pso_gfs = nil, pso_g0 = nil, pso_g2 = nil, pso_col = nil, pso_dwln = nil, pso_resg = nil, pso_prelu = nil;
    float scale = 1.0f, prelu_a = 0.25f;
    float lmean[LD] = {}, lstd[LD] = {};
    struct Blk { id<MTLBuffer> dw_w, dw_b, ln_w, ln_b, pw1_w, pw1_b, pw2_w, pw2_b, gamma; int dil; };
    std::vector<Blk> blk;
    id<MTLBuffer> in_w = nil, in_b = nil, bn_s = nil, bn_t = nil, h1_w = nil, h1_b = nil, h2_w = nil;

    id<MTLBuffer> half_buf(const std::vector<float>& v) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(v.size() * 2, 16) options:MTLResourceStorageModeShared];
        uint16_t* h = (uint16_t*)[b contents];
        for (size_t i = 0; i < v.size(); ++i) h[i] = st_f16_bits(v[i]);
        return b;
    }
    id<MTLBuffer> w_buf(const std::vector<float>& v);   // bobot GEMM: half atau float sesuai mode
    id<MTLBuffer> f32_buf(const std::vector<float>& v) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(v.size() * 4, 16) options:MTLResourceStorageModeShared];
        if (!v.empty()) memcpy([b contents], v.data(), v.size() * 4);
        return b;
    }
    // conv [O, I, K] → [O][k·I + i]  (baris im2col: k mayor, kanal minor)
    static std::vector<float> conv_rows(const std::vector<float>& w, int O, int I, int K) {
        std::vector<float> o(w.size());
        for (int a = 0; a < O; ++a) for (int i = 0; i < I; ++i) for (int k = 0; k < K; ++k)
            o[size_t(a) * I * K + size_t(k) * I + i] = w[(size_t(a) * I + i) * K + k];
        return o;
    }

    bool load(const std::string& weights_path, id<MTLDevice> d) {
        auto t0 = std::chrono::high_resolution_clock::now();
        dev = d; queue = [dev newCommandQueue];
        @autoreleasepool {
            const std::string vs = st_find_shader("qwen35_vision.metal"), ss = st_find_shader("supertonic_kernels.metal");
            if (vs.empty() || ss.empty()) { err = "qwen35_vision.metal / supertonic_kernels.metal tidak ditemukan (BIHABA_SHADER_DIR)"; return false; }
            NSError* e = nil;
            auto compile = [&](const std::string& path, NSDictionary* macros) -> id<MTLLibrary> {
                NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()] encoding:NSUTF8StringEncoding error:nil];
                MTLCompileOptions* opt = [MTLCompileOptions new];
                if (macros) opt.preprocessorMacros = macros;
                id<MTLLibrary> lib = src ? [dev newLibraryWithSource:src options:opt error:&e] : nil;
                if (!lib) err = "kompilasi " + path + " gagal: " + (e ? [[e localizedDescription] UTF8String] : "berkas tidak terbaca");
                return lib;
            };
            id<MTLLibrary> vlib = compile(vs, nil), slib = vlib ? compile(ss, f32 ? @{@"ST_ACT": @"float"} : nil) : nil;
            if (!slib) return false;
            auto gemm_pso = [&](int ep) -> id<MTLComputePipelineState> {
                const int gpf = 1;
                MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
                [fc setConstantValue:&ep type:MTLDataTypeInt atIndex:0];
                [fc setConstantValue:&gpf type:MTLDataTypeInt atIndex:1];
                id<MTLFunction> f = [vlib newFunctionWithName:@"vis_gemm_k16" constantValues:fc error:&e];
                return f ? [dev newComputePipelineStateWithFunction:f error:&e] : nil;
            };
            pso_g0 = gemm_pso(0); pso_g2 = gemm_pso(2);
            auto mk = [&](NSString* n) -> id<MTLComputePipelineState> {
                id<MTLFunction> f = [slib newFunctionWithName:n];
                return f ? [dev newComputePipelineStateWithFunction:f error:nil] : nil;
            };
            pso_col = mk(@"st_im2col"); pso_dwln = mk(@"st_dwconv_ln"); pso_resg = mk(@"st_res_gamma"); pso_prelu = mk(@"st_prelu_half");
            pso_gf = mk(@"st_gemm_f32"); pso_gfs = mk(@"st_gemm_f32_sg");
            if (const char* g = getenv("BIHABA_ST_GEMM")) if (!strcmp(g, "naive")) pso_gfs = nil;   // banding A/B
            if (!pso_gf || !pso_g0 || !pso_g2 || !pso_col || !pso_dwln || !pso_resg || !pso_prelu) { err = "PSO kernel vocoder gagal"; return false; }

            StSafetensors st;
            if (!st.open_file(weights_path)) { err = st.err; return false; }
            std::vector<float> v; std::vector<int64_t> sh;
            auto rd = [&](const std::string& k, size_t expect) -> bool {
                if (!st.read_f32(k, v, sh)) { err = st.err; return false; }
                if (expect && v.size() != expect) { err = k + ": ukuran " + std::to_string(v.size()) + " ≠ " + std::to_string(expect); return false; }
                return true;
            };
            const std::string P = "tts.ae.decoder.";
            if (!rd("tts.ttl.normalizer.scale", 1)) return false; scale = v[0];
            if (!rd("tts.ae.latent_mean", LD)) return false; std::copy(v.begin(), v.end(), lmean);
            if (!rd("tts.ae.latent_std", LD)) return false; std::copy(v.begin(), v.end(), lstd);
            // nama conv embed & PReLU tidak bernama di ekspor ONNX: cari menurut bentuk bila nama berubah
            std::string k_in_w = "onnx::Conv_1441", k_in_b = "onnx::Conv_1442", k_pr = "onnx::PRelu_1506";
            if (!st.has(k_in_w) || !st.has(k_in_b) || !st.has(k_pr)) {
                for (NSString* k in st.header) {
                    if ([k isEqualToString:@"__metadata__"] || ![k hasPrefix:@"onnx::"]) continue;
                    NSDictionary* inf = st.header[k];
                    NSArray* s = inf[@"shape"];
                    const std::string ks = [k UTF8String];
                    if (s.count == 3 && [s[0] intValue] == C && [s[1] intValue] == LD && [s[2] intValue] == KIN) k_in_w = ks;
                    else if (s.count == 1 && [s[0] intValue] == C && [k hasPrefix:@"onnx::Conv"]) k_in_b = ks;
                    else if ([k hasPrefix:@"onnx::PRelu"]) k_pr = ks;
                }
            }
            if (!rd(k_in_w, size_t(C) * LD * KIN)) return false; in_w = w_buf(conv_rows(v, C, LD, KIN));
            if (!rd(k_in_b, C)) return false; in_b = w_buf(v);
            if (!rd(k_pr, 1)) return false; prelu_a = v[0];
            for (int i = 0; st.has(P + "convnext." + std::to_string(i) + ".gamma"); ++i) {
                if (i >= 10) { err = "lebih dari 10 blok ConvNeXt (dilasi tidak diketahui)"; return false; }
                const std::string b = P + "convnext." + std::to_string(i) + ".";
                Blk k; k.dil = DIL[i];
                if (!rd(b + "gamma", C)) return false; k.gamma = f32_buf(v);
                if (!rd(b + "dwconv.net.weight", size_t(C) * KIN)) return false; k.dw_w = f32_buf(v);
                if (!rd(b + "dwconv.net.bias", C)) return false; k.dw_b = f32_buf(v);
                if (!rd(b + "norm.norm.weight", C)) return false; k.ln_w = f32_buf(v);
                if (!rd(b + "norm.norm.bias", C)) return false; k.ln_b = f32_buf(v);
                if (!rd(b + "pwconv1.weight", size_t(F) * C)) return false; k.pw1_w = w_buf(v);
                if (!rd(b + "pwconv1.bias", F)) return false; k.pw1_b = w_buf(v);
                if (!rd(b + "pwconv2.weight", size_t(C) * F)) return false; k.pw2_w = w_buf(v);
                if (!rd(b + "pwconv2.bias", C)) return false; k.pw2_b = w_buf(v);
                blk.push_back(k);
            }
            if (blk.size() != 10) { err = "jumlah blok ConvNeXt " + std::to_string(blk.size()) + " (diharapkan 10)"; return false; }
            {   // BatchNorm → x·s + t
                std::vector<float> w, bb, m, var;
                if (!rd(P + "final_norm.norm.weight", C)) return false; w = v;
                if (!rd(P + "final_norm.norm.bias", C)) return false; bb = v;
                if (!rd(P + "final_norm.norm.running_mean", C)) return false; m = v;
                if (!rd(P + "final_norm.norm.running_var", C)) return false; var = v;
                std::vector<float> s(C), t(C);
                for (int c = 0; c < C; ++c) { s[size_t(c)] = float(w[size_t(c)] / std::sqrt(double(var[size_t(c)]) + 1e-5)); t[size_t(c)] = bb[size_t(c)] - m[size_t(c)] * s[size_t(c)]; }
                bn_s = f32_buf(s); bn_t = f32_buf(t);
            }
            if (!rd(P + "head.layer1.net.weight", size_t(F) * C * KHEAD)) return false; h1_w = w_buf(conv_rows(v, F, C, KHEAD));
            if (!rd(P + "head.layer1.net.bias", F)) return false; h1_b = w_buf(v);
            if (!rd(P + "head.layer2.weight", size_t(HOP) * F)) return false; h2_w = w_buf(v);
        }
        load_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        return true;
    }

    struct GemmP { int M, N, K, lda, ldw, ldc; long sA, sW, sC; float alpha; int has_bias; };   // = VisGemmP
    // epi 0: C = A·Wᵀ + b (float) | 2: GELU-erf(A·Wᵀ + b) ke buffer aktivasi (half / float)
    void gemm(id<MTLComputeCommandEncoder> e, int epi, id<MTLBuffer> A, id<MTLBuffer> W,
              id<MTLBuffer> bias, id<MTLBuffer> Cb, int M, int N, int K) {
        if (f32) {
            struct { int M, N, K, epi, has_bias; } q{M, N, K, epi, bias ? 1 : 0};
            [e setComputePipelineState:(pso_gfs ? pso_gfs : pso_gf)];
            [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:W offset:0 atIndex:1];
            [e setBuffer:(bias ? bias : A) offset:0 atIndex:2]; [e setBuffer:Cb offset:0 atIndex:3];
            [e setBytes:&q length:sizeof(q) atIndex:4];
            if (pso_gfs)
                [e dispatchThreadgroups:MTLSizeMake(NSUInteger((N + 31) / 32), NSUInteger((M + 31) / 32), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            else
                [e dispatchThreadgroups:MTLSizeMake(NSUInteger((N + 15) / 16), NSUInteger((M + 15) / 16), 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            return;
        }
        id<MTLComputePipelineState> pso = epi == 2 ? pso_g2 : pso_g0;
        GemmP p{M, N, K, K, K, N, 0, 0, 0, 1.0f, bias ? 1 : 0};
        const int vec = (K % 4 == 0) ? 1 : 0;
        [e setComputePipelineState:pso];
        [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:W offset:0 atIndex:1];
        [e setBuffer:(bias ? bias : A) offset:0 atIndex:2];
        [e setBuffer:Cb offset:0 atIndex:3]; [e setBuffer:Cb offset:0 atIndex:4];
        [e setBytes:&p length:sizeof(p) atIndex:5]; [e setBytes:&vec length:sizeof(vec) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(NSUInteger((N + 63) / 64), NSUInteger((M + 63) / 64), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    void im2col(id<MTLComputeCommandEncoder> e, id<MTLBuffer> x, id<MTLBuffer> cols, int T, int Cc, int K, int dil,
                id<MTLBuffer> sc, id<MTLBuffer> sh) {
        struct { int T, C, K, dil, affine; } p{T, Cc, K, dil, sc ? 1 : 0};
        [e setComputePipelineState:pso_col];
        [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:cols offset:0 atIndex:1];
        [e setBuffer:(sc ? sc : x) offset:0 atIndex:2]; [e setBuffer:(sh ? sh : x) offset:0 atIndex:3];
        [e setBytes:&p length:sizeof(p) atIndex:4];
        [e dispatchThreads:MTLSizeMake(NSUInteger(K * Cc), NSUInteger(T), 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    }

    // latent [144, L] (baris-mayor, batch 1) → wav [6L·512]
    bool run(const std::vector<float>& latent, int L, std::vector<float>& wav, double* gpu_ms = nullptr) {
        if (L <= 0 || latent.size() != size_t(LD) * CF * L) { err = "ukuran latent tidak sesuai [144, L]"; return false; }
        const int T = CF * L;
        auto hbuf = [&](size_t n) { return [dev newBufferWithLength:std::max<size_t>(n * 2, 16) options:MTLResourceStorageModeShared]; };
        auto fbuf = [&](size_t n) { return [dev newBufferWithLength:std::max<size_t>(n * 4, 16) options:MTLResourceStorageModeShared]; };
        auto abuf = [&](size_t n) { return f32 ? fbuf(n) : hbuf(n); };   // aktivasi masukan GEMM
        id<MTLBuffer> b_x0 = fbuf(size_t(T) * LD), b_cols = abuf(size_t(T) * C * KHEAD), b_h = fbuf(size_t(T) * C);
        id<MTLBuffer> b_ln = abuf(size_t(T) * C), b_f = abuf(size_t(T) * F), b_y = fbuf(size_t(T) * C);
        id<MTLBuffer> b_g = fbuf(size_t(T) * F), b_gh = abuf(size_t(T) * F), b_wav = fbuf(size_t(T) * HOP);
        {   // [144, L] → x0[t = l·6 + j][k] = latent[k·6 + j][l] / scale · std[k] + mean[k]
            float* x = (float*)[b_x0 contents];
            for (int k = 0; k < LD; ++k) for (int j = 0; j < CF; ++j) for (int l = 0; l < L; ++l)
                x[size_t(l * CF + j) * LD + k] = latent[size_t(k * CF + j) * L + l] / scale * lstd[k] + lmean[k];
        }
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        im2col(e, b_x0, b_cols, T, LD, KIN, 1, nil, nil);
        gemm(e, 0, b_cols, in_w, in_b, b_h, T, C, LD * KIN);
        const struct { int R, C, use_mask; } tc{T, C, 0};   // = StResP (tanpa mask)
        for (const Blk& k : blk) {
            struct { int T, C, dil, K, padL; float eps; } dp{T, C, k.dil, KIN, (KIN - 1) * k.dil, 1e-6f};
            [e setComputePipelineState:pso_dwln];
            [e setBuffer:b_h offset:0 atIndex:0]; [e setBuffer:k.dw_w offset:0 atIndex:1]; [e setBuffer:k.dw_b offset:0 atIndex:2];
            [e setBuffer:k.ln_w offset:0 atIndex:3]; [e setBuffer:k.ln_b offset:0 atIndex:4]; [e setBuffer:b_ln offset:0 atIndex:5];
            [e setBytes:&dp length:sizeof(dp) atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(NSUInteger(T), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            gemm(e, 2, b_ln, k.pw1_w, k.pw1_b, b_f, T, F, C);
            gemm(e, 0, b_f, k.pw2_w, k.pw2_b, b_y, T, C, F);
            [e setComputePipelineState:pso_resg];
            [e setBuffer:b_h offset:0 atIndex:0]; [e setBuffer:b_y offset:0 atIndex:1]; [e setBuffer:k.gamma offset:0 atIndex:2];
            [e setBuffer:b_y offset:0 atIndex:3]; [e setBytes:&tc length:sizeof(tc) atIndex:4];
            [e dispatchThreads:MTLSizeMake(NSUInteger(T) * C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        im2col(e, b_h, b_cols, T, C, KHEAD, 1, bn_s, bn_t);
        gemm(e, 0, b_cols, h1_w, h1_b, b_g, T, F, C * KHEAD);
        {   const int n = T * F;
            [e setComputePipelineState:pso_prelu];
            [e setBuffer:b_g offset:0 atIndex:0]; [e setBuffer:b_gh offset:0 atIndex:1];
            [e setBytes:&prelu_a length:sizeof(prelu_a) atIndex:2]; [e setBytes:&n length:sizeof(n) atIndex:3];
            [e dispatchThreads:MTLSizeMake(NSUInteger(n), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; }
        gemm(e, 0, b_gh, h2_w, nil, b_wav, T, HOP, F);
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) { err = std::string("GPU: ") + [[cb.error localizedDescription] UTF8String]; return false; }
        if (gpu_ms) *gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        const float* w = (const float*)[b_wav contents];
        wav.assign(w, w + size_t(T) * HOP);
        return true;
    }
};

inline id<MTLBuffer> StVocoder::w_buf(const std::vector<float>& v) { return f32 ? f32_buf(v) : half_buf(v); }
