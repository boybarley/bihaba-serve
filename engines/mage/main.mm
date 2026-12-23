// bihaba-mage — Mage-Flow image generation engine (Metal). Created by Boy Barley (Bihaba — Team Pasai Aceh)
//
// Stage 1: kernels with their own checks before the pipeline is built.
//   bihaba-mage --uji-gemm      fp16-scaled GEMM: correctness against a CPU double reference on sampled rows, then
//                               TFLOP/s on the DiT shapes of a 1024x1024 image (4096 image + 32 text tokens).
//                               Thresholds (set before measuring): max error <= 1e-4 of the row's largest |value|;
//                               the best variant >= 95% of MLX fp16 on the same shapes (6.72 / 6.83 / 6.49 TFLOP/s).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <string>
#include <vector>

[[noreturn]] static void die(const std::string& m) { fprintf(stderr, "✗ %s\n", m.c_str()); exit(1); }

struct Eng {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    std::map<std::string, id<MTLComputePipelineState>> ps;
};

static void compile(Eng& e) {
    const char* sd = getenv("BIHABA_SHADER_DIR");
    std::string kpath = std::string(sd ? sd : "build") + "/mage_kernels.metal";
    NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:kpath.c_str()]
                                              encoding:NSUTF8StringEncoding error:nil];
    if (!src) die("kernel tidak ditemukan: " + kpath);
    NSError* err = nil;
    MTLCompileOptions* co = [MTLCompileOptions new];
    if (@available(macOS 15.0, *)) co.mathMode = MTLMathModeSafe;
    else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        co.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }
    id<MTLLibrary> lib = [e.dev newLibraryWithSource:src options:co error:&err];
    if (!lib) die(std::string("kompilasi kernel: ") + [[err description] UTF8String]);
    for (NSString* fn in [lib functionNames]) {
        id<MTLComputePipelineState> p = [e.dev newComputePipelineStateWithFunction:[lib newFunctionWithName:fn] error:&err];
        if (!p) die(std::string("pipeline ") + [fn UTF8String]);
        e.ps[[fn UTF8String]] = p;
    }
}

static uint16_t f2h(float f) { __fp16 h = (__fp16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
static float h2f(uint16_t u) { __fp16 h; memcpy(&h, &u, 2); return (float)h; }

struct GemmP { uint32_t M, N, K, flags; };
struct Varian { const char* nama; int bm, bn, threads, swz = 0; };

static int uji_gemm(Eng& e) {
    const Varian var[] = {{"gemm16_64x64k16", 64, 64, 128},   {"gemm16_64x64k32", 64, 64, 128},
                          {"gemm16_128x64k16", 128, 64, 256}, {"gemm16_64x128k16", 64, 128, 256},
                          {"gemm16_128x128k16", 128, 128, 512}, {"gemm16_64x64k16w4", 64, 64, 128},
                          {"gemm16b_64x64k16_s0", 64, 64, 128, 0}, {"gemm16b_64x64k16_s1", 64, 64, 128, 1},
                          {"gemm16b_64x64k16_s2", 64, 64, 128, 2}, {"gemm16b_64x64k16_s1p", 64, 64, 128, 1},
                          {"gemm16b_64x64k32_s1p", 64, 64, 128, 1}, {"gemm16b_64x64k32_s2p", 64, 64, 128, 2},
                          {"gemm16b_128x64k32_s1p", 128, 64, 256, 1}, {"gemm16b_64x128k32_s1p", 64, 128, 256, 1}};
    struct Bentuk { const char* nama; int M, N, K; double mlx; };
    const Bentuk bentuk[] = {{"q/k/v/out", 4128, 3072, 3072, 6.72}, {"mlp naik", 4128, 12288, 3072, 6.83},
                             {"mlp turun", 4128, 3072, 12288, 6.49}};
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    bool ok = true;
    for (const auto& b : bentuk) {
        const int M = b.M, N = b.N, K = b.K;
        id<MTLBuffer> A = [e.dev newBufferWithLength:size_t(M) * K * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> W = [e.dev newBufferWithLength:size_t(N) * K * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> rs = [e.dev newBufferWithLength:size_t(M) * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bias = [e.dev newBufferWithLength:size_t(N) * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> C = [e.dev newBufferWithLength:size_t(M) * N * 4 options:MTLResourceStorageModeShared];
        uint16_t* a = (uint16_t*)A.contents; uint16_t* w = (uint16_t*)W.contents;
        float* r = (float*)rs.contents; float* bi = (float*)bias.contents;
        for (size_t i = 0; i < size_t(M) * K; ++i) a[i] = f2h(std::max(-16384.f, std::min(16384.f, nd(rng) * 3000.f)));
        for (size_t i = 0; i < size_t(N) * K; ++i) w[i] = f2h(nd(rng) * 0.02f);
        for (int i = 0; i < M; ++i) r[i] = std::ldexp(1.f, int(rng() % 7));
        for (int i = 0; i < N; ++i) bi[i] = nd(rng);
        GemmP p{uint32_t(M), uint32_t(N), uint32_t(K), 1u};
        const double flop = 2.0 * M * N * K;
        printf("== %s %dx%dx%d (MLX fp16 %.2f TFLOP/s, ambang 95%% = %.2f)\n", b.nama, M, N, K, b.mlx, 0.95 * b.mlx);
        // reference once per shape: 24 sampled rows (the last row included: M is not a multiple of the tile)
        std::vector<int> baris;
        for (int t = 0; t < 23; ++t) baris.push_back(int(rng() % M));
        baris.push_back(M - 1);
        std::vector<float> wf(size_t(N) * K);
        for (size_t i = 0; i < wf.size(); ++i) wf[i] = h2f(w[i]);
        std::vector<std::vector<double>> ref(baris.size(), std::vector<double>(N));
        std::vector<double> rmax(baris.size(), 0.0);
        for (size_t t = 0; t < baris.size(); ++t) {
            const int m = baris[t];
            std::vector<float> af(K);
            for (int k = 0; k < K; ++k) af[k] = h2f(a[size_t(m) * K + k]);
            for (int n = 0; n < N; ++n) {
                double s = 0;
                const float* wr = &wf[size_t(n) * K];
                for (int k = 0; k < K; ++k) s += double(af[k]) * wr[k];
                ref[t][n] = s * r[m] + bi[n];
                rmax[t] = std::max(rmax[t], std::fabs(ref[t][n]));
            }
        }
        double terbaik = 0;
        for (const auto& v : var) {
            id<MTLComputePipelineState> pso = e.ps[v.nama];
            auto enc1 = [&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:pso];
                [enc setBuffer:A offset:0 atIndex:0]; [enc setBuffer:W offset:0 atIndex:1];
                [enc setBuffer:rs offset:0 atIndex:2]; [enc setBuffer:bias offset:0 atIndex:3];
                [enc setBuffer:C offset:0 atIndex:4]; [enc setBytes:&p length:sizeof p atIndex:5];
                const int tn = (N + v.bn - 1) / v.bn, tm = (M + v.bm - 1) / v.bm;
                [enc dispatchThreadgroups:MTLSizeMake(size_t(tn) << v.swz, (tm + (1 << v.swz) - 1) >> v.swz, 1)
                    threadsPerThreadgroup:MTLSizeMake(v.threads, 1, 1)];
            };
            memset(C.contents, 0, size_t(M) * N * 4);
            {   // correctness: one run, 24 sampled rows against a double reference
                id<MTLCommandBuffer> cb = [e.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                enc1(enc); [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            const float* c = (const float*)C.contents;
            double maxerr = 0;
            for (size_t t = 0; t < baris.size(); ++t)
                for (int n = 0; n < N; ++n)
                    maxerr = std::max(maxerr, std::fabs(c[size_t(baris[t]) * N + n] - ref[t][n]) / rmax[t]);
            const int reps = 10;
            id<MTLCommandBuffer> cb = [e.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int i = 0; i < 2 + reps; ++i) enc1(enc);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            const double dt = (cb.GPUEndTime - cb.GPUStartTime) / (2 + reps);
            const double tf = flop / dt / 1e12;
            const bool benar = maxerr <= 1e-4;
            ok &= benar;
            if (benar) terbaik = std::max(terbaik, tf);
            printf("  %-24s %6.2f TFLOP/s (%6.2f ms)  galat %.2e %s\n", v.nama, tf, dt * 1e3, maxerr, benar ? "" : "SALAH");
        }
        const bool cepat = terbaik >= 0.95 * b.mlx;
        ok &= cepat;
        printf("  terbaik %.2f TFLOP/s = %.0f%% MLX fp16 -> %s\n", terbaik, 100 * terbaik / b.mlx, cepat ? "lulus" : "BELUM");
    }
    printf("▸ uji-gemm: %s\n", ok ? "LULUS" : "GAGAL");
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        Eng e;
        e.dev = MTLCreateSystemDefaultDevice();
        if (!e.dev) die("tidak ada GPU Metal");
        e.q = [e.dev newCommandQueue];
        compile(e);
        for (int i = 1; i < argc; ++i)
            if (std::string(argv[i]) == "--uji-gemm") return uji_gemm(e);
        fprintf(stderr, "pemakaian: bihaba-mage --uji-gemm\n");
        return 2;
    }
}
