// bihaba-dbagah-bench — microbenchmark of the draft-verification kernels. Created by Boy Barley (Bihaba — Team Pasai Aceh)
//
// Shapes of a 27B dense model (FFN up 17408 x 5120 and down 5120 x 17408), 4-bit, group 64, synthetic weights. Six
// matrices per shape (about 270 MB) so that no cache holds them. Baselines are the kernels the engine runs today:
// qmv_4b_w16r2 (1 row, plain decoding) and qmm_4b_mma8 (4-8 rows).
// Thresholds (set before measuring): 8 rows <= 2.0x one row of today's decoding AND <= 0.63x today's 8-row kernel, with a
// relative error against fp64 no worse than today's 8-row kernel.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void die(const std::string& s) { fprintf(stderr, "✗ %s\n", s.c_str()); exit(2); }
static float bf(uint16_t v) { uint32_t u = uint32_t(v) << 16; float f; memcpy(&f, &u, 4); return f; }
static uint16_t to_bf(float f) { uint32_t u; memcpy(&u, &f, 4); return uint16_t((u + 0x8000u) >> 16); }

struct Mat { int N, K; id<MTLBuffer> w, s, b; };
static uint64_t rs = 88172645463325252ull;
static uint64_t rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> cq = [dev newCommandQueue];
        const char* sd = getenv("BIHABA_SHADER_DIR");
        const std::string dir = sd ? sd : "build";
        auto lib = [&](const std::string& f) {
            NSError* err = nil;
            NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:(dir + "/" + f).c_str()]
                                                      encoding:NSUTF8StringEncoding error:nil];
            if (!src) die("kernel tidak ditemukan: " + dir + "/" + f);
            id<MTLLibrary> l = [dev newLibraryWithSource:src options:[MTLCompileOptions new] error:&err];
            if (!l) die(std::string("kompilasi ") + f + ": " + [[err localizedDescription] UTF8String]);
            return l;
        };
        id<MTLLibrary> lama = lib("qwen35_kernels.metal"), baru = lib("dbagah_kernels.metal");
        auto pso = [&](id<MTLLibrary> l, const char* n, bool fc) {
            NSError* err = nil;
            id<MTLFunction> f = nil;
            if (fc) {
                MTLFunctionConstantValues* cv = [MTLFunctionConstantValues new];
                bool no = false, yes = true;
                [cv setConstantValue:&no type:MTLDataTypeBool atIndex:0];
                [cv setConstantValue:&yes type:MTLDataTypeBool atIndex:1];
                [cv setConstantValue:&no type:MTLDataTypeBool atIndex:2];
                f = [l newFunctionWithName:[NSString stringWithUTF8String:n] constantValues:cv error:&err];
            } else f = [l newFunctionWithName:[NSString stringWithUTF8String:n]];
            if (!f) die(std::string("fungsi tidak ada: ") + n);
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&err];
            if (!p) die(std::string("pipeline ") + n + ": " + [[err localizedDescription] UTF8String]);
            return p;
        };
        struct Var { const char* nama; id<MTLComputePipelineState> p; int M, baris, tg; };
        std::vector<Var> var = {
            {"1 baris, sekarang (qmv_4b_w16r2)", pso(lama, "qmv_4b_w16r2", true), 1, 8, 128},
            {"8 baris, sekarang (qmm_4b_mma8)", pso(lama, "qmm_4b_mma8", true), 8, 32, 128},
            {"8 baris, h1 (terbaik lalu)", pso(baru, "vq4_h1", false), 8, 8, 32},
            {"8 baris, h1, grup 4", pso(baru, "vq4_h1", false), 8, 32, 128},
            {"8 baris, g1", pso(baru, "vq4g_1", false), 8, 8, 32},
            {"8 baris, g1, grup 4", pso(baru, "vq4g_1", false), 8, 32, 128},
            {"8 baris, g2", pso(baru, "vq4g_2", false), 8, 16, 32},
            {"8 baris, c1", pso(baru, "vq4c_1", false), 8, 8, 32},
            {"8 baris, c1, grup 4", pso(baru, "vq4c_1", false), 8, 32, 128},
            {"8 baris, c2", pso(baru, "vq4c_2", false), 8, 16, 32}};
        const int R = 6;
        const int bentuk[2][2] = {{17408, 5120}, {5120, 17408}};
        std::vector<double> jumlah(var.size(), 0.0), galat(var.size(), 0.0);
        printf("== %s: 4-bit grup 64, %d matriks per bentuk, waktu GPU per matriks\n", [[dev name] UTF8String], R);
        for (auto& bn : bentuk) {
            const int N = bn[0], K = bn[1];
            std::vector<Mat> ms;
            for (int r = 0; r < R; ++r) {
                Mat m{N, K};
                const size_t nw = size_t(N) * K / 8, ng = size_t(N) * (K / 64);
                m.w = [dev newBufferWithLength:nw * 4 options:MTLResourceStorageModeShared];
                m.s = [dev newBufferWithLength:ng * 2 options:MTLResourceStorageModeShared];
                m.b = [dev newBufferWithLength:ng * 2 options:MTLResourceStorageModeShared];
                uint64_t* q = (uint64_t*)m.w.contents;
                for (size_t i = 0; i < nw / 2; ++i) q[i] = rnd();
                uint16_t *s = (uint16_t*)m.s.contents, *b = (uint16_t*)m.b.contents;
                for (size_t i = 0; i < ng; ++i) {
                    const float sv = 0.004f + 0.008f * float(rnd() % 1000) / 1000.0f;
                    s[i] = to_bf(sv); b[i] = to_bf(-7.5f * sv);
                }
                ms.push_back(m);
            }
            id<MTLBuffer> x = [dev newBufferWithLength:size_t(8) * K * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> o = [dev newBufferWithLength:size_t(8) * N * 2 options:MTLResourceStorageModeShared];
            __fp16* xp = (__fp16*)x.contents;
            for (size_t i = 0; i < size_t(8) * K; ++i) xp[i] = __fp16((float(rnd() % 20001) - 10000.0f) / 5000.0f);
            // fp64 truth of the first matrix on every 37th row
            std::vector<int> br; for (int n = 0; n < N; n += 37) br.push_back(n);
            std::vector<double> t(br.size() * 8, 0.0);
            const uint32_t* w0 = (const uint32_t*)ms[0].w.contents;
            const uint16_t *s0 = (const uint16_t*)ms[0].s.contents, *b0 = (const uint16_t*)ms[0].b.contents;
            for (size_t i = 0; i < br.size(); ++i)
                for (int k = 0; k < K; ++k) {
                    const size_t n = br[i], g = n * (K / 64) + k / 64;
                    const double wv = double(bf(s0[g])) * ((w0[n * (K / 8) + k / 8] >> (4 * (k % 8))) & 15) + double(bf(b0[g]));
                    for (int m = 0; m < 8; ++m) t[i * 8 + m] += wv * double(xp[size_t(m) * K + k]);
                }
            printf("-- N %d x K %d\n", N, K);
            double t1 = 0, t8 = 0;
            for (size_t v = 0; v < var.size(); ++v) {
                const Var& V = var[v];
                auto enc = [&](id<MTLComputeCommandEncoder> c, const Mat& m) {
                    [c setComputePipelineState:V.p];
                    [c setBuffer:x offset:0 atIndex:0]; [c setBuffer:m.w offset:0 atIndex:1]; [c setBuffer:m.s offset:0 atIndex:2];
                    [c setBuffer:m.b offset:0 atIndex:3]; [c setBuffer:o offset:0 atIndex:4];
                    if (V.M == 1) { int p[3] = {K, N, 6}; [c setBytes:p length:12 atIndex:5]; }              // QMVParams K, N, gs_shift
                    else if (v == 1) { int p[4] = {V.M, K, N, 6}; [c setBytes:p length:16 atIndex:5]; }      // QMVMultiParams
                    else { int p[3] = {V.M, K, N}; [c setBytes:p length:12 atIndex:5]; }
                    [c dispatchThreadgroups:MTLSizeMake((N + V.baris - 1) / V.baris, 1, 1) threadsPerThreadgroup:MTLSizeMake(V.tg, 1, 1)];
                };
                std::vector<double> ts;
                for (int it = 0; it < 9; ++it) {
                    id<MTLCommandBuffer> cb = [cq commandBuffer];
                    id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
                    for (int rep = 0; rep < 4; ++rep) for (const Mat& m : ms) enc(c, m);
                    [c endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    if (cb.error) die(std::string(V.nama) + ": " + [[cb.error localizedDescription] UTF8String]);
                    if (it >= 2) ts.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3 / (4 * R));
                }
                std::sort(ts.begin(), ts.end());
                const double ms_ = ts[ts.size() / 2];
                id<MTLCommandBuffer> cb = [cq commandBuffer];
                id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
                enc(c, ms[0]);
                [c endEncoding]; [cb commit]; [cb waitUntilCompleted];
                const __fp16* op = (const __fp16*)o.contents;
                double num = 0, den = 0;
                for (size_t i = 0; i < br.size(); ++i)
                    for (int m = 0; m < V.M; ++m) {
                        const double d = double(op[size_t(m) * N + br[i]]) - t[i * 8 + m];
                        num += d * d; den += t[i * 8 + m] * t[i * 8 + m];
                    }
                const double g = std::sqrt(num / den);
                if (v == 0) t1 = ms_;
                if (v == 1) t8 = ms_;
                jumlah[v] += ms_; galat[v] = std::max(galat[v], g);
                printf("  %-34s %.3f ms  %.2fx satu baris", V.nama, ms_, ms_ / t1);
                if (v >= 1) printf("  %.2fx sekarang  %.2f TFLOP/s", ms_ / t8, 2.0 * V.M * N * K / ms_ / 1e9);
                printf("  galat %.2e  (sg/tg maks %lu)\n", g, (unsigned long)V.p.maxTotalThreadsPerThreadgroup);
                fflush(stdout);
            }
        }
        int best = 2;
        for (int v = 3; v < int(var.size()); ++v) if (jumlah[v] < jumlah[best]) best = v;
        const double r1 = jumlah[best] / jumlah[0], r8 = jumlah[best] / jumlah[1];
        const bool ok = r1 <= 2.0 && r8 <= 0.63 && galat[best] <= galat[1] * 1.05;
        printf("== terbaik: %s: %.2fx satu baris (ambang 2.0; sekarang %.2fx), %.2fx kernel sekarang (ambang 0.63), galat %.2e (sekarang %.2e)\n",
               var[best].nama, r1, jumlah[1] / jumlah[0], r8, galat[best], galat[1]);
        printf("▸ dbagah-bench: %s\n", ok ? "LULUS" : "GAGAL");
        return ok ? 0 : 1;
    }
}
