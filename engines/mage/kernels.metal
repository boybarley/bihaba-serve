// bihaba-mage — Mage-Flow (DiT 4B double-stream) Metal kernels. Created by Boy Barley (Bihaba — Team Pasai Aceh)
//
// Number design (measured before any kernel was written, see scripts/mage/): the residual stream reaches ~1e10 and
// Linear inputs ~7e5, far beyond fp16 (65504); plain fp16 overflows, and bf16 (8-bit precision) drifts far from fp32
// (velocity cosine 0.36 at step 3, image 16.5 dB). Design that tracks fp32 (cosine >= 0.99998, image 56.6 dB):
// residual stream, modulation and norms in fp32; every large matmul takes fp16 inputs scaled per row by a power of two
// (|x| <= 2^14, so scaling is exact), fp16 weights, fp32 accumulation, and the row scale applied in the epilogue.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct GemmP { uint M, N, K, flags; };   // flags bit 0: add bias[N]

// C[M,N] (fp32) = (A[M,K] @ W[N,K]^T) * rs[M] + bias[N]
// A: fp16, rows already divided by rs (a power of two); W: fp16 Linear weight [out, in]; fp32 accumulation.
// Tile BM x BN per threadgroup, WM x WN simdgroups, each (BM/WM) x (BN/WN) as 8x8 simdgroup matrices; K in steps of BK
// through threadgroup memory (rows padded by 8 halfs against bank conflicts). Requires K % BK == 0 and N even.
template <int BM, int BN, int BK, int WM, int WN>
inline void gemm16_impl(device const half* A, device const half* W, device const float* rs, device const float* bias,
                        device float* C, constant GemmP& p, threadgroup half* As, threadgroup half* Bs,
                        uint2 tg, uint sg, uint ln, uint tid) {
    constexpr int LDS = BK + 8;
    constexpr int TM = BM / WM / 8, TN = BN / WN / 8, NT = WM * WN * 32;
    const int M = int(p.M), N = int(p.N), K = int(p.K);
    const int m0 = int(tg.y) * BM, n0 = int(tg.x) * BN;
    const int sm = int(sg / WN) * (BM / WM), sn = int(sg % WN) * (BN / WN);
    simdgroup_matrix<float, 8, 8> acc[TM][TN];
    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int c = int(tid); c < BM * BK / 8; c += NT) {
            const int r = c / (BK / 8), kc = (c % (BK / 8)) * 8, gm = m0 + r;
            *(threadgroup uint4*)(As + r * LDS + kc) = gm < M ? *(device const uint4*)(A + size_t(gm) * K + k0 + kc) : uint4(0);
        }
        for (int c = int(tid); c < BN * BK / 8; c += NT) {
            const int r = c / (BK / 8), kc = (c % (BK / 8)) * 8, gn = n0 + r;
            *(threadgroup uint4*)(Bs + r * LDS + kc) = gn < N ? *(device const uint4*)(W + size_t(gn) * K + k0 + kc) : uint4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<half, 8, 8> a[TM], b[TN];
            for (int i = 0; i < TM; ++i) simdgroup_load(a[i], As + (sm + i * 8) * LDS + kk, LDS);
            for (int j = 0; j < TN; ++j) simdgroup_load(b[j], Bs + (sn + j * 8) * LDS + kk, LDS, ulong2(0, 0), true);
            for (int i = 0; i < TM; ++i)
                for (int j = 0; j < TN; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // 8x8 fragment layout (as in MLX steel): lane holds (fm, fn) and (fm, fn + 1)
    const int qid = int(ln) / 4, fm = (qid & 4) + ((int(ln) / 2) % 4), fn = (qid & 2) * 2 + (int(ln) % 2) * 2;
    for (int i = 0; i < TM; ++i) {
        const int gm = m0 + sm + i * 8 + fm;
        if (gm >= M) continue;
        const float s = rs[gm];
        for (int j = 0; j < TN; ++j) {
            const int gn = n0 + sn + j * 8 + fn;
            if (gn >= N) continue;
            const auto e = acc[i][j].thread_elements();
            float2 v = float2(e[0], e[1]) * s;
            if (p.flags & 1u) v += float2(bias[gn], bias[gn + 1]);
            *(device float2*)(C + size_t(gm) * N + gn) = v;
        }
    }
}

#define GEMM16(NAME, BM, BN, BK, WM, WN)                                                                              \
    kernel void NAME(device const half* A [[buffer(0)]], device const half* W [[buffer(1)]],                          \
                     device const float* rs [[buffer(2)]], device const float* bias [[buffer(3)]],                    \
                     device float* C [[buffer(4)]], constant GemmP& p [[buffer(5)]],                                  \
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],           \
                     uint ln [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {               \
        threadgroup half As[BM * (BK + 8)];                                                                           \
        threadgroup half Bs[BN * (BK + 8)];                                                                           \
        gemm16_impl<BM, BN, BK, WM, WN>(A, W, rs, bias, C, p, As, Bs, tg, sg, ln, tid);                               \
    }

GEMM16(gemm16_64x64k16, 64, 64, 16, 2, 2)
GEMM16(gemm16_64x64k32, 64, 64, 32, 2, 2)
GEMM16(gemm16_128x64k16, 128, 64, 16, 4, 2)
GEMM16(gemm16_64x128k16, 64, 128, 16, 2, 4)
GEMM16(gemm16_128x128k16, 128, 128, 16, 4, 4)
GEMM16(gemm16_64x64k16w4, 64, 64, 16, 4, 1)
