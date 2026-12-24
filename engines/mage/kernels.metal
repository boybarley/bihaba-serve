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

// ---- gemm16b: the same arithmetic as gemm16, three changes measured one at a time (uji-gemm):
//   - loads without branches: a row past M reads row M-1 (valid memory, discarded in the epilogue), pointers advance
//     by BK instead of being recomputed;
//   - S: tile order swizzle (as MLX steel): 2^S consecutive threadgroups share one column of W tiles, so W stays in
//     the GPU caches while several row tiles use it;
//   - PF: register prefetch with two threadgroup buffers: the next K tile is read from memory while the current one is
//     multiplied, one barrier per step instead of two.
template <int BK, int LDS, int TM, int TN>
inline void mma16(thread simdgroup_matrix<float, 8, 8> (&acc)[TM][TN], threadgroup const half* as,
                  threadgroup const half* bs, int sm, int sn) {
    for (int kk = 0; kk < BK; kk += 8) {
        simdgroup_matrix<half, 8, 8> a[TM], b[TN];
        for (int i = 0; i < TM; ++i) simdgroup_load(a[i], as + (sm + i * 8) * LDS + kk, LDS);
        for (int j = 0; j < TN; ++j) simdgroup_load(b[j], bs + (sn + j * 8) * LDS + kk, LDS, ulong2(0, 0), true);
        for (int i = 0; i < TM; ++i)
            for (int j = 0; j < TN; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
}

template <int BM, int BN, int BK, int WM, int WN, int S, int PF>
inline void gemm16b_impl(device const half* A, device const half* W, device const float* rs, device const float* bias,
                         device float* C, constant GemmP& p, threadgroup half* As, threadgroup half* Bs,
                         uint2 tg, uint sg, uint ln, uint tid) {
    constexpr int LDS = BK + 8, TM = BM / WM / 8, TN = BN / WN / 8, NT = WM * WN * 32;
    constexpr int CA = BM * BK / 8 / NT, CB = BN * BK / 8 / NT;   // uint4 chunks per thread
    static_assert(CA >= 1 && CB >= 1 && (BM * BK / 8) % NT == 0 && (BN * BK / 8) % NT == 0, "tile/threads");
    const int M = int(p.M), N = int(p.N), K = int(p.K);
    const int tiles_m = (M + BM - 1) / BM;
    const int tx = int(tg.x) >> S, ty = (int(tg.y) << S) + (int(tg.x) & ((1 << S) - 1));
    if (ty >= tiles_m) return;
    const int m0 = ty * BM, n0 = tx * BN;
    const int sm = int(sg / WN) * (BM / WM), sn = int(sg % WN) * (BN / WN);
    device const half* pa[CA]; device const half* pb[CB];
    int oa[CA], ob[CB];
    for (int u = 0; u < CA; ++u) {
        const int c = int(tid) + u * NT, r = c / (BK / 8), kc = (c % (BK / 8)) * 8;
        pa[u] = A + size_t(min(m0 + r, M - 1)) * K + kc; oa[u] = r * LDS + kc;
    }
    for (int u = 0; u < CB; ++u) {
        const int c = int(tid) + u * NT, r = c / (BK / 8), kc = (c % (BK / 8)) * 8;
        pb[u] = W + size_t(min(n0 + r, N - 1)) * K + kc; ob[u] = r * LDS + kc;
    }
    simdgroup_matrix<float, 8, 8> acc[TM][TN];
    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const int steps = K / BK;
    if (PF == 0) {
        for (int s = 0; s < steps; ++s) {
            for (int u = 0; u < CA; ++u) { *(threadgroup uint4*)(As + oa[u]) = *(device const uint4*)pa[u]; pa[u] += BK; }
            for (int u = 0; u < CB; ++u) { *(threadgroup uint4*)(Bs + ob[u]) = *(device const uint4*)pb[u]; pb[u] += BK; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mma16<BK, LDS, TM, TN>(acc, As, Bs, sm, sn);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        constexpr int SA = BM * LDS, SB = BN * LDS;      // second buffer follows the first
        uint4 ra[CA], rb[CB];
        for (int u = 0; u < CA; ++u) { ra[u] = *(device const uint4*)pa[u]; pa[u] += BK; }
        for (int u = 0; u < CB; ++u) { rb[u] = *(device const uint4*)pb[u]; pb[u] += BK; }
        for (int u = 0; u < CA; ++u) *(threadgroup uint4*)(As + oa[u]) = ra[u];
        for (int u = 0; u < CB; ++u) *(threadgroup uint4*)(Bs + ob[u]) = rb[u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int s = 0; s < steps; ++s) {
            const int cur = s & 1, nxt = cur ^ 1;
            const bool more = s + 1 < steps;
            if (more) {
                for (int u = 0; u < CA; ++u) { ra[u] = *(device const uint4*)pa[u]; pa[u] += BK; }
                for (int u = 0; u < CB; ++u) { rb[u] = *(device const uint4*)pb[u]; pb[u] += BK; }
            }
            mma16<BK, LDS, TM, TN>(acc, As + cur * SA, Bs + cur * SB, sm, sn);
            if (more) {
                for (int u = 0; u < CA; ++u) *(threadgroup uint4*)(As + nxt * SA + oa[u]) = ra[u];
                for (int u = 0; u < CB; ++u) *(threadgroup uint4*)(Bs + nxt * SB + ob[u]) = rb[u];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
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

#define GEMM16B(NAME, BM, BN, BK, WM, WN, S, PF)                                                                      \
    kernel void NAME(device const half* A [[buffer(0)]], device const half* W [[buffer(1)]],                          \
                     device const float* rs [[buffer(2)]], device const float* bias [[buffer(3)]],                    \
                     device float* C [[buffer(4)]], constant GemmP& p [[buffer(5)]],                                  \
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],           \
                     uint ln [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {               \
        threadgroup half As[(PF + 1) * BM * (BK + 8)];                                                                \
        threadgroup half Bs[(PF + 1) * BN * (BK + 8)];                                                                \
        gemm16b_impl<BM, BN, BK, WM, WN, S, PF>(A, W, rs, bias, C, p, As, Bs, tg, sg, ln, tid);                       \
    }

GEMM16B(gemm16b_64x64k16_s0, 64, 64, 16, 2, 2, 0, 0)
GEMM16B(gemm16b_64x64k16_s1, 64, 64, 16, 2, 2, 1, 0)
GEMM16B(gemm16b_64x64k16_s2, 64, 64, 16, 2, 2, 2, 0)
GEMM16B(gemm16b_64x64k16_s1p, 64, 64, 16, 2, 2, 1, 1)
GEMM16B(gemm16b_64x64k32_s1p, 64, 64, 32, 2, 2, 1, 1)
GEMM16B(gemm16b_64x64k32_s2p, 64, 64, 32, 2, 2, 2, 1)
GEMM16B(gemm16b_128x64k32_s1p, 128, 64, 32, 4, 2, 1, 1)
GEMM16B(gemm16b_64x128k32_s1p, 64, 128, 32, 2, 4, 1, 1)

// ---- gemm16c: measured so far: branchless loads +9% (5.36 TFLOP/s), swizzle 0, prefetch and BK 32 slower. Next
// suspect: the hardware-transposed simdgroup_load of the W fragment. LD selects how fragments reach the registers:
//   0: simdgroup_load, W fragment transposed (as gemm16b)
//   1: per-lane element loads into thread_elements (MLX steel style): A as half2, W as two halves
//   2: W tile stored k-major in threadgroup memory while loading, then a plain (untransposed) simdgroup_load
template <int BK, int LDS, int LDB, int TM, int TN, int LD>
inline void mma16c(thread simdgroup_matrix<float, 8, 8> (&acc)[TM][TN], threadgroup const half* as,
                   threadgroup const half* bs, int sm, int sn, int fm, int fn) {
    for (int kk = 0; kk < BK; kk += 8) {
        simdgroup_matrix<half, 8, 8> a[TM], b[TN];
        if (LD == 1) {
            for (int i = 0; i < TM; ++i)
                reinterpret_cast<thread half2&>(a[i].thread_elements()) =
                    *(threadgroup const half2*)(as + (sm + i * 8 + fm) * LDS + kk + fn);
            for (int j = 0; j < TN; ++j) {
                threadgroup const half* c = bs + (sn + j * 8 + fn) * LDS + kk + fm;
                reinterpret_cast<thread half2&>(b[j].thread_elements()) = half2(c[0], c[LDS]);
            }
        } else {
            for (int i = 0; i < TM; ++i) simdgroup_load(a[i], as + (sm + i * 8) * LDS + kk, LDS);
            if (LD == 2)
                for (int j = 0; j < TN; ++j) simdgroup_load(b[j], bs + kk * LDB + sn + j * 8, LDB);
            else
                for (int j = 0; j < TN; ++j) simdgroup_load(b[j], bs + (sn + j * 8) * LDS + kk, LDS, ulong2(0, 0), true);
        }
        for (int i = 0; i < TM; ++i)
            for (int j = 0; j < TN; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
}

template <int BM, int BN, int BK, int WM, int WN, int LD>
inline void gemm16c_impl(device const half* A, device const half* W, device const float* rs, device const float* bias,
                         device float* C, constant GemmP& p, threadgroup half* As, threadgroup half* Bs,
                         uint2 tg, uint sg, uint ln, uint tid) {
    constexpr int LDS = BK + 8, LDB = BN + 8, TM = BM / WM / 8, TN = BN / WN / 8, NT = WM * WN * 32;
    constexpr int CA = BM * BK / 8 / NT, CB = BN * BK / 8 / NT;
    static_assert(CA >= 1 && CB >= 1 && (BM * BK / 8) % NT == 0 && (BN * BK / 8) % NT == 0, "tile/threads");
    const int M = int(p.M), N = int(p.N), K = int(p.K);
    const int m0 = int(tg.y) * BM, n0 = int(tg.x) * BN;
    const int sm = int(sg / WN) * (BM / WM), sn = int(sg % WN) * (BN / WN);
    const int qid = int(ln) / 4, fm = (qid & 4) + ((int(ln) / 2) % 4), fn = (qid & 2) * 2 + (int(ln) % 2) * 2;
    device const half* pa[CA]; device const half* pb[CB];
    int oa[CA], ob[CB], rb[CB], kb[CB];
    for (int u = 0; u < CA; ++u) {
        const int c = int(tid) + u * NT, r = c / (BK / 8), kc = (c % (BK / 8)) * 8;
        pa[u] = A + size_t(min(m0 + r, M - 1)) * K + kc; oa[u] = r * LDS + kc;
    }
    for (int u = 0; u < CB; ++u) {
        const int c = int(tid) + u * NT, r = c / (BK / 8), kc = (c % (BK / 8)) * 8;
        pb[u] = W + size_t(min(n0 + r, N - 1)) * K + kc; ob[u] = r * LDS + kc; rb[u] = r; kb[u] = kc;
    }
    simdgroup_matrix<float, 8, 8> acc[TM][TN];
    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int s = 0; s < K / BK; ++s) {
        for (int u = 0; u < CA; ++u) { *(threadgroup uint4*)(As + oa[u]) = *(device const uint4*)pa[u]; pa[u] += BK; }
        for (int u = 0; u < CB; ++u) {
            if (LD == 2) {
                const vec<half, 8> v = *(device const vec<half, 8>*)pb[u];
                for (int t = 0; t < 8; ++t) Bs[(kb[u] + t) * LDB + rb[u]] = v[t];
            } else {
                *(threadgroup uint4*)(Bs + ob[u]) = *(device const uint4*)pb[u];
            }
            pb[u] += BK;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma16c<BK, LDS, LDB, TM, TN, LD>(acc, As, Bs, sm, sn, fm, fn);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < TM; ++i) {
        const int gm = m0 + sm + i * 8 + fm;
        if (gm >= M) continue;
        const float sc = rs[gm];
        for (int j = 0; j < TN; ++j) {
            const int gn = n0 + sn + j * 8 + fn;
            if (gn >= N) continue;
            const auto e = acc[i][j].thread_elements();
            float2 v = float2(e[0], e[1]) * sc;
            if (p.flags & 1u) v += float2(bias[gn], bias[gn + 1]);
            *(device float2*)(C + size_t(gm) * N + gn) = v;
        }
    }
}

#define GEMM16C(NAME, BM, BN, BK, WM, WN, LD)                                                                         \
    kernel void NAME(device const half* A [[buffer(0)]], device const half* W [[buffer(1)]],                          \
                     device const float* rs [[buffer(2)]], device const float* bias [[buffer(3)]],                    \
                     device float* C [[buffer(4)]], constant GemmP& p [[buffer(5)]],                                  \
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],           \
                     uint ln [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {               \
        threadgroup half As[BM * (BK + 8)];                                                                           \
        threadgroup half Bs[(LD == 2 ? BK * (BN + 8) : BN * (BK + 8))];                                              \
        gemm16c_impl<BM, BN, BK, WM, WN, LD>(A, W, rs, bias, C, p, As, Bs, tg, sg, ln, tid);                          \
    }

GEMM16C(gemm16c_64x64k16_ld1, 64, 64, 16, 2, 2, 1)
GEMM16C(gemm16c_64x64k16_ld2, 64, 64, 16, 2, 2, 2)
GEMM16C(gemm16c_64x64k32_ld1, 64, 64, 32, 2, 2, 1)
GEMM16C(gemm16c_64x64k32_ld2, 64, 64, 32, 2, 2, 2)
GEMM16C(gemm16c_128x64k32_ld1, 128, 64, 32, 4, 2, 1)
GEMM16C(gemm16c_64x128k32_ld2, 64, 128, 32, 2, 4, 2)

// LD 1 measured best (6.16-6.23 TFLOP/s, 91-95% of MLX fp16). Next: more fragment reuse per simdgroup. A 32x64
// simdgroup tile (TM 4, TN 8) loads 12 fragments per 32 multiplies instead of 8 per 16; and BK 64 halves the barriers.
GEMM16C(gemm16c_64x128k32_ld1w22, 64, 128, 32, 2, 2, 1)
GEMM16C(gemm16c_128x64k32_ld1w41, 128, 64, 32, 4, 1, 1)
GEMM16C(gemm16c_64x64k32_ld1w21, 64, 64, 32, 2, 1, 1)
GEMM16C(gemm16c_128x128k32_ld1w42, 128, 128, 32, 4, 2, 1)
GEMM16C(gemm16c_64x64k64_ld1, 64, 64, 64, 2, 2, 1)

// ---------------------------------------------------------------------------------------------- attention (fp16)
// Joint attention of a double-stream block: one sequence (image + text tokens), no mask, head dim 128.
// Q, K, V: fp16 [H][L][128], each head divided by its own power of two (hs[3h + 0/1/2] = sq, sk, sv), the scheme that
// tracks fp32 in the reference (scaled per head). Softmax in fp32 (exp2, online, as flash attention), P rounded to
// fp16 for the P.V product, fp32 accumulation. O: fp32 [L][H * 128] (token-major, the to_out GEMM's input layout),
// multiplied back by sv. One threadgroup = NSG simdgroups x 8 query rows of one head; K / V tiles of BK keys through
// threadgroup memory. Fragments are loaded per lane (the layout that made the GEMM fastest).
struct AttnP { uint L, H; float scale; uint pad; };

template <int NSG, int BK>
inline void attn16_impl(device const half* Q, device const half* Kx, device const half* Vx, device const float* hs,
                        device float* O, constant AttnP& p, threadgroup half* Ks, threadgroup half* Vs,
                        uint2 tg, uint sg, uint ln, uint tid) {
    constexpr int D = 128, LDK = D + 8, NT = NSG * 32, CH = BK * D / 8;   // uint4 chunks per K (or V) tile
    const int L = int(p.L), H = int(p.H), h = int(tg.y);
    const int qrow = int(tg.x) * NSG * 8 + int(sg) * 8;
    const int qid = int(ln) / 4, fm = (qid & 4) + ((int(ln) / 2) % 4), fn = (qid & 2) * 2 + (int(ln) % 2) * 2;
    device const half* Qh = Q + size_t(h) * L * D;
    device const half* Kh = Kx + size_t(h) * L * D;
    device const half* Vh = Vx + size_t(h) * L * D;
    const float sc = p.scale * hs[3 * h] * hs[3 * h + 1] * 1.4426950408889634f;   // logits in log2 units
    simdgroup_matrix<half, 8, 8> qf[D / 8];
    {
        device const half* qr = Qh + size_t(min(qrow + fm, L - 1)) * D + fn;
        for (int i = 0; i < D / 8; ++i) reinterpret_cast<thread half2&>(qf[i].thread_elements()) = *(device const half2*)(qr + i * 8);
    }
    simdgroup_matrix<float, 8, 8> of[D / 8];
    for (int i = 0; i < D / 8; ++i) of[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float mrow = -1e30f, lrow = 0.0f;
    for (int k0 = 0; k0 < L; k0 += BK) {
        for (int c = int(tid); c < CH; c += NT) {
            const int r = c / (D / 8), dc = (c % (D / 8)) * 8, gk = min(k0 + r, L - 1);
            *(threadgroup uint4*)(Ks + r * LDK + dc) = *(device const uint4*)(Kh + size_t(gk) * D + dc);
            *(threadgroup uint4*)(Vs + r * LDK + dc) = *(device const uint4*)(Vh + size_t(gk) * D + dc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float, 8, 8> s[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) {
            s[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            threadgroup const half* kr = Ks + (kb * 8 + fn) * LDK + fm;
            for (int i = 0; i < D / 8; ++i) {
                simdgroup_matrix<half, 8, 8> kf;                              // K^T: rows d, columns keys
                reinterpret_cast<thread half2&>(kf.thread_elements()) = half2(kr[i * 8], kr[i * 8 + LDK]);
                simdgroup_multiply_accumulate(s[kb], qf[i], kf, s[kb]);
            }
        }
        float mx = -1e30f;
        float2 sv[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) {
            const auto e = s[kb].thread_elements();
            const int key = k0 + kb * 8 + fn;
            sv[kb] = float2(key < L ? e[0] * sc : -1e30f, key + 1 < L ? e[1] * sc : -1e30f);
            mx = max(mx, max(sv[kb].x, sv[kb].y));
        }
        mx = max(mx, simd_shuffle_xor(mx, 1));
        mx = max(mx, simd_shuffle_xor(mx, 8));
        const float mnew = max(mrow, mx), alpha = exp2(mrow - mnew);
        float sum = 0.0f;
        simdgroup_matrix<half, 8, 8> pf[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) {
            const float2 pr = exp2(sv[kb] - mnew);
            sum += pr.x + pr.y;
            reinterpret_cast<thread half2&>(pf[kb].thread_elements()) = half2(pr);
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 8);
        lrow = lrow * alpha + sum;
        mrow = mnew;
        for (int d = 0; d < D / 8; ++d) {
            reinterpret_cast<thread float2&>(of[d].thread_elements()) *= alpha;
            for (int kb = 0; kb < BK / 8; ++kb) {
                simdgroup_matrix<half, 8, 8> vf;                              // rows keys, columns d
                reinterpret_cast<thread half2&>(vf.thread_elements()) =
                    *(threadgroup const half2*)(Vs + (kb * 8 + fm) * LDK + d * 8 + fn);
                simdgroup_multiply_accumulate(of[d], pf[kb], vf, of[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int row = qrow + fm;
    if (row >= L) return;
    const float f = hs[3 * h + 2] / lrow;
    device float* orow = O + size_t(row) * H * D + h * D + fn;
    for (int d = 0; d < D / 8; ++d) {
        const auto e = of[d].thread_elements();
        *(device float2*)(orow + d * 8) = float2(e[0], e[1]) * f;
    }
}

#define ATTN16(NAME, NSG, BK)                                                                                         \
    kernel void NAME(device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]],                          \
                     device const half* V [[buffer(2)]], device const float* hs [[buffer(3)]],                        \
                     device float* O [[buffer(4)]], constant AttnP& p [[buffer(5)]],                                  \
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],           \
                     uint ln [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {               \
        threadgroup half Ks[BK * 136];                                                                                \
        threadgroup half Vs[BK * 136];                                                                                \
        attn16_impl<NSG, BK>(Q, K, V, hs, O, p, Ks, Vs, tg, sg, ln, tid);                                             \
    }

ATTN16(attn16_s4k16, 4, 16)
ATTN16(attn16_s4k32, 4, 32)
ATTN16(attn16_s8k16, 8, 16)
ATTN16(attn16_s8k32, 8, 32)

// ================================================================================================ DiT (stage 2)
// Power-of-two row scale: e = max(0, ceil(log2(max|x|)) - 14), so |x| / 2^e <= 2^14 and the division is exact.
inline float pow2_scale(float m) {
    if (!(m > 0.0f)) return 1.0f;
    int ex;
    const float f = frexp(m, ex);                 // m = f * 2^ex, f in [0.5, 1)
    const int c = (f == 0.5f) ? ex - 1 : ex;      // ceil(log2(m))
    return ldexp(1.0f, max(0, c - 14));
}

// Weights: MLX affine 8-bit (U32 words, bf16 scales / biases per group) -> fp16, through bf16 exactly as MLX's
// dequantize (and the bf16 reference weights) round: w = bf16(s * q + b).
inline float bf16f(ushort u) { return as_type<float>(uint(u) << 16); }
inline float round_bf16(float v) {
    uint u = as_type<uint>(v);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return as_type<float>(u & 0xFFFF0000u);
}
struct DeqP { uint N, K, G; };                    // K logical columns, G group size
kernel void deq8_half(device const uint* q [[buffer(0)]], device const ushort* s [[buffer(1)]],
                      device const ushort* b [[buffer(2)]], device half* w [[buffer(3)]], constant DeqP& p [[buffer(4)]],
                      uint gid [[thread_position_in_grid]]) {
    const uint words = p.K / 4;
    if (gid >= p.N * words) return;
    const uint n = gid / words, c0 = (gid % words) * 4, g = n * (p.K / p.G) + c0 / p.G;
    const float sc = bf16f(s[g]), bi = bf16f(b[g]);
    const uint u = q[gid];
    half4 o;
    for (int i = 0; i < 4; ++i) {
        float t = sc * float((u >> (8 * i)) & 0xFFu);
        t = t + bi;
        o[i] = half(round_bf16(t));
    }
    *(device half4*)(w + size_t(n) * p.K + c0) = o;
}
kernel void bf16_half(device const ushort* x [[buffer(0)]], device half* y [[buffer(1)]], constant uint& n [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) {
    if (gid < n) y[gid] = half(bf16f(x[gid]));
}
kernel void bf16_f32(device const ushort* x [[buffer(0)]], device float* y [[buffer(1)]], constant uint& n [[buffer(2)]],
                     uint gid [[thread_position_in_grid]]) {
    if (gid < n) y[gid] = bf16f(x[gid]);
}

// Row -> fp16 with its power-of-two scale (A operand of the next GEMM). One threadgroup (256 threads) per row.
//   mode 0: x          mode 1: LayerNorm(x) * (1 + a[c]) + b[c]   (no affine, as nn.LayerNorm(elementwise_affine=False))
//   mode 2: GELU tanh  mode 3: SiLU(x)                         mode 4: RMSNorm(x) * a[c]
//   mode 5: GELU erf   mode 6: x * sigmoid(a[c])               mode 7: softmax(x * eps)
struct RowP { uint C, mode; float eps; uint pad; };
constant constexpr int RT = 256, RMAX = 48;       // up to 12288 columns
inline float tg_sum(float v, threadgroup float* sh, uint t) {
    v = simd_sum(v);
    if (t % 32 == 0) sh[t / 32] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = 0.0f;
    for (int i = 0; i < RT / 32; ++i) r += sh[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}
inline float tg_max(float v, threadgroup float* sh, uint t) {
    v = simd_max(v);
    if (t % 32 == 0) sh[t / 32] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = 0.0f;
    for (int i = 0; i < RT / 32; ++i) r = max(r, sh[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}
inline float tg_maxs(float v, threadgroup float* sh, uint t) {   // signed maximum
    v = simd_max(v);
    if (t % 32 == 0) sh[t / 32] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = -INFINITY;
    for (int i = 0; i < RT / 32; ++i) r = max(r, sh[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}
// erf (Abramowitz & Stegun 7.1.26 has 1.5e-7 absolute error; this uses the W. J. Cody style rational form via
// the complementary function for |x| > 0.5, accurate to ~1e-7) -- Metal has no erf
inline float erf_f(float x) {
    const float ax = abs(x);
    if (ax < 0.5f) {
        const float z = x * x;
        return x * (1.1283791671f + z * (-0.3761263890f + z * (0.1128379167f + z * (-0.0268661706f + z * 0.0052239776f))));
    }
    const float t = 1.0f / (1.0f + 0.5f * ax);
    const float y = t * exp(-ax * ax - 1.26551223f + t * (1.00002368f + t * (0.37409196f + t * (0.09678418f +
                    t * (-0.18628806f + t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f +
                    t * (-0.82215223f + t * 0.17087277f)))))))));
    return x >= 0.0f ? 1.0f - y : y - 1.0f;
}
inline float gelu_erf(float x) { return 0.5f * x * (1.0f + erf_f(x * 0.7071067811865476f)); }

// Krea 2: mode 8: RMSNorm(x) * a[c] + b[c]  (a = (1 + norm scale) * (1 + modulation scale), b = shift)
//         mode 11: mode 7 times 1024 (rs / 1024): over 16384 keys a uniform softmax is 6e-5, at the fp16 subnormal edge
//         mode 9: x * sigmoid(a[row, c])   (gated attention)   mode 10: SiLU(x) * a[row, c]   (SwiGLU)
// rows_half: up to 12288 columns (Mage-Flow); rows_half64: up to 16384 (Krea 2 MLP); the same code.
// LO: write the fp16 rounding residual instead, times 1024 (A = hi + lo / 1024; only for the Krea precision diagnosis).
template <int RM, bool LO = false>
inline void rows_impl(device const float* X, device const float* a, device const float* b, device half* Y,
                      device float* rs, constant RowP& p, uint row, uint t, threadgroup float* sh) {
    const int C = int(p.C), n = (C + RT - 1) / RT;
    device const float* x = X + size_t(row) * C;
    float v[RM];
    for (int i = 0; i < n; ++i) { const int c = int(t) + i * RT; v[i] = c < C ? x[c] : 0.0f; }
    if (p.mode == 1u) {
        float s = 0.0f;
        for (int i = 0; i < n; ++i) s += v[i];
        const float mean = tg_sum(s, sh, t) / float(C);
        float q = 0.0f;
        for (int i = 0; i < n; ++i) { const int c = int(t) + i * RT; if (c < C) { const float d = v[i] - mean; q += d * d; } }
        const float inv = 1.0f / sqrt(tg_sum(q, sh, t) / float(C) + p.eps);
        for (int i = 0; i < n; ++i) { const int c = int(t) + i * RT; if (c < C) v[i] = (v[i] - mean) * inv * (1.0f + a[c]) + b[c]; }
    } else if (p.mode == 4u) {
        float q = 0.0f;
        for (int i = 0; i < n; ++i) q += v[i] * v[i];
        const float inv = rsqrt(tg_sum(q, sh, t) / float(C) + p.eps);
        for (int i = 0; i < n; ++i) { const int c = int(t) + i * RT; if (c < C) v[i] = v[i] * inv * a[c]; }
    } else if (p.mode == 2u) {
        for (int i = 0; i < n; ++i) {
            const float z = v[i];
            // tanh of a large argument is NaN in Metal (e^2u overflows: inf / inf); |u| >= 10 is +-1 in fp32 anyway
            const float u = clamp(0.7978845608028654f * (z + 0.044715f * z * z * z), -10.0f, 10.0f);
            v[i] = 0.5f * z * (1.0f + tanh(u));
        }
    } else if (p.mode == 3u) {
        for (int i = 0; i < n; ++i) v[i] = v[i] / (1.0f + exp(-v[i]));
    } else if (p.mode == 5u) {
        for (int i = 0; i < n; ++i) v[i] = gelu_erf(v[i]);
    } else if (p.mode == 6u) {                                   // channel attention: x * sigmoid(a[c])
        for (int i = 0; i < n; ++i) { const int c = int(t) + i * RT; if (c < C) v[i] *= 1.0f / (1.0f + exp(-a[c])); }
    } else if (p.mode == 7u || p.mode == 11u) {                                   // softmax(x * eps) over the row (eps = logit scale)
        float m = -INFINITY;
        for (int i = 0; i < n; ++i) { const int c = int(t) + i * RT; if (c < C) m = max(m, v[i] * p.eps); }
        m = tg_maxs(m, sh, t);
        float s = 0.0f;
        for (int i = 0; i < n; ++i) { const int c = int(t) + i * RT; v[i] = c < C ? exp(v[i] * p.eps - m) : 0.0f; s += v[i]; }
        const float inv = (p.mode == 11u ? 1024.0f : 1.0f) / tg_sum(s, sh, t);
        for (int i = 0; i < n; ++i) v[i] *= inv;
    } else if (p.mode == 8u) {
        float q = 0.0f;
        for (int i = 0; i < n; ++i) q += v[i] * v[i];
        const float inv = rsqrt(tg_sum(q, sh, t) / float(C) + p.eps);
        for (int i = 0; i < n; ++i) { const int c = int(t) + i * RT; if (c < C) v[i] = v[i] * inv * a[c] + b[c]; }
    } else if (p.mode == 9u) {
        device const float* g = a + size_t(row) * C;
        for (int i = 0; i < n; ++i) { const int c = int(t) + i * RT; if (c < C) v[i] *= 1.0f / (1.0f + exp(-g[c])); }
    } else if (p.mode == 10u) {
        device const float* u = a + size_t(row) * C;
        for (int i = 0; i < n; ++i) { const int c = int(t) + i * RT; if (c < C) v[i] = v[i] / (1.0f + exp(-v[i])) * u[c]; }
    }
    float m = 0.0f;
    for (int i = 0; i < n; ++i) m = max(m, abs(v[i]));
    const float sc = pow2_scale(tg_max(m, sh, t)), inv = 1.0f / sc;
    device half* y = Y + size_t(row) * C;
    if (LO) {
        for (int i = 0; i < n; ++i) {
            const int c = int(t) + i * RT;
            if (c < C) { const float z = v[i] * inv; y[c] = half((z - float(half(z))) * 1024.0f); }
        }
        if (t == 0) rs[row] = sc / 1024.0f;
        return;
    }
    for (int i = 0; i < n; ++i) { const int c = int(t) + i * RT; if (c < C) y[c] = half(v[i] * inv); }
    if (t == 0) rs[row] = p.mode == 11u ? sc / 1024.0f : sc;
}
kernel void rows_half(device const float* X [[buffer(0)]], device const float* a [[buffer(1)]],
                      device const float* b [[buffer(2)]], device half* Y [[buffer(3)]], device float* rs [[buffer(4)]],
                      constant RowP& p [[buffer(5)]], uint row [[threadgroup_position_in_grid]],
                      uint t [[thread_position_in_threadgroup]]) {
    threadgroup float sh[RT / 32];
    rows_impl<RMAX>(X, a, b, Y, rs, p, row, t, sh);
}
kernel void rows_half64(device const float* X [[buffer(0)]], device const float* a [[buffer(1)]],
                        device const float* b [[buffer(2)]], device half* Y [[buffer(3)]], device float* rs [[buffer(4)]],
                        constant RowP& p [[buffer(5)]], uint row [[threadgroup_position_in_grid]],
                        uint t [[thread_position_in_threadgroup]]) {
    threadgroup float sh[RT / 32];
    rows_impl<64>(X, a, b, Y, rs, p, row, t, sh);
}

// H[r, c] += g[c] * Y[r, c]   (gated residual of the double-stream block, fp32)
struct GateP { uint R, C; };
kernel void gate_add(device float* H [[buffer(0)]], device const float* g [[buffer(1)]], device const float* Y [[buffer(2)]],
                     constant GateP& p [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    const uint n = p.R * p.C / 4;
    if (gid >= n) return;
    const uint c = (gid * 4) % p.C;
    ((device float4*)H)[gid] += *(device const float4*)(g + c) * ((device const float4*)Y)[gid];
}

// q / k / v of both streams -> joint fp32 [H][T + Li][128] in the order [text, image]; per-head RMSNorm on q and k
// (weights wq / wk for the image stream, wqa / wka for text), RoPE on image q and k (adjacent pairs, cos / sin per image
// token and pair index), and the per-head maximum |x| (atomic, float bits of a non-negative number order as uint).
// One simdgroup per (joint token, head): lane l holds dims 4l .. 4l + 3.
struct PrepP { uint T, Li, H; float eps; };
kernel void qkv_prep(device const float* qi [[buffer(0)]], device const float* ki [[buffer(1)]], device const float* vi [[buffer(2)]],
                     device const float* qt [[buffer(3)]], device const float* kt [[buffer(4)]], device const float* vt [[buffer(5)]],
                     device const float* wq [[buffer(6)]], device const float* wk [[buffer(7)]],
                     device const float* wqa [[buffer(8)]], device const float* wka [[buffer(9)]],
                     device const float2* cs [[buffer(10)]], device float* J [[buffer(11)]],
                     device atomic_uint* mx [[buffer(12)]], constant PrepP& p [[buffer(13)]],
                     uint2 gp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint ln [[thread_index_in_simdgroup]]) {
    const uint H = p.H, Lj = p.T + p.Li, j = gp.y, h = gp.x * 8 + sg;
    if (h >= H || j >= Lj) return;
    const bool img = j >= p.T;
    const uint r = img ? j - p.T : j, d = ln * 4, D = H * 128;
    const size_t src = size_t(r) * D + h * 128 + d;
    float4 q = img ? *(device const float4*)(qi + src) : *(device const float4*)(qt + src);
    float4 k = img ? *(device const float4*)(ki + src) : *(device const float4*)(kt + src);
    const float4 v = img ? *(device const float4*)(vi + src) : *(device const float4*)(vt + src);
    q *= rsqrt(simd_sum(dot(q, q)) / 128.0f + p.eps) * *(device const float4*)((img ? wq : wqa) + d);
    k *= rsqrt(simd_sum(dot(k, k)) / 128.0f + p.eps) * *(device const float4*)((img ? wk : wka) + d);
    if (img) {
        const float2 c0 = cs[size_t(r) * 64 + ln * 2], c1 = cs[size_t(r) * 64 + ln * 2 + 1];
        q = float4(q.x * c0.x - q.y * c0.y, q.x * c0.y + q.y * c0.x, q.z * c1.x - q.w * c1.y, q.z * c1.y + q.w * c1.x);
        k = float4(k.x * c0.x - k.y * c0.y, k.x * c0.y + k.y * c0.x, k.z * c1.x - k.w * c1.y, k.z * c1.y + k.w * c1.x);
    }
    const size_t dst = (size_t(h) * Lj + j) * 128 + d, plane = size_t(H) * Lj * 128;
    *(device float4*)(J + dst) = q;
    *(device float4*)(J + plane + dst) = k;
    *(device float4*)(J + 2 * plane + dst) = v;
    const float mq = simd_max(max(max(abs(q.x), abs(q.y)), max(abs(q.z), abs(q.w))));
    const float mk = simd_max(max(max(abs(k.x), abs(k.y)), max(abs(k.z), abs(k.w))));
    const float mv = simd_max(max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w))));
    if (ln == 0) {
        atomic_fetch_max_explicit(&mx[h], as_type<uint>(mq), memory_order_relaxed);
        atomic_fetch_max_explicit(&mx[H + h], as_type<uint>(mk), memory_order_relaxed);
        atomic_fetch_max_explicit(&mx[2 * H + h], as_type<uint>(mv), memory_order_relaxed);
    }
}
// hs[3h + t] = 2^e of tensor t (q, k, v) of head h
kernel void head_scales(device const uint* mx [[buffer(0)]], device float* hs [[buffer(1)]], constant uint& H [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid >= 3 * H) return;
    const uint t = gid / H, h = gid % H;
    hs[3 * h + t] = pow2_scale(as_type<float>(mx[gid]));
}
// joint fp32 -> fp16 divided by the head's scale (q, k, v planes)
kernel void joint_half(device const float* J [[buffer(0)]], device const float* hs [[buffer(1)]], device half* Q [[buffer(2)]],
                       constant uint2& hl [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    const uint H = hl.x, Lj = hl.y, plane4 = H * Lj * 32;
    if (gid >= 3 * plane4) return;
    const uint t = gid / plane4, h = (gid % plane4) / (Lj * 32);
    ((device half4*)Q)[gid] = half4(((device const float4*)J)[gid] / hs[3 * h + t]);
}
kernel void zero_u32(device uint* x [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    if (gid < n) x[gid] = 0u;
}

// ================================================================================================ Mage-VAE decoder
// Feature maps are channels-last fp32 [h * w][C] (raster order), so 1x1 convolutions are GEMMs. 3x3 convolutions:
// im2col into fp16 with one power-of-two scale for the whole tensor (an im2col row mixes 9 pixels), then GEMM with
// OHWI weights flattened as (ky, kx, ci).
kernel void absmax_f32(device const float* x [[buffer(0)]], device atomic_uint* mx [[buffer(1)]], constant uint& n [[buffer(2)]],
                       uint gid [[thread_position_in_grid]], uint ln [[thread_index_in_simdgroup]]) {
    float m = 0.0f;
    for (uint i = gid; i < n; i += 65536u) m = max(m, abs(x[i]));
    m = simd_max(m);
    if (ln == 0) atomic_fetch_max_explicit(mx, as_type<uint>(m), memory_order_relaxed);
}
struct ConvP { uint h, w, C; uint pad; };
kernel void im2col3_half(device const float* X [[buffer(0)]], device const uint* mx [[buffer(1)]], device half* A [[buffer(2)]],
                         device float* rs [[buffer(3)]], constant ConvP& p [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    const uint P = p.h * p.w, C = p.C, K = 9 * C;
    if (gid >= P * K) return;
    const uint pix = gid / K, col = gid % K, tap = col / C, ci = col % C;
    const int y = int(pix / p.w) + int(tap / 3) - 1, x = int(pix % p.w) + int(tap % 3) - 1;
    const float sc = pow2_scale(as_type<float>(mx[0]));
    float v = 0.0f;
    if (y >= 0 && y < int(p.h) && x >= 0 && x < int(p.w)) v = X[(size_t(y) * p.w + x) * C + ci];
    A[gid] = half(v / sc);
    if (col == 0) rs[pix] = sc;
}
// GroupNorm (32 groups, eps 1e-6, affine): statistics per group in one threadgroup, then apply (+ optional SiLU)
struct GnP { uint P, C, G, silu; };
kernel void gn_stats(device const float* X [[buffer(0)]], device float* st [[buffer(1)]], constant GnP& p [[buffer(2)]],
                     uint g [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
    threadgroup float sh[RT / 32];
    const uint cg = p.C / p.G, n = p.P * cg;
    float s = 0.0f;
    for (uint i = t; i < n; i += RT) s += X[size_t(i / cg) * p.C + g * cg + i % cg];
    const float mean = tg_sum(s, sh, t) / float(n);
    float q = 0.0f;
    for (uint i = t; i < n; i += RT) { const float d = X[size_t(i / cg) * p.C + g * cg + i % cg] - mean; q += d * d; }
    const float var = tg_sum(q, sh, t) / float(n);
    if (t == 0) { st[2 * g] = mean; st[2 * g + 1] = 1.0f / sqrt(var + 1e-6f); }
}
kernel void gn_apply(device const float* X [[buffer(0)]], device const float* st [[buffer(1)]], device const float* ga [[buffer(2)]],
                     device const float* be [[buffer(3)]], device float* Y [[buffer(4)]], constant GnP& p [[buffer(5)]],
                     uint gid [[thread_position_in_grid]]) {
    if (gid >= p.P * p.C) return;
    const uint c = gid % p.C, g = c / (p.C / p.G);
    float v = (X[gid] - st[2 * g]) * st[2 * g + 1] * ga[c] + be[c];
    if (p.silu) v = v / (1.0f + exp(-v));
    Y[gid] = v;
}
// depthwise 3x3 (padding 1) + bias, then GELU (erf); weights [C][9] as (ky, kx)
kernel void dwconv3_gelu(device const float* X [[buffer(0)]], device const float* w [[buffer(1)]], device const float* b [[buffer(2)]],
                         device float* Y [[buffer(3)]], constant ConvP& p [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= p.h * p.w * p.C) return;
    const uint c = gid % p.C, pix = gid / p.C;
    const int y0 = int(pix / p.w), x0 = int(pix % p.w);
    float s = b[c];
    for (int ky = 0; ky < 3; ++ky)
        for (int kx = 0; kx < 3; ++kx) {
            const int y = y0 + ky - 1, x = x0 + kx - 1;
            if (y >= 0 && y < int(p.h) && x >= 0 && x < int(p.w)) s += X[(size_t(y) * p.w + x) * p.C + c] * w[c * 9 + ky * 3 + kx];
        }
    Y[gid] = gelu_erf(s);
}
// column mean over pixels (adaptive average pool to 1x1)
kernel void col_mean(device const float* X [[buffer(0)]], device float* m [[buffer(1)]], constant uint2& pc [[buffer(2)]],
                     uint c [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
    threadgroup float sh[RT / 32];
    float s = 0.0f;
    for (uint i = t; i < pc.x; i += RT) s += X[size_t(i) * pc.y + c];
    s = tg_sum(s, sh, t);
    if (t == 0) m[c] = s / float(pc.x);
}
// raster [h*w][C] <-> patch-major [patches][d*d][C] (AttnBlock patches of d x d pixels; h, w multiples of d)
struct PatchP { uint h, w, C, d; };
kernel void patch_gather(device const float* X [[buffer(0)]], device float* Y [[buffer(1)]], constant PatchP& p [[buffer(2)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= p.h * p.w * p.C) return;
    const uint c = gid % p.C, q = gid / p.C, dd = p.d * p.d, patch = q / dd, i = q % dd, npw = p.w / p.d;
    const uint y = (patch / npw) * p.d + i / p.d, x = (patch % npw) * p.d + i % p.d;
    Y[gid] = X[(size_t(y) * p.w + x) * p.C + c];
}
kernel void patch_scatter_add(device float* X [[buffer(0)]], device const float* Y [[buffer(1)]], constant PatchP& p [[buffer(2)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid >= p.h * p.w * p.C) return;
    const uint c = gid % p.C, q = gid / p.C, dd = p.d * p.d, patch = q / dd, i = q % dd, npw = p.w / p.d;
    const uint y = (patch / npw) * p.d + i / p.d, x = (patch % npw) * p.d + i % p.d;
    X[(size_t(y) * p.w + x) * p.C + c] += Y[gid];
}
// V [N][C] fp32 -> V^T [C][N] fp16 divided by one power of two (mx), for P.V as a GEMM
kernel void transpose_half(device const float* V [[buffer(0)]], device const uint* mx [[buffer(1)]], device half* T [[buffer(2)]],
                           constant uint2& nc [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= nc.x * nc.y) return;
    const uint n = gid / nc.y, c = gid % nc.y;
    T[size_t(c) * nc.x + n] = half(V[gid] / pow2_scale(as_type<float>(mx[0])));
}
kernel void fill_scale(device const uint* mx [[buffer(0)]], device float* rs [[buffer(1)]], constant uint& n [[buffer(2)]],
                       uint gid [[thread_position_in_grid]]) {
    if (gid < n) rs[gid] = pow2_scale(as_type<float>(mx[0]));
}

// Per-pixel decoder head (DConv denoiser x-pathway at t = 0, zero noise): for pixel p of patch L
//   feat = [0, 0, 0, yx[L][j * 256 + p] (j < 32), dct[p][0..63]]  -> x_embedder (99 -> 32)
//   x = input_proj(x); c = ce[L][p * 32 .. + 32]
//   3 x { shift, scale, gate = W96 . SiLU(c) + b96;  h = LN(x) * w + b, * (1 + scale) + shift;
//         x += gate * (W2 . SiLU(W1 . h + b1) + b2) }
//   rgb = W3 . (RMSNorm(x) * wn) + b3, clamp(-1, 1), 127.5 * (v + 1) truncated to uint8 (as .byte())
// Weights in one buffer, offsets below.
constant constexpr uint NX_EMB = 0, NX_EMBB = NX_EMB + 32 * 99, NX_IN = NX_EMBB + 32, NX_INB = NX_IN + 32 * 32,
                        NX_BLK = NX_INB + 32, NX_BLKSZ = 32 + 32 + 32 * 32 + 32 + 32 * 32 + 32 + 96 * 32 + 96,
                        NX_FN = NX_BLK + 3 * NX_BLKSZ, NX_FL = NX_FN + 32, NX_FLB = NX_FL + 3 * 32, NX_TOTAL = NX_FLB + 3;
struct PxP { uint h, w, ps; uint pad; };
kernel void nerf_px(device const float* yx [[buffer(0)]], device const float* ce [[buffer(1)]], device const float* W [[buffer(2)]],
                    device const float* dct [[buffer(3)]], device float* rgbf [[buffer(4)]], device uchar* rgb8 [[buffer(5)]],
                    constant PxP& p [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
    const uint dd = p.ps * p.ps, npw = p.w / p.ps;
    if (gid >= p.h * p.w) return;
    const uint L = gid / dd, pp = gid % dd;
    float f[35 + 64];
    f[0] = f[1] = f[2] = 0.0f;
    for (int j = 0; j < 32; ++j) f[3 + j] = yx[size_t(L) * 32 * dd + j * dd + pp];
    for (int j = 0; j < 64; ++j) f[35 + j] = dct[pp * 64 + j];
    float x[32], h[32], c[32], s[32];
    for (int o = 0; o < 32; ++o) {
        float a = W[NX_EMBB + o];
        for (int i = 0; i < 99; ++i) a += W[NX_EMB + o * 99 + i] * f[i];
        h[o] = a;
    }
    for (int o = 0; o < 32; ++o) {
        float a = W[NX_INB + o];
        for (int i = 0; i < 32; ++i) a += W[NX_IN + o * 32 + i] * h[i];
        x[o] = a;
    }
    for (int i = 0; i < 32; ++i) { const float v = ce[size_t(L) * dd * 32 + pp * 32 + i]; c[i] = v / (1.0f + exp(-v)); }
    for (int b = 0; b < 3; ++b) {
        device const float* B = W + NX_BLK + b * NX_BLKSZ;
        device const float* lnw = B; device const float* lnb = B + 32;
        device const float* W1 = B + 64; device const float* b1 = W1 + 1024;
        device const float* W2 = b1 + 32; device const float* b2 = W2 + 1024;
        device const float* Wa = b2 + 32; device const float* ba = Wa + 96 * 32;
        float mean = 0.0f;
        for (int i = 0; i < 32; ++i) mean += x[i];
        mean /= 32.0f;
        float var = 0.0f;
        for (int i = 0; i < 32; ++i) { const float d = x[i] - mean; var += d * d; }
        const float inv = 1.0f / sqrt(var / 32.0f + 1e-6f);
        for (int o = 0; o < 32; ++o) {
            float sh = ba[o], sc = ba[32 + o];
            for (int i = 0; i < 32; ++i) { sh += Wa[o * 32 + i] * c[i]; sc += Wa[(32 + o) * 32 + i] * c[i]; }
            h[o] = ((x[o] - mean) * inv * lnw[o] + lnb[o]) * (1.0f + sc) + sh;
        }
        for (int o = 0; o < 32; ++o) {
            float a = b1[o];
            for (int i = 0; i < 32; ++i) a += W1[o * 32 + i] * h[i];
            s[o] = a / (1.0f + exp(-a));
        }
        for (int o = 0; o < 32; ++o) {
            float a = b2[o], g = ba[64 + o];
            for (int i = 0; i < 32; ++i) { a += W2[o * 32 + i] * s[i]; g += Wa[(64 + o) * 32 + i] * c[i]; }
            h[o] = g * a;
        }
        for (int o = 0; o < 32; ++o) x[o] += h[o];
    }
    float q = 0.0f;
    for (int i = 0; i < 32; ++i) q += x[i] * x[i];
    const float r = rsqrt(q / 32.0f + 1e-6f);
    const uint y = (L / npw) * p.ps + pp / p.ps, xx = (L % npw) * p.ps + pp % p.ps;
    for (int o = 0; o < 3; ++o) {
        float a = W[NX_FLB + o];
        for (int i = 0; i < 32; ++i) a += W[NX_FL + o * 32 + i] * (x[i] * r * W[NX_FN + i]);
        const size_t at = (size_t(y) * p.w + xx) * 3 + o;
        rgbf[at] = a;
        rgb8[at] = uchar(127.5f * (clamp(a, -1.0f, 1.0f) + 1.0f));
    }
}
// X fp32 -> fp16 divided by one power of two (mx); rs[i] *= that power of two (second operand scale into the GEMM epilogue)
kernel void scale_half(device const float* X [[buffer(0)]], device const uint* mx [[buffer(1)]], device half* Y [[buffer(2)]],
                       constant uint& n [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    if (gid < n) Y[gid] = half(X[gid] / pow2_scale(as_type<float>(mx[0])));
}
kernel void rs_mul(device float* rs [[buffer(0)]], device const uint* mx [[buffer(1)]], constant uint& n [[buffer(2)]],
                   uint gid [[thread_position_in_grid]]) {
    if (gid < n) rs[gid] *= pow2_scale(as_type<float>(mx[0]));
}

// ================================================================================================ Krea 2 DiT
// Single-stream DiT, 28 blocks, D 6144, GQA 48 / 12 heads x 128, gated attention, SwiGLU, RMSNorm (scale + 1),
// text fusion (2 layer-wise + 2 refiner blocks, 20 heads). Same number design as Mage-Flow: fp32 residual and
// norms, fp16 GEMM operands with a power-of-two scale per row, fp32 accumulation; attention q / k / v in fp16
// with one power-of-two scale per head.

// MLX affine 4-bit (8 values per U32 word, low nibble first) -> fp16 through bf16, as deq8_half
kernel void deq4_half(device const uint* q [[buffer(0)]], device const ushort* s [[buffer(1)]],
                      device const ushort* b [[buffer(2)]], device half* w [[buffer(3)]], constant DeqP& p [[buffer(4)]],
                      uint gid [[thread_position_in_grid]]) {
    const uint words = p.K / 8;
    if (gid >= p.N * words) return;
    const uint n = gid / words, c0 = (gid % words) * 8, g = n * (p.K / p.G) + c0 / p.G;
    const float sc = bf16f(s[g]), bi = bf16f(b[g]);
    const uint u = q[gid];
    half4 o0, o1;
    for (int i = 0; i < 4; ++i) {
        o0[i] = half(round_bf16(sc * float((u >> (4 * i)) & 0xFu) + bi));
        o1[i] = half(round_bf16(sc * float((u >> (4 * (i + 4))) & 0xFu) + bi));
    }
    *(device half4*)(w + size_t(n) * p.K + c0) = o0;
    *(device half4*)(w + size_t(n) * p.K + c0 + 4) = o1;
}

// Modulation of one block from the shared vector tv [6D] (tproj output) and the block's lin [6D]:
// out = [a_pre, b_pre, g_pre, a_post, b_post, g_post], a = (1 + norm scale) * (1 + mod scale) (norm weights are
// stored as 1 + scale already: npre, npost).
kernel void kmod_prep(device const float* tv [[buffer(0)]], device const float* lin [[buffer(1)]],
                      device const float* npre [[buffer(2)]], device const float* npost [[buffer(3)]],
                      device float* out [[buffer(4)]], constant uint& D [[buffer(5)]], uint c [[thread_position_in_grid]]) {
    if (c >= D) return;
    const float m0 = tv[c] + lin[c], m1 = tv[D + c] + lin[D + c], m2 = tv[2 * D + c] + lin[2 * D + c];
    const float m3 = tv[3 * D + c] + lin[3 * D + c], m4 = tv[4 * D + c] + lin[4 * D + c], m5 = tv[5 * D + c] + lin[5 * D + c];
    out[c] = npre[c] * (1.0f + m0);  out[D + c] = m1;      out[2 * D + c] = m2;
    out[3 * D + c] = npost[c] * (1.0f + m3); out[4 * D + c] = m4; out[5 * D + c] = m5;
}
// Last layer: t [D] (tmlp output) + lin [2][D] -> a = (1 + norm scale) * (1 + scale), b = shift
kernel void klast_prep(device const float* t [[buffer(0)]], device const float* lin [[buffer(1)]],
                       device const float* nw [[buffer(2)]], device float* out [[buffer(3)]], constant uint& D [[buffer(4)]],
                       uint c [[thread_position_in_grid]]) {
    if (c >= D) return;
    out[c] = nw[c] * (1.0f + t[c] + lin[c]);
    out[D + c] = t[c] + lin[D + c];
}

// q [L][Hq*128], k / v [L][Hk*128] (fp32, token-major) -> planes P = [Hq q | Hk k | Hk v] x [L][128] fp32; per-head
// RMSNorm (eps 1e-5) on q and k with weights wq / wk (1 + scale), RoPE on adjacent pairs with cs [L][64] (cos, sin)
// when rope != 0, and the per-plane maximum |x| (atomic). One simdgroup per (token, q-or-k head).
struct KPrepP { uint L, Hq, Hk, rope; float eps; };
kernel void kqk_prep(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]],
                     device const float* wq [[buffer(3)]], device const float* wk [[buffer(4)]],
                     device const float2* cs [[buffer(5)]], device float* P [[buffer(6)]], device atomic_uint* mx [[buffer(7)]],
                     constant KPrepP& p [[buffer(8)]], uint2 gp [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    const uint j = gp.y, h = gp.x * 8 + sg, L = p.L;
    if (h >= p.Hq + p.Hk || j >= L) return;
    const bool isq = h < p.Hq;
    const uint hh = isq ? h : h - p.Hq, d = ln * 4, W = (isq ? p.Hq : p.Hk) * 128;
    float4 x = *(device const float4*)((isq ? q : k) + size_t(j) * W + hh * 128 + d);
    x *= rsqrt(simd_sum(dot(x, x)) / 128.0f + p.eps) * *(device const float4*)((isq ? wq : wk) + d);
    if (p.rope) {
        const float2 c0 = cs[size_t(j) * 64 + ln * 2], c1 = cs[size_t(j) * 64 + ln * 2 + 1];
        x = float4(x.x * c0.x - x.y * c0.y, x.x * c0.y + x.y * c0.x, x.z * c1.x - x.w * c1.y, x.z * c1.y + x.w * c1.x);
    }
    *(device float4*)(P + (size_t(h) * L + j) * 128 + d) = x;
    const float m = simd_max(max(max(abs(x.x), abs(x.y)), max(abs(x.z), abs(x.w))));
    if (ln == 0) atomic_fetch_max_explicit(&mx[h], as_type<uint>(m), memory_order_relaxed);
    if (!isq) {
        const float4 vv = *(device const float4*)(v + size_t(j) * W + hh * 128 + d);
        *(device float4*)(P + (size_t(p.Hq + p.Hk + hh) * L + j) * 128 + d) = vv;
        const float mv = simd_max(max(max(abs(vv.x), abs(vv.y)), max(abs(vv.z), abs(vv.w))));
        if (ln == 0) atomic_fetch_max_explicit(&mx[p.Hq + p.Hk + hh], as_type<uint>(mv), memory_order_relaxed);
    }
}
kernel void pow2s(device const uint* mx [[buffer(0)]], device float* hs [[buffer(1)]], constant uint& n [[buffer(2)]],
                  uint gid [[thread_position_in_grid]]) {
    if (gid < n) hs[gid] = pow2_scale(as_type<float>(mx[gid]));
}
// planes fp32 [P][L][128] -> fp16 divided by the plane's scale
kernel void planes_half(device const float* J [[buffer(0)]], device const float* hs [[buffer(1)]], device half* Y [[buffer(2)]],
                        constant uint2& pl [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    const uint P = pl.x, L = pl.y;
    if (gid >= P * L * 32) return;
    ((device half4*)Y)[gid] = half4(((device const float4*)J)[gid] / hs[gid / (L * 32)]);
}

// GQA flash attention, fp16 planes Q [Hq][L][128], K / V [Hk][L][128] (q head h uses kv head h / (Hq / Hk)), scales
// hs [Hq + 2 Hk] (q heads, k heads, v heads), output O fp32 token-major [L][Hq * 128]. Same algorithm as attn16_impl.
struct AttnGP { uint L, Hq, Hk; float scale; };
// PV: element type of the P and V tiles in P * V (half: production; float: precision diagnosis).
// KT: element type of Q and K in Q * K^T (half: planes divided by hs; float: the fp32 planes, no scale).
template <int NSG, int BK, typename PV, typename KT>
inline void attn16g_impl(device const KT* Q, device const KT* Kx, device const half* Vx, device const float* hs,
                         device float* O, constant AttnGP& p, threadgroup KT* Ks, threadgroup half* Vs,
                         uint2 tg, uint sg, uint ln, uint tid) {
    constexpr int D = 128, LDK = D + 8, NT = NSG * 32, CH = BK * D / 8;
    const int L = int(p.L), Hq = int(p.Hq), Hk = int(p.Hk), h = int(tg.y), kh = h / (Hq / Hk);
    const int qrow = int(tg.x) * NSG * 8 + int(sg) * 8;
    const int qid = int(ln) / 4, fm = (qid & 4) + ((int(ln) / 2) % 4), fn = (qid & 2) * 2 + (int(ln) % 2) * 2;
    device const KT* Qh = Q + size_t(h) * L * D;
    device const KT* Kh = Kx + size_t(kh) * L * D;
    device const half* Vh = Vx + size_t(kh) * L * D;
    const float sc = p.scale * (sizeof(KT) == 2 ? hs[h] * hs[Hq + kh] : 1.0f) * 1.4426950408889634f;
    simdgroup_matrix<KT, 8, 8> qf[D / 8];
    {
        device const KT* qr = Qh + size_t(min(qrow + fm, L - 1)) * D + fn;
        for (int i = 0; i < D / 8; ++i) reinterpret_cast<thread vec<KT, 2>&>(qf[i].thread_elements()) = *(device const vec<KT, 2>*)(qr + i * 8);
    }
    simdgroup_matrix<float, 8, 8> of[D / 8];
    for (int i = 0; i < D / 8; ++i) of[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float mrow = -1e30f, lrow = 0.0f;
    for (int k0 = 0; k0 < L; k0 += BK) {
        for (int c = int(tid); c < CH; c += NT) {
            const int r = c / (D / 8), dc = (c % (D / 8)) * 8, gk = min(k0 + r, L - 1);
            *(threadgroup uint4*)(Ks + r * LDK + dc) = *(device const uint4*)(Kh + size_t(gk) * D + dc);
            if (sizeof(KT) == 4)                                   // 8 elements are 32 bytes in fp32
                *(threadgroup uint4*)(Ks + r * LDK + dc + 4) = *(device const uint4*)(Kh + size_t(gk) * D + dc + 4);
            *(threadgroup uint4*)(Vs + r * LDK + dc) = *(device const uint4*)(Vh + size_t(gk) * D + dc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float, 8, 8> s[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) {
            s[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            threadgroup const KT* kr = Ks + (kb * 8 + fn) * LDK + fm;
            for (int i = 0; i < D / 8; ++i) {
                simdgroup_matrix<KT, 8, 8> kf;
                reinterpret_cast<thread vec<KT, 2>&>(kf.thread_elements()) = vec<KT, 2>(kr[i * 8], kr[i * 8 + LDK]);
                simdgroup_multiply_accumulate(s[kb], qf[i], kf, s[kb]);
            }
        }
        float mx = -1e30f;
        float2 sv[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) {
            const auto e = s[kb].thread_elements();
            const int key = k0 + kb * 8 + fn;
            sv[kb] = float2(key < L ? e[0] * sc : -1e30f, key + 1 < L ? e[1] * sc : -1e30f);
            mx = max(mx, max(sv[kb].x, sv[kb].y));
        }
        mx = max(mx, simd_shuffle_xor(mx, 1));
        mx = max(mx, simd_shuffle_xor(mx, 8));
        const float mnew = max(mrow, mx), alpha = exp2(mrow - mnew);
        float sum = 0.0f;
        simdgroup_matrix<PV, 8, 8> pf[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) {
            const float2 pr = exp2(sv[kb] - mnew);
            sum += pr.x + pr.y;
            reinterpret_cast<thread vec<PV, 2>&>(pf[kb].thread_elements()) = vec<PV, 2>(pr);
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 8);
        lrow = lrow * alpha + sum;
        mrow = mnew;
        for (int d = 0; d < D / 8; ++d) {
            reinterpret_cast<thread float2&>(of[d].thread_elements()) *= alpha;
            for (int kb = 0; kb < BK / 8; ++kb) {
                simdgroup_matrix<PV, 8, 8> vf;
                reinterpret_cast<thread vec<PV, 2>&>(vf.thread_elements()) =
                    vec<PV, 2>(*(threadgroup const half2*)(Vs + (kb * 8 + fm) * LDK + d * 8 + fn));
                simdgroup_multiply_accumulate(of[d], pf[kb], vf, of[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int row = qrow + fm;
    if (row >= L) return;
    const float f = hs[Hq + Hk + kh] / lrow;
    device float* orow = O + size_t(row) * Hq * D + h * D + fn;
    for (int d = 0; d < D / 8; ++d) {
        const auto e = of[d].thread_elements();
        *(device float2*)(orow + d * 8) = float2(e[0], e[1]) * f;
    }
}
kernel void attn16g_s8k32(device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]],
                          device const half* V [[buffer(2)]], device const float* hs [[buffer(3)]],
                          device float* O [[buffer(4)]], constant AttnGP& p [[buffer(5)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint ln [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half Ks[32 * 136];
    threadgroup half Vs[32 * 136];
    attn16g_impl<8, 32, half, half>(Q, K, V, hs, O, p, Ks, Vs, tg, sg, ln, tid);
}
// ---- Krea precision diagnosis only (--diag-krea-dit), not used by the pipeline ----
kernel void attn16g_pv32(device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]],
                         device const half* V [[buffer(2)]], device const float* hs [[buffer(3)]],
                         device float* O [[buffer(4)]], constant AttnGP& p [[buffer(5)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint ln [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half Ks[32 * 136];
    threadgroup half Vs[32 * 136];
    attn16g_impl<8, 32, float, half>(Q, K, V, hs, O, p, Ks, Vs, tg, sg, ln, tid);
}
// Whole attention in fp32 from the fp32 planes P = [Hq q | Hk k | Hk v] x [L][128]; heads h0 .. h0 + 7 per dispatch.
struct AttnG32P { uint L, Hq, Hk; float scale; };
kernel void attng_f32(device const float* P [[buffer(0)]], device float* O [[buffer(1)]], constant AttnG32P& p [[buffer(2)]],
                      constant uint& h0 [[buffer(3)]], uint r [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    const uint h = h0 + sg, L = p.L, d = ln * 4;
    if (h >= p.Hq || r >= L) return;
    const uint kh = h / (p.Hq / p.Hk);
    device const float* Kp = P + size_t(p.Hq + kh) * L * 128;
    device const float* Vp = P + size_t(p.Hq + p.Hk + kh) * L * 128;
    const float4 q = *(device const float4*)(P + (size_t(h) * L + r) * 128 + d);
    float m = -INFINITY, l = 0.0f;
    float4 acc = 0.0f;
    for (uint j = 0; j < L; ++j) {
        const float s = simd_sum(dot(q, *(device const float4*)(Kp + size_t(j) * 128 + d))) * p.scale;
        const float mn = max(m, s), a = exp(m - mn), e = exp(s - mn);
        l = l * a + e;
        acc = acc * a + e * *(device const float4*)(Vp + size_t(j) * 128 + d);
        m = mn;
    }
    *(device float4*)(O + size_t(r) * p.Hq * 128 + h * 128 + d) = acc / l;
}
kernel void rows_lo64(device const float* X [[buffer(0)]], device const float* a [[buffer(1)]],
                      device const float* b [[buffer(2)]], device half* Y [[buffer(3)]], device float* rs [[buffer(4)]],
                      constant RowP& p [[buffer(5)]], uint row [[threadgroup_position_in_grid]],
                      uint t [[thread_position_in_threadgroup]]) {
    threadgroup float sh[RT / 32];
    rows_impl<64, true>(X, a, b, Y, rs, p, row, t, sh);
}

// Small fp32 attention for the text fusion: planes P = [H q | H k | H v] x [R][128] (fp32, from kqk_prep), query row r
// attends keys [g0, g0 + S) with g0 = (r / S) * S (S = 12: across the encoder layers of one token; S = T: the refiner
// over the text tokens). Output O [R][H * 128]. One simdgroup per (row, head); online softmax in fp32.
struct AttnSP { uint R, H, S; float scale; };
kernel void attn_grp_f32(device const float* P [[buffer(0)]], device float* O [[buffer(1)]], constant AttnSP& p [[buffer(2)]],
                         uint2 gp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint ln [[thread_index_in_simdgroup]]) {
    const uint r = gp.y, h = gp.x * 8 + sg, R = p.R, H = p.H;
    if (h >= H || r >= R) return;
    const uint d = ln * 4, g0 = (r / p.S) * p.S, g1 = min(g0 + p.S, R);
    device const float* Qp = P + size_t(h) * R * 128;
    device const float* Kp = P + size_t(H + h) * R * 128;
    device const float* Vp = P + size_t(2 * H + h) * R * 128;
    const float4 q = *(device const float4*)(Qp + size_t(r) * 128 + d);
    float m = -INFINITY, l = 0.0f;
    float4 acc = 0.0f;
    for (uint j = g0; j < g1; ++j) {
        const float s = simd_sum(dot(q, *(device const float4*)(Kp + size_t(j) * 128 + d))) * p.scale;
        const float mn = max(m, s), a = exp(m - mn), e = exp(s - mn);
        l = l * a + e;
        acc = acc * a + e * *(device const float4*)(Vp + size_t(j) * 128 + d);
        m = mn;
    }
    *(device float4*)(O + size_t(r) * H * 128 + h * 128 + d) = acc / l;
}

// projector Linear(12 -> 1, no bias) over the encoder-layer axis: Y[l][d] = sum_n w[n] * X[l * N + n][d]
kernel void proj_layers(device const float* X [[buffer(0)]], device const float* w [[buffer(1)]], device float* Y [[buffer(2)]],
                        constant uint3& p [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    const uint T = p.x, N = p.y, D = p.z;
    if (gid >= T * D) return;
    const uint l = gid / D, dd = gid % D;
    float s = 0.0f;
    for (uint n = 0; n < N; ++n) s += w[n] * X[(size_t(l) * N + n) * D + dd];
    Y[gid] = s;
}
// x += c * y  (scheduler step, fp32)
kernel void axpy_f32(device float* x [[buffer(0)]], device const float* y [[buffer(1)]], constant float2& cn [[buffer(2)]],
                     uint gid [[thread_position_in_grid]]) {
    if (gid < uint(cn.y)) x[gid] += cn.x * y[gid];
}

// Q * K^T in fp32 (Q and K from the fp32 planes), P * V in fp16
kernel void attn16g_qk32(device const float* Q [[buffer(0)]], device const float* K [[buffer(1)]],
                         device const half* V [[buffer(2)]], device const float* hs [[buffer(3)]],
                         device float* O [[buffer(4)]], constant AttnGP& p [[buffer(5)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint ln [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float Ks[32 * 136];
    threadgroup half Vs[32 * 136];
    attn16g_impl<8, 32, half, float>(Q, K, V, hs, O, p, Ks, Vs, tg, sg, ln, tid);
}

// Key centering: K[j] -= mean over j, per kv head. Softmax over the keys does not change when every logit of a row
// moves by the same amount, and q . (k_j - c) = q . k_j - q . c does exactly that, so the result is mathematically
// the same. What changes is rounding: a component shared by all keys no longer eats the 11 bits of fp16 (q and k).
// Rewrites the plane maximum of the head. One threadgroup of 256 per kv head.
kernel void kcenter(device float4* P [[buffer(0)]], device uint* mx [[buffer(1)]], constant uint3& lh [[buffer(2)]],
                    uint h [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint ln [[thread_index_in_simdgroup]]) {
    threadgroup float4 S[8 * 32];
    const uint L = lh.x, Hq = lh.y;
    device float4* K = P + size_t(Hq + h) * L * 32;
    float4 s = 0.0f;
    for (uint j = sg; j < L; j += 8) s += K[size_t(j) * 32 + ln];
    S[sg * 32 + ln] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 c = 0.0f;
    for (uint i = 0; i < 8; ++i) c += S[i * 32 + ln];
    c /= float(L);
    float4 m = 0.0f;
    for (uint j = sg; j < L; j += 8) {
        const float4 v = K[size_t(j) * 32 + ln] - c;
        K[size_t(j) * 32 + ln] = v;
        m = max(m, abs(v));
    }
    const float ms = simd_max(max(max(m.x, m.y), max(m.z, m.w)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ln == 0) S[sg] = float4(ms);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && ln == 0) {
        float a = 0.0f;
        for (uint i = 0; i < 8; ++i) a = max(a, S[i].x);
        mx[Hq + h] = as_type<uint>(a);
    }
}

// ================================================================================================ Qwen-Image VAE
// Decoder of Krea 2 for ONE image: a causal 3D convolution on the first frame only sees its last time slice, so every
// layer is a 2D convolution = im2col + GEMM. States are fp32 [pixels][C]; a convolution runs in bands of rows.
// Band of the im2col operand, fp16 with one power-of-two scale: A[pixel][K], columns tap * C + c (tap = 3 ky + kx), zeros
// outside the image and in the padding columns >= taps * C. up = 2: the input is read through a nearest 2x upsampling.
struct KColP { uint h, w, C, K, y0, rows, up, taps; };
kernel void kvae_col(device const float* X [[buffer(0)]], device const uint* mx [[buffer(1)]], device half4* A [[buffer(2)]],
                     constant KColP& p [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    const uint K4 = p.K / 4;
    if (gid >= p.rows * p.w * K4) return;
    const uint pix = gid / K4, col = (gid % K4) * 4, tap = col / p.C, ci = col - tap * p.C;
    float4 v = 0.0f;
    if (tap < p.taps) {
        int y = int(p.y0 + pix / p.w), x = int(pix % p.w);
        if (p.taps == 9) { y += int(tap / 3) - 1; x += int(tap % 3) - 1; }
        if (y >= 0 && y < int(p.h) && x >= 0 && x < int(p.w))
            v = *(device const float4*)(X + (size_t(uint(y) / p.up) * (p.w / p.up) + uint(x) / p.up) * p.C + ci);
    }
    A[gid] = half4(v / pow2_scale(as_type<float>(mx[0])));
}
// x / max(|x|, 1e-12) * sqrt(C) * gamma[c] over the channels of a pixel, + SiLU. One simdgroup per pixel; Y may be X.
struct KNormP { uint P, C, silu, pad; };
kernel void kvae_norm(device const float4* X [[buffer(0)]], device const float4* g [[buffer(1)]], device float4* Y [[buffer(2)]],
                      constant KNormP& p [[buffer(3)]], uint tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    const uint pix = tg * 8 + sg, C4 = p.C / 4;
    if (pix >= p.P) return;
    device const float4* x = X + size_t(pix) * C4;
    float s = 0.0f;
    for (uint c = ln; c < C4; c += 32) s += dot(x[c], x[c]);
    s = sqrt(float(p.C)) / max(sqrt(simd_sum(s)), 1e-12f);
    for (uint c = ln; c < C4; c += 32) {
        float4 v = x[c] * s * g[c];
        if (p.silu) v = v / (1.0f + exp(-v));
        Y[size_t(pix) * C4 + c] = v;
    }
}
// X[row][c] -= m[c]
kernel void kvae_sub(device float* X [[buffer(0)]], device const float* m [[buffer(1)]], constant uint2& pc [[buffer(2)]],
                     uint gid [[thread_position_in_grid]]) {
    if (gid < pc.x * pc.y) X[gid] -= m[gid % pc.y];
}
