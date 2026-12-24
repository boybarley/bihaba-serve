// DBagah kernels — verification of a draft block: up to 8 rows times a 4-bit MLX-affine matrix (group 64).
// Created by Boy Barley (Bihaba — Team Pasai Aceh)
//
// The old kernel (qwen35 qmm_4b_mma8) dequantizes a 32x64 weight tile into threadgroup memory, waits on two barriers and
// loads one x tile per matrix product. Here nothing goes through threadgroup memory: every lane builds its two elements
// of each 8x8 operand in registers. A product C = sum_k W[n,k] X[m,k] does not depend on the order of k, so the 128
// columns of a step are dealt to 16 matrix products in an order where one lane needs 32 CONSECUTIVE codes of one weight
// row (one uint4 load, one scale and bias) and 16 consecutive x values of two token rows. (The reordering idea is also
// in MLX's qmv_mma, MIT license; this is an independent kernel with fp16 operands.)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct QP { int M, K, N; };
inline float bf(ushort v) { return as_type<float>(uint(v) << 16); }

// T: operand type (half / float), TN: weight tiles of 8 rows per simdgroup (they share the x loads)
template <typename T, int TN>
inline void vq4_impl(device const half* x, device const uint* w, device const ushort* sc, device const ushort* bi,
                     device half* out, constant QP& p, int n0, uint ln) {
    const int qid = int(ln) / 4, fm = (qid & 4) + ((int(ln) / 2) % 4), fn = (qid & 2) * 2 + (int(ln) % 2) * 2;
    const int K = p.K, M = p.M, N = p.N;
    const size_t KW = size_t(K / 8), KG = size_t(K / 64);
    device const half* x0 = x + size_t(fn < M ? fn : 0) * K + 16 * fm;
    device const half* x1 = x + size_t(fn + 1 < M ? fn + 1 : 0) * K + 16 * fm;
    const half z0 = fn < M ? 1.0h : 0.0h, z1 = fn + 1 < M ? 1.0h : 0.0h;
    simdgroup_matrix<float, 8, 8> C[TN];
#pragma unroll
    for (int t = 0; t < TN; ++t) C[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int k = 0; k < K; k += 128) {
        half4 a0[4], a1[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            a0[i] = *(device const half4*)(x0 + k + 4 * i) * z0;
            a1[i] = *(device const half4*)(x1 + k + 4 * i) * z1;
        }
        uint4 q[TN];
        T s[TN], b[TN];
#pragma unroll
        for (int t = 0; t < TN; ++t) {
            const size_t n = size_t(min(n0 + 8 * t + fm, N - 1)), g = n * KG + size_t((k + 16 * fn) / 64);
            q[t] = *(device const uint4*)(w + n * KW + size_t((k + 16 * fn) / 8));
            s[t] = T(bf(sc[g])); b[t] = T(bf(bi[g]));
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            simdgroup_matrix<T, 8, 8> X;
            reinterpret_cast<thread vec<T, 2>&>(X.thread_elements()) = vec<T, 2>(T(a0[i / 4][i % 4]), T(a1[i / 4][i % 4]));
#pragma unroll
            for (int t = 0; t < TN; ++t) {
                simdgroup_matrix<T, 8, 8> W;
                const uint sh = uint(i % 8) * 4;
                const uint2 c = (uint2(q[t][i / 8], q[t][2 + i / 8]) >> sh) & 0xFu;
                reinterpret_cast<thread vec<T, 2>&>(W.thread_elements()) = fma(vec<T, 2>(c), vec<T, 2>(s[t]), vec<T, 2>(b[t]));
                simdgroup_multiply_accumulate(C[t], W, X, C[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TN; ++t) {
        const auto e = C[t].thread_elements();
        const int n = n0 + 8 * t + fm;
        if (n < N) {
            if (fn < M) out[size_t(fn) * N + n] = half(e[0]);
            if (fn + 1 < M) out[size_t(fn + 1) * N + n] = half(e[1]);
        }
    }
}
#define DECL_VQ4(NAME, T, TN)                                                                                          \
    kernel void NAME(device const half* x [[buffer(0)]], device const uint* w [[buffer(1)]],                           \
                     device const ushort* sc [[buffer(2)]], device const ushort* bi [[buffer(3)]],                     \
                     device half* out [[buffer(4)]], constant QP& p [[buffer(5)]],                                     \
                     uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],             \
                     uint nsg [[simdgroups_per_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {                 \
        vq4_impl<T, TN>(x, w, sc, bi, out, p, int(tg * nsg + sg) * 8 * TN, ln);                                        \
    }
DECL_VQ4(vq4_h1, half, 1)
DECL_VQ4(vq4_h2, half, 2)
DECL_VQ4(vq4_h4, half, 4)
DECL_VQ4(vq4_f2, float, 2)
DECL_VQ4(vq4_f4, float, 4)
