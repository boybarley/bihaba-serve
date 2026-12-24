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

// Second arrangement: inside a 32-bit word the codes j and j + 4 sit 16 bits apart, so ONE shift and ONE mask give both
// elements of a lane as two 16-bit halves. Column c of matrix product i is k = block + (c / 2) * S + (i / 4) * 8 + (i % 4)
// + 4 * (c % 2), with S = 32 (vq4g, blocks of 128) or 16 (vq4c, blocks of 64).
//
// vq4g: the same arithmetic as vq4 (w = fma(code, s, b) in fp16), cheaper unpacking.
template <int TN>
inline void vq4g_impl(device const half* x, device const uint* w, device const ushort* sc, device const ushort* bi,
                      device half* out, constant QP& p, int n0, uint ln) {
    const int qid = int(ln) / 4, fm = (qid & 4) + ((int(ln) / 2) % 4), fn = (qid & 2) * 2 + (int(ln) % 2) * 2;
    const int K = p.K, M = p.M, N = p.N, xo = (fm / 2) * 32 + (fm % 2) * 4, wo = (fn / 2) * 32;
    const size_t KW = size_t(K / 8), KG = size_t(K / 64);
    device const half* x0 = x + size_t(fn < M ? fn : 0) * K + xo;
    device const half* x1 = x + size_t(fn + 1 < M ? fn + 1 : 0) * K + xo;
    const half z0 = fn < M ? 1.0h : 0.0h, z1 = fn + 1 < M ? 1.0h : 0.0h;
    simdgroup_matrix<float, 8, 8> C[TN];
#pragma unroll
    for (int t = 0; t < TN; ++t) C[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int k = 0; k < K; k += 128) {
        uint4 q[TN];
        half2 s[TN], b[TN];
#pragma unroll
        for (int t = 0; t < TN; ++t) {
            const size_t n = size_t(min(n0 + 8 * t + fm, N - 1)), g = n * KG + size_t((k + wo) / 64);
            q[t] = *(device const uint4*)(w + n * KW + size_t((k + wo) / 8));
            s[t] = half2(half(bf(sc[g]))); b[t] = half2(half(bf(bi[g])));
        }
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const half4 a0 = *(device const half4*)(x0 + k + 8 * h) * z0, a1 = *(device const half4*)(x1 + k + 8 * h) * z1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                simdgroup_matrix<half, 8, 8> X;
                reinterpret_cast<thread half2&>(X.thread_elements()) = half2(a0[j], a1[j]);
#pragma unroll
                for (int t = 0; t < TN; ++t) {
                    simdgroup_matrix<half, 8, 8> W;
                    const half2 c = as_type<half2>(((q[t][h] >> (4 * j)) & 0x000F000Fu) | 0x64006400u) - 1024.0h;
                    reinterpret_cast<thread half2&>(W.thread_elements()) = fma(c, s[t], b[t]);
                    simdgroup_multiply_accumulate(C[t], W, X, C[t]);
                }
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
// vq4c: multiplies the codes themselves. The bits 0x3C00 | code << 6 are the fp16 number 1 + code / 16, exactly, so an
// operand costs one shift, one and, one or, no arithmetic. Per group of 64 columns:
//   sum_k (s q + b) x = 16 s sum_k (1 + q / 16) x + (b - 16 s) sum_k x
// with s, b and both sums in fp32: the weight itself is never rounded to fp16.
template <int TN>
inline void vq4c_impl(device const half* x, device const uint* w, device const ushort* sc, device const ushort* bi,
                      device half* out, constant QP& p, int n0, uint ln) {
    const int qid = int(ln) / 4, fm = (qid & 4) + ((int(ln) / 2) % 4), fn = (qid & 2) * 2 + (int(ln) % 2) * 2;
    const int K = p.K, M = p.M, N = p.N, xo = (fm / 2) * 16 + (fm % 2) * 4, wo = (fn / 2) * 16;
    const size_t KW = size_t(K / 8), KG = size_t(K / 64);
    device const half* x0 = x + size_t(fn < M ? fn : 0) * K + xo;
    device const half* x1 = x + size_t(fn + 1 < M ? fn + 1 : 0) * K + xo;
    const half z0 = fn < M ? 1.0h : 0.0h, z1 = fn + 1 < M ? 1.0h : 0.0h;
    float2 C[TN];
#pragma unroll
    for (int t = 0; t < TN; ++t) C[t] = 0.0f;
    for (int k = 0; k < K; k += 64) {
        uint2 q[TN];
        simdgroup_matrix<float, 8, 8> A[TN];
#pragma unroll
        for (int t = 0; t < TN; ++t) {
            const size_t n = size_t(min(n0 + 8 * t + fm, N - 1));
            q[t] = *(device const uint2*)(w + n * KW + size_t((k + wo) / 8));
            A[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        float2 xs = 0.0f;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const half4 a0 = *(device const half4*)(x0 + k + 8 * h) * z0, a1 = *(device const half4*)(x1 + k + 8 * h) * z1;
            xs += float2(dot(float4(a0), float4(1.0f)), dot(float4(a1), float4(1.0f)));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                simdgroup_matrix<half, 8, 8> X;
                reinterpret_cast<thread half2&>(X.thread_elements()) = half2(a0[j], a1[j]);
#pragma unroll
                for (int t = 0; t < TN; ++t) {
                    simdgroup_matrix<half, 8, 8> W;
                    const uint v = j < 2 ? q[t][h] << (6 - 4 * min(j, 1)) : q[t][h] >> (4 * max(j, 2) - 6);
                    reinterpret_cast<thread half2&>(W.thread_elements()) = as_type<half2>((v & 0x03C003C0u) | 0x3C003C00u);
                    simdgroup_multiply_accumulate(A[t], W, X, A[t]);
                }
            }
        }
        // sum over the 8 k-rows of the lane's column pair: fm is lane bits 1, 2 and 4
        xs += simd_shuffle_xor(xs, 2); xs += simd_shuffle_xor(xs, 4); xs += simd_shuffle_xor(xs, 16);
#pragma unroll
        for (int t = 0; t < TN; ++t) {
            const size_t g = size_t(min(n0 + 8 * t + fm, N - 1)) * KG + size_t(k / 64);
            const float s16 = 16.0f * bf(sc[g]);
            const auto e = A[t].thread_elements();
            C[t] += s16 * float2(e[0], e[1]) + (bf(bi[g]) - s16) * xs;
        }
    }
#pragma unroll
    for (int t = 0; t < TN; ++t) {
        const int n = n0 + 8 * t + fm;
        if (n < N) {
            if (fn < M) out[size_t(fn) * N + n] = half(C[t].x);
            if (fn + 1 < M) out[size_t(fn + 1) * N + n] = half(C[t].y);
        }
    }
}
#define DECL_VQ4X(NAME, IMPL, TN)                                                                                      \
    kernel void NAME(device const half* x [[buffer(0)]], device const uint* w [[buffer(1)]],                           \
                     device const ushort* sc [[buffer(2)]], device const ushort* bi [[buffer(3)]],                     \
                     device half* out [[buffer(4)]], constant QP& p [[buffer(5)]],                                     \
                     uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],             \
                     uint nsg [[simdgroups_per_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {                 \
        IMPL<TN>(x, w, sc, bi, out, p, int(tg * nsg + sg) * 8 * TN, ln);                                               \
    }
DECL_VQ4X(vq4g_1, vq4g_impl, 1)
DECL_VQ4X(vq4g_2, vq4g_impl, 2)
DECL_VQ4X(vq4c_1, vq4c_impl, 1)
DECL_VQ4X(vq4c_2, vq4c_impl, 2)
