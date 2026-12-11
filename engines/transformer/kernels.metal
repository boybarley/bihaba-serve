// ============================================================================
// bihaba-serve — Native Apple Metal Compute Kernels (Standard GQA Transformers)
// Powered by Bihaba-Metal Engine | Created by Boy Barley from Bihaba (Team Pasai Aceh)
//
// Supports: Qwen2.5 (0.5B-7B), Qwen3 (0.6B-8B, Bihaba-1.7B), Llama-3.2 (1B-3B), MNN-Pocket (0.3B)
//   • Native FP16 & BF16 affine quantized matvec/matmul (2b / 3b / 4b / 6b / 8b)
//   • BM=8, BN=32, BK=64 Compact-Half Hardware MMA (simdgroup_half8x8)
//   • Unified QK-Norm + Optional QKV Bias + Full Split-Half RoPE (hd = 64 / 128 / 256)
//   • Multi-Token Speculative GQA FlashAttention (M=1..8) + Exact Top-64 Logit Extractor
// ============================================================================

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant bool ADD_RES_C [[function_constant(0)]];
constant bool IS_BF16_C [[function_constant(1)]];

constant float LOG2E = 1.4426950408889634f;

struct NormParams      { int dim; float eps; };
struct QMVParams       { int K, N, gs_shift; };
struct QMVMultiParams  { int M, K, N, gs_shift; };
struct TrRopeParams    { int M, n_heads, n_kv_heads, head_dim, pos, max_seq, has_qkv_bias, has_qk_norm; float eps; };
struct TrGQAParams     { int M, n_heads, n_kv_heads, pos, max_seq; };

// ─────────────────────── 0. Native FP16 / BF16 Scale-Bias Loader ───────────────────────
inline half load_sb_h(device const ushort* ptr, ulong idx) {
    const ushort u = ptr[idx];
    return IS_BF16_C ? half(as_type<float>(uint(u) << 16)) : as_type<half>(u);
}

inline float load_sb_f(device const ushort* ptr, ulong idx) {
    const ushort u = ptr[idx];
    return IS_BF16_C ? as_type<float>(uint(u) << 16) : float(as_type<half>(u));
}

// ─────────────────────── 1. Multi-Token Embedding Lookup (2b/3b/4b/6b/8b) ───────────────────────
kernel void embed_lookup_q(
    device const int*      tok_ids [[buffer(0)]],
    device const uint32_t* w       [[buffer(1)]],
    device const ushort*   scales  [[buffer(2)]],
    device const ushort*   biases  [[buffer(3)]],
    device half*           out     [[buffer(4)]],
    constant QMVParams&    p       [[buffer(5)]],
    constant int&          bits    [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    const int d = int(gid.x), m = int(gid.y);
    if (d >= p.K) return;
    const ulong tid = ulong(tok_ids[m]);
    const ulong kg  = ulong(p.K >> p.gs_shift);
    const ulong g   = ulong(d >> p.gs_shift);
    const half s = load_sb_h(scales, tid * kg + g);
    const half b = load_sb_h(biases, tid * kg + g);
    uint32_t q = 0u;

    if (bits == 4) {
        const uint32_t word = w[tid * ulong(p.K >> 3) + ulong(d >> 3)];
        q = (word >> ((d & 7) << 2)) & 0xFu;
    } else if (bits == 8) {
        const uint32_t word = w[tid * ulong(p.K >> 2) + ulong(d >> 2)];
        q = (word >> ((d & 3) << 3)) & 0xFFu;
    } else if (bits == 2) {
        const uint32_t word = w[tid * ulong(p.K >> 4) + ulong(d >> 4)];
        q = (word >> ((d & 15) << 1)) & 0x3u;
    } else if (bits == 6) {
        const ulong kw = ulong((p.K * 6) >> 5);
        const ulong blk = ulong(d >> 4) * 3UL;
        const int idx = d & 15;
        const uint32_t w0 = w[tid * kw + blk + 0];
        const uint32_t w1 = w[tid * kw + blk + 1];
        const uint32_t w2 = w[tid * kw + blk + 2];
        if (idx < 5)        q = (w0 >> (6 * idx)) & 63u;
        else if (idx == 5)  q = ((w0 >> 30) & 3u) | ((w1 & 15u) << 2);
        else if (idx < 10)  q = (w1 >> (4 + 6 * (idx - 6))) & 63u;
        else if (idx == 10) q = ((w1 >> 28) & 15u) | ((w2 & 3u) << 4);
        else                q = (w2 >> (2 + 6 * (idx - 11))) & 63u;
    } else {
        const ulong kw = ulong((p.K * 3) >> 5);
        const ulong blk = ulong(d >> 5) * 3UL;
        const int idx = d & 31;
        const uint32_t w0 = w[tid * kw + blk + 0];
        const uint32_t w1 = w[tid * kw + blk + 1];
        const uint32_t w2 = w[tid * kw + blk + 2];
        if (idx < 10)       q = (w0 >> (3 * idx)) & 7u;
        else if (idx == 10) q = ((w0 >> 30) & 3u) | ((w1 & 1u) << 2);
        else if (idx < 21)  q = (w1 >> (1 + 3 * (idx - 11))) & 7u;
        else if (idx == 21) q = ((w1 >> 31) & 1u) | ((w2 & 3u) << 1);
        else                q = (w2 >> (2 + 3 * (idx - 22))) & 7u;
    }
    out[m * p.K + d] = fma(s, half(q), b);
}

// ─────────────────────── 2. Multi-Token Parallel RMSNorm ───────────────────────
kernel void rms_norm(
    device const half*   x      [[buffer(0)]],
    device const half*   weight [[buffer(1)]],
    device half*         out    [[buffer(2)]],
    constant NormParams& p      [[buffer(3)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int m = int(tg_x);
    threadgroup float partial[8];
    const int d4 = p.dim >> 2;
    const device half4* xm = (const device half4*)(x + m * p.dim);
    float ss = 0.0f;
    for (int i = int(tid); i < d4; i += 256) { float4 v = float4(xm[i]); ss += dot(v, v); }
    ss = simd_sum(ss);
    if (lane == 0) partial[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float total = simd_sum((lane < 8) ? partial[lane] : 0.0f);
        if (lane == 0) partial[0] = rsqrt(total / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = partial[0];
    const device half4* wm = (const device half4*)weight;
    device half4* om = (device half4*)(out + m * p.dim);
    for (int i = int(tid); i < d4; i += 256) om[i] = half4(float4(xm[i]) * inv * float4(wm[i]));
}

// ─────────────────────── 3. Quantized Word Dot Helpers (2b, 3b, 4b, 6b, 8b) ───────────────────────
inline float dot_4bit_word(const uint32_t wv, const half2 hs, const half2 hb, const device half4* xp) {
    const half2 c1024 = half2(1024.0h);
    const half4 lo = xp[0], hi = xp[1];
    half2 acc = half2(lo.x, hi.x) * fma(hs, as_type<half2>(( wv        & 0x000F000Fu) | 0x64006400u) - c1024, hb);
    acc = fma(half2(lo.y, hi.y),    fma(hs, as_type<half2>(((wv >> 4)  & 0x000F000Fu) | 0x64006400u) - c1024, hb), acc);
    acc = fma(half2(lo.z, hi.z),    fma(hs, as_type<half2>(((wv >> 8)  & 0x000F000Fu) | 0x64006400u) - c1024, hb), acc);
    acc = fma(half2(lo.w, hi.w),    fma(hs, as_type<half2>(((wv >> 12) & 0x000F000Fu) | 0x64006400u) - c1024, hb), acc);
    return float(acc.x) + float(acc.y);
}

inline float dot_2bit_word(const uint32_t wv, const half2 hs, const half2 hb, const device half4* xp) {
    const half2 c1024 = half2(1024.0h);
    const half4 a = xp[0], b = xp[1], c = xp[2], d = xp[3];
    half2 acc = half2(a.x, c.x) * fma(hs, as_type<half2>(( wv        & 0x00030003u) | 0x64006400u) - c1024, hb);
    acc = fma(half2(a.y, c.y),    fma(hs, as_type<half2>(((wv >> 2)  & 0x00030003u) | 0x64006400u) - c1024, hb), acc);
    acc = fma(half2(a.z, c.z),    fma(hs, as_type<half2>(((wv >> 4)  & 0x00030003u) | 0x64006400u) - c1024, hb), acc);
    acc = fma(half2(a.w, c.w),    fma(hs, as_type<half2>(((wv >> 6)  & 0x00030003u) | 0x64006400u) - c1024, hb), acc);
    acc = fma(half2(b.x, d.x),    fma(hs, as_type<half2>(((wv >> 8)  & 0x00030003u) | 0x64006400u) - c1024, hb), acc);
    acc = fma(half2(b.y, d.y),    fma(hs, as_type<half2>(((wv >> 10) & 0x00030003u) | 0x64006400u) - c1024, hb), acc);
    acc = fma(half2(b.z, d.z),    fma(hs, as_type<half2>(((wv >> 12) & 0x00030003u) | 0x64006400u) - c1024, hb), acc);
    acc = fma(half2(b.w, d.w),    fma(hs, as_type<half2>(((wv >> 14) & 0x00030003u) | 0x64006400u) - c1024, hb), acc);
    return float(acc.x) + float(acc.y);
}

inline float dot_8bit_word(const uint32_t wv, const float s, const float b, const half4 xv) {
    const float4 q = float4(float(wv & 0xFFu), float((wv >> 8) & 0xFFu), float((wv >> 16) & 0xFFu), float((wv >> 24) & 0xFFu));
    return dot(float4(xv), fma(q, float4(s), float4(b)));
}

inline float dot_6bit_block16(const uint32_t w0, const uint32_t w1, const uint32_t w2,
                              const float s, const float b, const device half4* xp) {
    const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
    float sum_x  = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w)
                 + (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
    float sum_qx = dot(x0, float4(float(w0 & 63u), float((w0 >> 6) & 63u), float((w0 >> 12) & 63u), float((w0 >> 18) & 63u)))
                 + dot(x1, float4(float((w0 >> 24) & 63u), float(((w0 >> 30) & 3u) | ((w1 & 15u) << 2)), float((w1 >> 4) & 63u), float((w1 >> 10) & 63u)))
                 + dot(x2, float4(float((w1 >> 16) & 63u), float((w1 >> 22) & 63u), float(((w1 >> 28) & 15u) | ((w2 & 3u) << 4)), float((w2 >> 2) & 63u)))
                 + dot(x3, float4(float((w2 >> 8) & 63u), float((w2 >> 14) & 63u), float((w2 >> 20) & 63u), float((w2 >> 26) & 63u)));
    return fma(s, sum_qx, b * sum_x);
}

inline float dot_3bit_block32(const uint32_t w0, const uint32_t w1, const uint32_t w2,
                              const float s, const float b, const device half4* xp) {
    const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
    float sum_x  = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w) + (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
    float sum_qx = dot(x0, float4(float(w0 & 7u), float((w0 >> 3) & 7u), float((w0 >> 6) & 7u), float((w0 >> 9) & 7u)))
                 + dot(x1, float4(float((w0 >> 12) & 7u), float((w0 >> 15) & 7u), float((w0 >> 18) & 7u), float((w0 >> 21) & 7u)))
                 + dot(x2, float4(float((w0 >> 24) & 7u), float((w0 >> 27) & 7u), float(((w0 >> 30) & 3u) | ((w1 & 1u) << 2)), float((w1 >> 1) & 7u)))
                 + dot(x3, float4(float((w1 >> 4) & 7u), float((w1 >> 7) & 7u), float((w1 >> 10) & 7u), float((w1 >> 13) & 7u)));
    const float4 x4 = float4(xp[4]), x5 = float4(xp[5]), x6 = float4(xp[6]), x7 = float4(xp[7]);
    sum_x += (x4.x + x4.y + x4.z + x4.w) + (x5.x + x5.y + x5.z + x5.w) + (x6.x + x6.y + x6.z + x6.w) + (x7.x + x7.y + x7.z + x7.w);
    sum_qx += dot(x4, float4(float((w1 >> 16) & 7u), float((w1 >> 19) & 7u), float((w1 >> 22) & 7u), float((w1 >> 25) & 7u)))
            + dot(x5, float4(float((w1 >> 28) & 7u), float(((w1 >> 31) & 1u) | ((w2 & 3u) << 1)), float((w2 >> 2) & 7u), float((w2 >> 5) & 7u)))
            + dot(x6, float4(float((w2 >> 8) & 7u), float((w2 >> 11) & 7u), float((w2 >> 14) & 7u), float((w2 >> 17) & 7u)))
            + dot(x7, float4(float((w2 >> 20) & 7u), float((w2 >> 23) & 7u), float((w2 >> 26) & 7u), float((w2 >> 29) & 7u)));
    return fma(s, sum_qx, b * sum_x);
}

// ─────────────────────── 4A. Fast M=1 Dual-Row QMV (2b / 3b / 4b / 6b / 8b, 4-Byte Safe!) ───────────────────────
kernel void qmv_4b(
    device const half* x [[buffer(0)]], device const uint32_t* w [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]],
    device half* out [[buffer(4)]], constant QMVParams& p [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int K = p.K, N = p.N, gsh = p.gs_shift;
    const int row0 = (int(tg_x) * 4 + int(sg)) * 2;
    if (row0 >= N) return;
    const int r0 = row0, r1 = min(row0 + 1, N - 1);
    const ulong kw = ulong(K >> 3), kg = ulong(K >> gsh);
    const ulong wo0 = ulong(r0) * kw, wo1 = ulong(r1) * kw;
    const ulong so0 = ulong(r0) * kg, so1 = ulong(r1) * kg;
    float a0 = 0.0f, a1 = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 512) {
        const int gk = k0 + int(lane) * 16;
        if (gk >= K) break;
        const int wi = gk >> 3, g = gk >> gsh;
        const half2 hs0 = half2(load_sb_h(scales, so0 + g)), hb0 = half2(load_sb_h(biases, so0 + g));
        const half2 hs1 = half2(load_sb_h(scales, so1 + g)), hb1 = half2(load_sb_h(biases, so1 + g));
        const device half4* xp = (const device half4*)(x + gk);
        a0 += dot_4bit_word(w[wo0+wi], hs0, hb0, xp) + dot_4bit_word(w[wo0+wi+1], hs0, hb0, xp + 2);
        a1 += dot_4bit_word(w[wo1+wi], hs1, hb1, xp) + dot_4bit_word(w[wo1+wi+1], hs1, hb1, xp + 2);
    }
    const float v0 = simd_sum(a0), v1 = simd_sum(a1);
    if (lane == 0) {
        if (ADD_RES_C) { out[r0] += half(v0); if (row0 + 1 < N) out[r1] += half(v1); }
        else           { out[r0]  = half(v0); if (row0 + 1 < N) out[r1]  = half(v1); }
    }
}

kernel void qmv_2b(
    device const half* x [[buffer(0)]], device const uint32_t* w [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]],
    device half* out [[buffer(4)]], constant QMVParams& p [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int K = p.K, N = p.N, gsh = p.gs_shift;
    const int row0 = (int(tg_x) * 4 + int(sg)) * 2;
    if (row0 >= N) return;
    const int r0 = row0, r1 = min(row0 + 1, N - 1);
    const ulong kw = ulong(K >> 4), kg = ulong(K >> gsh);
    const ulong wo0 = ulong(r0) * kw, wo1 = ulong(r1) * kw;
    const ulong so0 = ulong(r0) * kg, so1 = ulong(r1) * kg;
    float a0 = 0.0f, a1 = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 512) {
        const int gk = k0 + int(lane) * 16;
        if (gk >= K) break;
        const int kwi = gk >> 4, g = gk >> gsh;
        const device half4* xp = (const device half4*)(x + gk);
        a0 += dot_2bit_word(w[wo0 + kwi], half2(load_sb_h(scales, so0 + g)), half2(load_sb_h(biases, so0 + g)), xp);
        a1 += dot_2bit_word(w[wo1 + kwi], half2(load_sb_h(scales, so1 + g)), half2(load_sb_h(biases, so1 + g)), xp);
    }
    const float v0 = simd_sum(a0), v1 = simd_sum(a1);
    if (lane == 0) {
        if (ADD_RES_C) { out[r0] += half(v0); if (row0 + 1 < N) out[r1] += half(v1); }
        else           { out[r0]  = half(v0); if (row0 + 1 < N) out[r1]  = half(v1); }
    }
}

kernel void qmv_3b(
    device const half* x [[buffer(0)]], device const uint32_t* w [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]],
    device half* out [[buffer(4)]], constant QMVParams& p [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int K = p.K, N = p.N, gsh = p.gs_shift;
    const int row0 = (int(tg_x) * 4 + int(sg)) * 2;
    if (row0 >= N) return;
    const int r0 = row0, r1 = min(row0 + 1, N - 1);
    const ulong kw = ulong((K * 3) >> 5), kg = ulong(K >> gsh);
    const ulong wo0 = ulong(r0) * kw, wo1 = ulong(r1) * kw;
    const ulong so0 = ulong(r0) * kg, so1 = ulong(r1) * kg;
    float a0 = 0.0f, a1 = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 1024) {
        const int gk = k0 + int(lane) * 32;
        if (gk >= K) break;
        const int blk = (gk >> 5) * 3, g = gk >> gsh;
        const device half4* xp = (const device half4*)(x + gk);
        a0 += dot_3bit_block32(w[wo0+blk], w[wo0+blk+1], w[wo0+blk+2], load_sb_f(scales, so0+g), load_sb_f(biases, so0+g), xp);
        a1 += dot_3bit_block32(w[wo1+blk], w[wo1+blk+1], w[wo1+blk+2], load_sb_f(scales, so1+g), load_sb_f(biases, so1+g), xp);
    }
    const float v0 = simd_sum(a0), v1 = simd_sum(a1);
    if (lane == 0) {
        if (ADD_RES_C) { out[r0] += half(v0); if (row0 + 1 < N) out[r1] += half(v1); }
        else           { out[r0]  = half(v0); if (row0 + 1 < N) out[r1]  = half(v1); }
    }
}

kernel void qmv_6b(
    device const half* x [[buffer(0)]], device const uint32_t* w [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]],
    device half* out [[buffer(4)]], constant QMVParams& p [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int K = p.K, N = p.N, gsh = p.gs_shift;
    const int row0 = (int(tg_x) * 4 + int(sg)) * 2;
    if (row0 >= N) return;
    const int r0 = row0, r1 = min(row0 + 1, N - 1);
    const ulong kw = ulong((K * 6) >> 5), kg = ulong(K >> gsh);
    const ulong wo0 = ulong(r0) * kw, wo1 = ulong(r1) * kw;
    const ulong so0 = ulong(r0) * kg, so1 = ulong(r1) * kg;
    float a0 = 0.0f, a1 = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 512) {
        const int gk = k0 + int(lane) * 16;
        if (gk >= K) break;
        const int blk = (gk >> 4) * 3, g = gk >> gsh;
        const device half4* xp = (const device half4*)(x + gk);
        a0 += dot_6bit_block16(w[wo0+blk], w[wo0+blk+1], w[wo0+blk+2], load_sb_f(scales, so0+g), load_sb_f(biases, so0+g), xp);
        a1 += dot_6bit_block16(w[wo1+blk], w[wo1+blk+1], w[wo1+blk+2], load_sb_f(scales, so1+g), load_sb_f(biases, so1+g), xp);
    }
    const float v0 = simd_sum(a0), v1 = simd_sum(a1);
    if (lane == 0) {
        if (ADD_RES_C) { out[r0] += half(v0); if (row0 + 1 < N) out[r1] += half(v1); }
        else           { out[r0]  = half(v0); if (row0 + 1 < N) out[r1]  = half(v1); }
    }
}

kernel void qmv_8b(
    device const half* x [[buffer(0)]], device const uint32_t* w [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]],
    device half* out [[buffer(4)]], constant QMVParams& p [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int K = p.K, N = p.N, gsh = p.gs_shift;
    const int row0 = (int(tg_x) * 4 + int(sg)) * 2;
    if (row0 >= N) return;
    const int r0 = row0, r1 = min(row0 + 1, N - 1);
    const ulong kw = ulong(K >> 2), kg = ulong(K >> gsh);
    const ulong wo0 = ulong(r0) * kw, wo1 = ulong(r1) * kw;
    const ulong so0 = ulong(r0) * kg, so1 = ulong(r1) * kg;
    float a0 = 0.0f, a1 = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 512) {
        const int gk = k0 + int(lane) * 16;
        if (gk >= K) break;
        const int wi = gk >> 2, g = gk >> gsh;
        const float s0 = load_sb_f(scales, so0 + g), b0 = load_sb_f(biases, so0 + g);
        const float s1 = load_sb_f(scales, so1 + g), b1 = load_sb_f(biases, so1 + g);
        const device half4* xp = (const device half4*)(x + gk);
        const half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        a0 += dot_8bit_word(w[wo0+wi], s0, b0, x0) + dot_8bit_word(w[wo0+wi+1], s0, b0, x1) + dot_8bit_word(w[wo0+wi+2], s0, b0, x2) + dot_8bit_word(w[wo0+wi+3], s0, b0, x3);
        a1 += dot_8bit_word(w[wo1+wi], s1, b1, x0) + dot_8bit_word(w[wo1+wi+1], s1, b1, x1) + dot_8bit_word(w[wo1+wi+2], s1, b1, x2) + dot_8bit_word(w[wo1+wi+3], s1, b1, x3);
    }
    const float v0 = simd_sum(a0), v1 = simd_sum(a1);
    if (lane == 0) {
        if (ADD_RES_C) { out[r0] += half(v0); if (row0 + 1 < N) out[r1] += half(v1); }
        else           { out[r0]  = half(v0); if (row0 + 1 < N) out[r1]  = half(v1); }
    }
}

// ─────────────────────── 4B. Multi-Token Weight-Reuse QMV (M=2..8) ───────────────────────
template <int BITS>
inline void qmv_m_impl(
    device const half* x, device const uint32_t* w, device const ushort* scales, device const ushort* biases,
    device half* out, constant QMVMultiParams& p, uint tg_x, uint sg, uint lane)
{
    const int M = p.M, K = p.K, N = p.N, gsh = p.gs_shift;
    const int row = int(tg_x) * 4 + int(sg);
    if (row >= N) return;
    const ulong kg = ulong(K >> gsh), so = ulong(row) * kg;
    float acc[8] = {0,0,0,0,0,0,0,0};

    if (BITS == 4) {
        const ulong wo = ulong(row) * ulong(K >> 3);
        const half2 c1024 = half2(1024.0h);
        for (int k0 = 0; k0 < K; k0 += 512) {
            const int gk = k0 + int(lane) * 16;
            if (gk >= K) break;
            const int wi = gk >> 3, g = gk >> gsh;
            const uint32_t wvx = w[wo + wi], wvy = w[wo + wi + 1];
            const half2 hs = half2(load_sb_h(scales, so + g)), hb = half2(load_sb_h(biases, so + g));
            const half2 w0 = fma(hs, as_type<half2>(( wvx        & 0x000F000Fu) | 0x64006400u) - c1024, hb);
            const half2 w1 = fma(hs, as_type<half2>(((wvx >> 4)  & 0x000F000Fu) | 0x64006400u) - c1024, hb);
            const half2 w2_ = fma(hs, as_type<half2>(((wvx >> 8)  & 0x000F000Fu) | 0x64006400u) - c1024, hb);
            const half2 w3 = fma(hs, as_type<half2>(((wvx >> 12) & 0x000F000Fu) | 0x64006400u) - c1024, hb);
            const half2 w4 = fma(hs, as_type<half2>(( wvy        & 0x000F000Fu) | 0x64006400u) - c1024, hb);
            const half2 w5 = fma(hs, as_type<half2>(((wvy >> 4)  & 0x000F000Fu) | 0x64006400u) - c1024, hb);
            const half2 w6 = fma(hs, as_type<half2>(((wvy >> 8)  & 0x000F000Fu) | 0x64006400u) - c1024, hb);
            const half2 w7 = fma(hs, as_type<half2>(((wvy >> 12) & 0x000F000Fu) | 0x64006400u) - c1024, hb);
            const half4 wa = half4(w0.x, w1.x, w2_.x, w3.x), wb = half4(w0.y, w1.y, w2_.y, w3.y);
            const half4 wc = half4(w4.x, w5.x, w6.x,  w7.x), wd = half4(w4.y, w5.y, w6.y,  w7.y);
            for (int m = 0; m < M; ++m) {
                const device half4* xp = (const device half4*)(x + m * K + gk);
                half4 s = fma(wd, xp[3], fma(wc, xp[2], fma(wb, xp[1], wa * xp[0])));
                acc[m] += float(s.x + s.y) + float(s.z + s.w);
            }
        }
    } else if (BITS == 6) {
        const ulong wo = ulong(row) * ulong((K * 6) >> 5);
        for (int k0 = 0; k0 < K; k0 += 512) {
            const int gk = k0 + int(lane) * 16;
            if (gk >= K) break;
            const int blk = (gk >> 4) * 3, g = gk >> gsh;
            const uint32_t w0 = w[wo+blk], w1 = w[wo+blk+1], w2 = w[wo+blk+2];
            const float s = load_sb_f(scales, so+g), b = load_sb_f(biases, so+g);
            for (int m = 0; m < M; ++m)
                acc[m] += dot_6bit_block16(w0, w1, w2, s, b, (const device half4*)(x + m * K + gk));
        }
    } else if (BITS == 3) {
        const ulong wo = ulong(row) * ulong((K * 3) >> 5);
        for (int k0 = 0; k0 < K; k0 += 1024) {
            const int gk = k0 + int(lane) * 32;
            if (gk >= K) break;
            const int blk = (gk >> 5) * 3, g = gk >> gsh;
            const uint32_t w0 = w[wo+blk], w1 = w[wo+blk+1], w2 = w[wo+blk+2];
            const float s = load_sb_f(scales, so+g), b = load_sb_f(biases, so+g);
            for (int m = 0; m < M; ++m)
                acc[m] += dot_3bit_block32(w0, w1, w2, s, b, (const device half4*)(x + m * K + gk));
        }
    } else if (BITS == 2) {
        const ulong wo = ulong(row) * ulong(K >> 4);
        for (int k0 = 0; k0 < K; k0 += 512) {
            const int gk = k0 + int(lane) * 16;
            if (gk >= K) break;
            const uint32_t wv = w[wo + (gk >> 4)];
            const int g = gk >> gsh;
            const half2 hs = half2(load_sb_h(scales, so+g)), hb = half2(load_sb_h(biases, so+g));
            for (int m = 0; m < M; ++m)
                acc[m] += dot_2bit_word(wv, hs, hb, (const device half4*)(x + m * K + gk));
        }
    } else {
        const ulong wo = ulong(row) * ulong(K >> 2);
        for (int k0 = 0; k0 < K; k0 += 512) {
            const int gk = k0 + int(lane) * 16;
            if (gk >= K) break;
            const int wi = gk >> 2, g = gk >> gsh;
            const uint32_t w0 = w[wo+wi], w1 = w[wo+wi+1], w2 = w[wo+wi+2], w3 = w[wo+wi+3];
            const float s = load_sb_f(scales, so+g), b = load_sb_f(biases, so+g);
            for (int m = 0; m < M; ++m) {
                const device half4* xp = (const device half4*)(x + m * K + gk);
                acc[m] += dot_8bit_word(w0, s, b, xp[0]) + dot_8bit_word(w1, s, b, xp[1])
                        + dot_8bit_word(w2, s, b, xp[2]) + dot_8bit_word(w3, s, b, xp[3]);
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        const float v = simd_sum(acc[m]);
        if (lane == 0) {
            if (ADD_RES_C) out[m * N + row] += half(v);
            else           out[m * N + row]  = half(v);
        }
    }
}

#define DECL_QMVM(NAME, BITS) \
kernel void NAME(device const half* x [[buffer(0)]], device const uint32_t* w [[buffer(1)]], \
    device const ushort* s [[buffer(2)]], device const ushort* b [[buffer(3)]], device half* out [[buffer(4)]], \
    constant QMVMultiParams& p [[buffer(5)]], \
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ qmv_m_impl<BITS>(x, w, s, b, out, p, tg_x, sg, lane); }

DECL_QMVM(qmv_2b_m, 2)
DECL_QMVM(qmv_3b_m, 3)
DECL_QMVM(qmv_4b_m, 4)
DECL_QMVM(qmv_6b_m, 6)
DECL_QMVM(qmv_8b_m, 8)

// ─────────────────────── 4C. Fused Single-Pass Gate+Up SwiGLU (2b/3b/4b/6b/8b) ───────────────────────
template <int BITS>
inline void dense_swiglu_m_impl(
    device const half* x,
    device const uint32_t* wg, device const ushort* sg_a, device const ushort* bg_a,
    device const uint32_t* wu, device const ushort* su_a, device const ushort* bu_a,
    device half* out, constant QMVMultiParams& p, uint tg_x, uint sg, uint lane)
{
    const int M = p.M, K = p.K, N = p.N, gsh = p.gs_shift;
    const int row = int(tg_x) * 4 + int(sg);
    if (row >= N) return;
    const ulong kg = ulong(K >> gsh), so = ulong(row) * kg;
    float ag[8] = {0,0,0,0,0,0,0,0}, au[8] = {0,0,0,0,0,0,0,0};

    if (BITS == 4) {
        const ulong wo = ulong(row) * ulong(K >> 3);
        for (int k0 = 0; k0 < K; k0 += 512) {
            const int gk = k0 + int(lane) * 16;
            if (gk >= K) break;
            const int wi = gk >> 3, g = gk >> gsh;
            const uint32_t ga = wg[wo+wi], gb = wg[wo+wi+1], ua = wu[wo+wi], ub = wu[wo+wi+1];
            const half2 hsg = half2(load_sb_h(sg_a, so+g)), hbg = half2(load_sb_h(bg_a, so+g));
            const half2 hsu = half2(load_sb_h(su_a, so+g)), hbu = half2(load_sb_h(bu_a, so+g));
            for (int m = 0; m < M; ++m) {
                const device half4* xp = (const device half4*)(x + m * K + gk);
                ag[m] += dot_4bit_word(ga, hsg, hbg, xp) + dot_4bit_word(gb, hsg, hbg, xp + 2);
                au[m] += dot_4bit_word(ua, hsu, hbu, xp) + dot_4bit_word(ub, hsu, hbu, xp + 2);
            }
        }
    } else if (BITS == 6) {
        const ulong wo = ulong(row) * ulong((K * 6) >> 5);
        for (int k0 = 0; k0 < K; k0 += 512) {
            const int gk = k0 + int(lane) * 16;
            if (gk >= K) break;
            const int blk = (gk >> 4) * 3, g = gk >> gsh;
            const uint32_t g0 = wg[wo+blk], g1 = wg[wo+blk+1], g2 = wg[wo+blk+2];
            const uint32_t u0 = wu[wo+blk], u1 = wu[wo+blk+1], u2 = wu[wo+blk+2];
            const float sgv = load_sb_f(sg_a, so+g), bgv = load_sb_f(bg_a, so+g);
            const float suv = load_sb_f(su_a, so+g), buv = load_sb_f(bu_a, so+g);
            for (int m = 0; m < M; ++m) {
                const device half4* xp = (const device half4*)(x + m * K + gk);
                ag[m] += dot_6bit_block16(g0, g1, g2, sgv, bgv, xp);
                au[m] += dot_6bit_block16(u0, u1, u2, suv, buv, xp);
            }
        }
    } else if (BITS == 3) {
        const ulong wo = ulong(row) * ulong((K * 3) >> 5);
        for (int k0 = 0; k0 < K; k0 += 1024) {
            const int gk = k0 + int(lane) * 32;
            if (gk >= K) break;
            const int blk = (gk >> 5) * 3, g = gk >> gsh;
            const uint32_t g0 = wg[wo+blk], g1 = wg[wo+blk+1], g2 = wg[wo+blk+2];
            const uint32_t u0 = wu[wo+blk], u1 = wu[wo+blk+1], u2 = wu[wo+blk+2];
            const float sgv = load_sb_f(sg_a, so+g), bgv = load_sb_f(bg_a, so+g);
            const float suv = load_sb_f(su_a, so+g), buv = load_sb_f(bu_a, so+g);
            for (int m = 0; m < M; ++m) {
                const device half4* xp = (const device half4*)(x + m * K + gk);
                ag[m] += dot_3bit_block32(g0, g1, g2, sgv, bgv, xp);
                au[m] += dot_3bit_block32(u0, u1, u2, suv, buv, xp);
            }
        }
    } else if (BITS == 2) {
        const ulong wo = ulong(row) * ulong(K >> 4);
        for (int k0 = 0; k0 < K; k0 += 512) {
            const int gk = k0 + int(lane) * 16;
            if (gk >= K) break;
            const int kwi = gk >> 4, g = gk >> gsh;
            const uint32_t wgv = wg[wo + kwi], wuv = wu[wo + kwi];
            const half2 hsg = half2(load_sb_h(sg_a, so+g)), hbg = half2(load_sb_h(bg_a, so+g));
            const half2 hsu = half2(load_sb_h(su_a, so+g)), hbu = half2(load_sb_h(bu_a, so+g));
            for (int m = 0; m < M; ++m) {
                const device half4* xp = (const device half4*)(x + m * K + gk);
                ag[m] += dot_2bit_word(wgv, hsg, hbg, xp);
                au[m] += dot_2bit_word(wuv, hsu, hbu, xp);
            }
        }
    } else {
        const ulong wo = ulong(row) * ulong(K >> 2);
        for (int k0 = 0; k0 < K; k0 += 512) {
            const int gk = k0 + int(lane) * 16;
            if (gk >= K) break;
            const int wi = gk >> 2, g = gk >> gsh;
            const uint32_t g0 = wg[wo+wi], g1 = wg[wo+wi+1], g2 = wg[wo+wi+2], g3 = wg[wo+wi+3];
            const uint32_t u0 = wu[wo+wi], u1 = wu[wo+wi+1], u2 = wu[wo+wi+2], u3 = wu[wo+wi+3];
            const float sgv = load_sb_f(sg_a, so+g), bgv = load_sb_f(bg_a, so+g);
            const float suv = load_sb_f(su_a, so+g), buv = load_sb_f(bu_a, so+g);
            for (int m = 0; m < M; ++m) {
                const device half4* xp = (const device half4*)(x + m * K + gk);
                ag[m] += dot_8bit_word(g0, sgv, bgv, xp[0]) + dot_8bit_word(g1, sgv, bgv, xp[1])
                       + dot_8bit_word(g2, sgv, bgv, xp[2]) + dot_8bit_word(g3, sgv, bgv, xp[3]);
                au[m] += dot_8bit_word(u0, suv, buv, xp[0]) + dot_8bit_word(u1, suv, buv, xp[1])
                       + dot_8bit_word(u2, suv, buv, xp[2]) + dot_8bit_word(u3, suv, buv, xp[3]);
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        const float gv = simd_sum(ag[m]), uv = simd_sum(au[m]);
        if (lane == 0) out[m * N + row] = half((gv / (1.0f + exp(-gv))) * uv);
    }
}

#define DECL_SWIG_M(NAME, BITS) \
kernel void NAME(device const half* x [[buffer(0)]], \
    device const uint32_t* wg [[buffer(1)]], device const ushort* sg_a [[buffer(2)]], device const ushort* bg_a [[buffer(3)]], \
    device const uint32_t* wu [[buffer(4)]], device const ushort* su_a [[buffer(5)]], device const ushort* bu_a [[buffer(6)]], \
    device half* out [[buffer(7)]], constant QMVMultiParams& p [[buffer(8)]], \
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ dense_swiglu_m_impl<BITS>(x, wg, sg_a, bg_a, wu, su_a, bu_a, out, p, tg_x, sg, lane); }

DECL_SWIG_M(dense_swiglu_2b, 2)
DECL_SWIG_M(dense_swiglu_3b, 3)
DECL_SWIG_M(dense_swiglu_4b, 4)
DECL_SWIG_M(dense_swiglu_6b, 6)
DECL_SWIG_M(dense_swiglu_8b, 8)

// ─── 1.7.0.dev6: SwiGLU decode M=1 dengan akumulator skalar (array ag[8]/au[8] ber-indeks runtime
// di kernel generik membuat gate+up 9B hanya ~204 GB/s vs MLX ~270 GB/s). Loop & ekspresi sama. ───
template <int BITS>
inline void dense_swiglu_m1_impl(
    device const half* x,
    device const uint32_t* wg, device const ushort* sg_a, device const ushort* bg_a,
    device const uint32_t* wu, device const ushort* su_a, device const ushort* bu_a,
    device half* out, constant QMVMultiParams& p, uint tg_x, uint sg, uint lane)
{
    const int K = p.K, N = p.N, gsh = p.gs_shift;
    const int row = int(tg_x) * 4 + int(sg);
    if (row >= N) return;
    const ulong kg = ulong(K >> gsh), so = ulong(row) * kg;
    float ag0 = 0.0f, au0 = 0.0f;

    if (BITS == 4) {
        const ulong wo = ulong(row) * ulong(K >> 3);
        for (int k0 = 0; k0 < K; k0 += 512) {
            const int gk = k0 + int(lane) * 16;
            if (gk >= K) break;
            const int wi = gk >> 3, g = gk >> gsh;
            const uint32_t ga = wg[wo+wi], gb = wg[wo+wi+1], ua = wu[wo+wi], ub = wu[wo+wi+1];
            const half2 hsg = half2(load_sb_h(sg_a, so+g)), hbg = half2(load_sb_h(bg_a, so+g));
            const half2 hsu = half2(load_sb_h(su_a, so+g)), hbu = half2(load_sb_h(bu_a, so+g));
            {
                const device half4* xp = (const device half4*)(x + gk);
                ag0 += dot_4bit_word(ga, hsg, hbg, xp) + dot_4bit_word(gb, hsg, hbg, xp + 2);
                au0 += dot_4bit_word(ua, hsu, hbu, xp) + dot_4bit_word(ub, hsu, hbu, xp + 2);
            }
        }
    } else if (BITS == 6) {
        const ulong wo = ulong(row) * ulong((K * 6) >> 5);
        for (int k0 = 0; k0 < K; k0 += 512) {
            const int gk = k0 + int(lane) * 16;
            if (gk >= K) break;
            const int blk = (gk >> 4) * 3, g = gk >> gsh;
            const uint32_t g0 = wg[wo+blk], g1 = wg[wo+blk+1], g2 = wg[wo+blk+2];
            const uint32_t u0 = wu[wo+blk], u1 = wu[wo+blk+1], u2 = wu[wo+blk+2];
            const float sgv = load_sb_f(sg_a, so+g), bgv = load_sb_f(bg_a, so+g);
            const float suv = load_sb_f(su_a, so+g), buv = load_sb_f(bu_a, so+g);
            {
                const device half4* xp = (const device half4*)(x + gk);
                ag0 += dot_6bit_block16(g0, g1, g2, sgv, bgv, xp);
                au0 += dot_6bit_block16(u0, u1, u2, suv, buv, xp);
            }
        }
    } else if (BITS == 3) {
        const ulong wo = ulong(row) * ulong((K * 3) >> 5);
        for (int k0 = 0; k0 < K; k0 += 1024) {
            const int gk = k0 + int(lane) * 32;
            if (gk >= K) break;
            const int blk = (gk >> 5) * 3, g = gk >> gsh;
            const uint32_t g0 = wg[wo+blk], g1 = wg[wo+blk+1], g2 = wg[wo+blk+2];
            const uint32_t u0 = wu[wo+blk], u1 = wu[wo+blk+1], u2 = wu[wo+blk+2];
            const float sgv = load_sb_f(sg_a, so+g), bgv = load_sb_f(bg_a, so+g);
            const float suv = load_sb_f(su_a, so+g), buv = load_sb_f(bu_a, so+g);
            {
                const device half4* xp = (const device half4*)(x + gk);
                ag0 += dot_3bit_block32(g0, g1, g2, sgv, bgv, xp);
                au0 += dot_3bit_block32(u0, u1, u2, suv, buv, xp);
            }
        }
    } else if (BITS == 2) {
        const ulong wo = ulong(row) * ulong(K >> 4);
        for (int k0 = 0; k0 < K; k0 += 512) {
            const int gk = k0 + int(lane) * 16;
            if (gk >= K) break;
            const int kwi = gk >> 4, g = gk >> gsh;
            const uint32_t wgv = wg[wo + kwi], wuv = wu[wo + kwi];
            const half2 hsg = half2(load_sb_h(sg_a, so+g)), hbg = half2(load_sb_h(bg_a, so+g));
            const half2 hsu = half2(load_sb_h(su_a, so+g)), hbu = half2(load_sb_h(bu_a, so+g));
            {
                const device half4* xp = (const device half4*)(x + gk);
                ag0 += dot_2bit_word(wgv, hsg, hbg, xp);
                au0 += dot_2bit_word(wuv, hsu, hbu, xp);
            }
        }
    } else {
        const ulong wo = ulong(row) * ulong(K >> 2);
        for (int k0 = 0; k0 < K; k0 += 512) {
            const int gk = k0 + int(lane) * 16;
            if (gk >= K) break;
            const int wi = gk >> 2, g = gk >> gsh;
            const uint32_t g0 = wg[wo+wi], g1 = wg[wo+wi+1], g2 = wg[wo+wi+2], g3 = wg[wo+wi+3];
            const uint32_t u0 = wu[wo+wi], u1 = wu[wo+wi+1], u2 = wu[wo+wi+2], u3 = wu[wo+wi+3];
            const float sgv = load_sb_f(sg_a, so+g), bgv = load_sb_f(bg_a, so+g);
            const float suv = load_sb_f(su_a, so+g), buv = load_sb_f(bu_a, so+g);
            {
                const device half4* xp = (const device half4*)(x + gk);
                ag0 += dot_8bit_word(g0, sgv, bgv, xp[0]) + dot_8bit_word(g1, sgv, bgv, xp[1])
                       + dot_8bit_word(g2, sgv, bgv, xp[2]) + dot_8bit_word(g3, sgv, bgv, xp[3]);
                au0 += dot_8bit_word(u0, suv, buv, xp[0]) + dot_8bit_word(u1, suv, buv, xp[1])
                       + dot_8bit_word(u2, suv, buv, xp[2]) + dot_8bit_word(u3, suv, buv, xp[3]);
            }
        }
    }
    {
        const float gv = simd_sum(ag0), uv = simd_sum(au0);
        if (lane == 0) out[row] = half((gv / (1.0f + exp(-gv))) * uv);
    }
}

#define DECL_SWIG_M1(NAME, BITS) \
kernel void NAME(device const half* x [[buffer(0)]], \
    device const uint32_t* wg [[buffer(1)]], device const ushort* sg_a [[buffer(2)]], device const ushort* bg_a [[buffer(3)]], \
    device const uint32_t* wu [[buffer(4)]], device const ushort* su_a [[buffer(5)]], device const ushort* bu_a [[buffer(6)]], \
    device half* out [[buffer(7)]], constant QMVMultiParams& p [[buffer(8)]], \
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ dense_swiglu_m1_impl<BITS>(x, wg, sg_a, bg_a, wu, su_a, bu_a, out, p, tg_x, sg, lane); }

DECL_SWIG_M1(dense_swiglu_2b_m1, 2)
DECL_SWIG_M1(dense_swiglu_3b_m1, 3)
DECL_SWIG_M1(dense_swiglu_4b_m1, 4)
DECL_SWIG_M1(dense_swiglu_6b_m1, 6)
DECL_SWIG_M1(dense_swiglu_8b_m1, 8)

// ─────────────────────── 4D. BM=8·MT, BN=32, BK=64 Compact-Half Hardware MMA ───────────────────────
// MT = jumlah tile 8-token. MT=1: verifikasi spekulatif M=4..8. MT=4: prefill M=9..32.
// Tile bobot (32 baris × 64 K) di-dekuantisasi SEKALI ke threadgroup memory lalu dipakai untuk semua
// MT tile token — inilah yang membuat prefill 32 token hanya sedikit lebih mahal dari 8 token.
inline void dequant_4bit_to_tg(const uint32_t wv, const half2 hs, const half2 hb, threadgroup half* dst) {
    const half2 c1024 = half2(1024.0h);
    const half2 p0 = fma(hs, as_type<half2>(( wv        & 0x000F000Fu) | 0x64006400u) - c1024, hb);
    const half2 p1 = fma(hs, as_type<half2>(((wv >> 4)  & 0x000F000Fu) | 0x64006400u) - c1024, hb);
    const half2 p2 = fma(hs, as_type<half2>(((wv >> 8)  & 0x000F000Fu) | 0x64006400u) - c1024, hb);
    const half2 p3 = fma(hs, as_type<half2>(((wv >> 12) & 0x000F000Fu) | 0x64006400u) - c1024, hb);
    *((threadgroup half4*)(dst))     = half4(p0.x, p1.x, p2.x, p3.x);
    *((threadgroup half4*)(dst + 4)) = half4(p0.y, p1.y, p2.y, p3.y);
}

inline void dequant_2bit_to_tg(const uint32_t wv, const half2 hs, const half2 hb, threadgroup half* dst) {
    const half2 c1024 = half2(1024.0h);
    const half2 p0 = fma(hs, as_type<half2>(( wv        & 0x00030003u) | 0x64006400u) - c1024, hb);
    const half2 p1 = fma(hs, as_type<half2>(((wv >> 2)  & 0x00030003u) | 0x64006400u) - c1024, hb);
    const half2 p2 = fma(hs, as_type<half2>(((wv >> 4)  & 0x00030003u) | 0x64006400u) - c1024, hb);
    const half2 p3 = fma(hs, as_type<half2>(((wv >> 6)  & 0x00030003u) | 0x64006400u) - c1024, hb);
    *((threadgroup half4*)(dst))      = half4(p0.x, p1.x, p2.x, p3.x);
    *((threadgroup half4*)(dst + 8))  = half4(p0.y, p1.y, p2.y, p3.y);
    const half2 p4 = fma(hs, as_type<half2>(((wv >> 8)  & 0x00030003u) | 0x64006400u) - c1024, hb);
    const half2 p5 = fma(hs, as_type<half2>(((wv >> 10) & 0x00030003u) | 0x64006400u) - c1024, hb);
    const half2 p6 = fma(hs, as_type<half2>(((wv >> 12) & 0x00030003u) | 0x64006400u) - c1024, hb);
    const half2 p7 = fma(hs, as_type<half2>(((wv >> 14) & 0x00030003u) | 0x64006400u) - c1024, hb);
    *((threadgroup half4*)(dst + 4))  = half4(p4.x, p5.x, p6.x, p7.x);
    *((threadgroup half4*)(dst + 12)) = half4(p4.y, p5.y, p6.y, p7.y);
}

// Muat tile token X[0..8·MT, k0..k0+64] ke Xs (baris di luar M diisi nol)
template <int MT>
inline void load_x_tile(device const half* x, int M, int K, int k0, threadgroup half* Xs, uint tid) {
    const int xm = int(tid) >> 4, xk = (int(tid) & 15) * 4;
    #pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int m = xm + 8 * t;
        *((threadgroup half4*)(Xs + m * 64 + xk)) = (m < M)
            ? *((const device half4*)(x + m * K + k0 + xk)) : half4(0.0h);
    }
}

// Dekuantisasi generik 16 nilai berurutan (bit-stream LSB-first ala MLX) untuk 3/6/8-bit.
// k kelipatan 16 → offset bit awal: 8-bit & 6-bit selalu 0, 3-bit 0 atau 16. Tidak membaca melewati blok.
template <int BITS>
inline void dequant_gen16_to_tg(device const uint32_t* wrow, int k, float s, float b, threadgroup half* dst) {
    constexpr uint MASK = (1u << BITS) - 1u;
    constexpr int NW = (16 * BITS + 31) / 32 + 1;
    const uint bit0 = uint(k) * uint(BITS);
    const device uint32_t* p = wrow + (bit0 >> 5);
    const uint sh = bit0 & 31u;
    uint a[NW];
    #pragma unroll
    for (int i = 0; i < NW; ++i) a[i] = (uint(i) * 32u < sh + 16u * uint(BITS)) ? p[i] : 0u;
    half v[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint pos = sh + uint(j) * uint(BITS), wi = pos >> 5, o = pos & 31u;
        uint q = a[wi] >> o;
        if (o + uint(BITS) > 32u) q |= a[wi + 1] << (32u - o);
        v[j] = half(fma(float(q & MASK), s, b));
    }
    #pragma unroll
    for (int j = 0; j < 16; j += 4) *((threadgroup half4*)(dst + j)) = half4(v[j], v[j + 1], v[j + 2], v[j + 3]);
}

// Dekuantisasi tile bobot 32 baris × 64 K (4 thread per baris, 16 nilai per thread)
template <int BITS>
inline void load_w_tile(device const uint32_t* w, device const ushort* scales, device const ushort* biases,
                        int r, int K, int KG, int gsh, int k0, threadgroup half* Ws, uint tid) {
    constexpr int WS = 72;
    const int r_off = int(tid) >> 2, wi = int(tid) & 3;
    const ulong s_off = ulong(r) * ulong(KG) + ulong((k0 + wi * 16) >> gsh);
    const half2 hs = half2(load_sb_h(scales, s_off));
    const half2 hb = half2(load_sb_h(biases, s_off));
    threadgroup half* w_dst = Ws + r_off * WS + wi * 16;
    if (BITS == 4) {
        const ulong w_idx = ulong(r) * ulong(K >> 3) + ulong((k0 >> 3) + wi * 2);
        dequant_4bit_to_tg(w[w_idx],     hs, hb, w_dst);
        dequant_4bit_to_tg(w[w_idx + 1], hs, hb, w_dst + 8);
    } else if (BITS == 2) {
        dequant_2bit_to_tg(w[ulong(r) * ulong(K >> 4) + ulong((k0 >> 4) + wi)], hs, hb, w_dst);
    } else {
        const ulong row_words = ulong((K * BITS) >> 5);
        dequant_gen16_to_tg<BITS>(w + ulong(r) * row_words, k0 + wi * 16, float(hs.x), float(hb.x), w_dst);
    }
}

// Akumulator MMA sebagai variabel bernama (c0..c3), BUKAN array simdgroup_matrix.
// Versi array (c[MT]) + loop dengan break dinamis membuat compiler Metal menaruh akumulator di memori:
// terukur 1.5–1.6× lebih lambat di M=8 (Qwythos-9B FFN 32→50 ms). MT adalah konstanta template, jadi
// cabang `MT > 1` hilang total pada varian mma8.
#define MMA_ACC_TILE(XS, WSG, C0, C1, C2, C3) \
    _Pragma("unroll") \
    for (int kk = 0; kk < 64; kk += 8) { \
        simdgroup_half8x8 bt, a; \
        simdgroup_load(bt, (WSG) + kk, 72, ulong2(0, 0), true); \
        simdgroup_load(a, (XS) + kk, 64); \
        simdgroup_multiply_accumulate(C0, a, bt, C0); \
        if (MT > 1) { \
            if (M > 8)  { simdgroup_load(a, (XS) + 8 * 64 + kk, 64);  simdgroup_multiply_accumulate(C1, a, bt, C1); } \
            if (M > 16) { simdgroup_load(a, (XS) + 16 * 64 + kk, 64); simdgroup_multiply_accumulate(C2, a, bt, C2); } \
            if (M > 24) { simdgroup_load(a, (XS) + 24 * 64 + kk, 64); simdgroup_multiply_accumulate(C3, a, bt, C3); } \
        } \
    }

inline void qmm_store_tile(simdgroup_float8x8 c, int m0, threadgroup float* cbuf, device half* out,
                           int M, int N, int n_base, uint lane) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(c, cbuf, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int q = 0; q < 2; ++q) {
        const int idx = int(lane) * 2 + q, m = m0 + (idx >> 3), col = n_base + (idx & 7);
        if (m < M && col < N) {
            if (ADD_RES_C) out[m * N + col] += half(cbuf[idx]);
            else           out[m * N + col]  = half(cbuf[idx]);
        }
    }
}

template <int BITS, int MT>
inline void qmm_bk64_impl(
    device const half* x, device const uint32_t* w, device const ushort* scales, device const ushort* biases,
    device half* out, QMVMultiParams p,
    threadgroup half* Xs, threadgroup half* Ws, threadgroup float* Cs,
    uint tg_x, uint tid, uint sg, uint lane)
{
    constexpr int BK = 64, WS = 72;
    const int M = p.M, K = p.K, N = p.N, gsh = p.gs_shift;
    const int KG = K >> gsh;
    const int row_base = int(tg_x) * 32;
    const int r = min(row_base + (int(tid) >> 2), N - 1);

    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), c1 = c0, c2 = c0, c3 = c0;
    const threadgroup half* w_sg = Ws + (int(sg) * 8) * WS;
    for (int k0 = 0; k0 < K; k0 += BK) {
        load_x_tile<MT>(x, M, K, k0, Xs, tid);
        load_w_tile<BITS>(w, scales, biases, r, K, KG, gsh, k0, Ws, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        MMA_ACC_TILE(Xs, w_sg, c0, c1, c2, c3)
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* cbuf = Cs + int(sg) * 64;
    const int n_base = row_base + int(sg) * 8;
    qmm_store_tile(c0, 0, cbuf, out, M, N, n_base, lane);
    if (MT > 1) {
        if (M > 8)  qmm_store_tile(c1, 8,  cbuf, out, M, N, n_base, lane);
        if (M > 16) qmm_store_tile(c2, 16, cbuf, out, M, N, n_base, lane);
        if (M > 24) qmm_store_tile(c3, 24, cbuf, out, M, N, n_base, lane);
    }
}

#define DECL_QMM(NAME, BITS, MT) \
[[max_total_threads_per_threadgroup(128)]] \
kernel void NAME(device const half* x [[buffer(0)]], device const uint32_t* w [[buffer(1)]], \
    device const ushort* s [[buffer(2)]], device const ushort* b [[buffer(3)]], device half* out [[buffer(4)]], \
    constant QMVMultiParams& p [[buffer(5)]], \
    uint tg_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup half Xs[8 * MT * 64], Ws[32 * 72]; threadgroup float Cs[4 * 64]; \
    qmm_bk64_impl<BITS, MT>(x, w, s, b, out, p, Xs, Ws, Cs, tg_x, tid, sg, lane); \
}
DECL_QMM(qmm_4b_mma8, 4, 1)
DECL_QMM(qmm_2b_mma8, 2, 1)
DECL_QMM(qmm_4b_mmaP, 4, 4)
DECL_QMM(qmm_2b_mmaP, 2, 4)
DECL_QMM(qmm_3b_mma8, 3, 1)
DECL_QMM(qmm_3b_mmaP, 3, 4)
DECL_QMM(qmm_6b_mma8, 6, 1)
DECL_QMM(qmm_6b_mmaP, 6, 4)
DECL_QMM(qmm_8b_mma8, 8, 1)
DECL_QMM(qmm_8b_mmaP, 8, 4)

inline void swiglu_store_tile(simdgroup_float8x8 cg, simdgroup_float8x8 cu, int m0,
                              threadgroup float* gbuf, threadgroup float* ubuf, device half* out,
                              int M, int N, int n_base, uint lane) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(cg, gbuf, 8);
    simdgroup_store(cu, ubuf, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int q = 0; q < 2; ++q) {
        const int idx = int(lane) * 2 + q, m = m0 + (idx >> 3), col = n_base + (idx & 7);
        if (m < M && col < N) {
            const float gv = gbuf[idx];
            out[m * N + col] = half((gv / (1.0f + exp(-gv))) * ubuf[idx]);
        }
    }
}

template <int BITS, int MT>
inline void swiglu_bk64_impl(
    device const half* x,
    device const uint32_t* wg, device const ushort* sg_a, device const ushort* bg_a,
    device const uint32_t* wu, device const ushort* su_a, device const ushort* bu_a,
    device half* out, QMVMultiParams p,
    threadgroup half* Xs, threadgroup half* Ws, threadgroup float* Cg_s, threadgroup float* Cu_s,
    uint tg_x, uint tid, uint sg, uint lane)
{
    constexpr int BK = 64, WS = 72;
    const int M = p.M, K = p.K, N = p.N, gsh = p.gs_shift, KG = K >> gsh;
    const int row_base = int(tg_x) * 32;
    const int r = min(row_base + (int(tid) >> 2), N - 1);

    simdgroup_float8x8 g0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), g1 = g0, g2 = g0, g3 = g0;
    simdgroup_float8x8 u0 = g0, u1 = g0, u2 = g0, u3 = g0;
    const threadgroup half* w_sg = Ws + (int(sg) * 8) * WS;

    for (int k0 = 0; k0 < K; k0 += BK) {
        load_x_tile<MT>(x, M, K, k0, Xs, tid);
        load_w_tile<BITS>(wg, sg_a, bg_a, r, K, KG, gsh, k0, Ws, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        MMA_ACC_TILE(Xs, w_sg, g0, g1, g2, g3)
        threadgroup_barrier(mem_flags::mem_threadgroup);

        load_w_tile<BITS>(wu, su_a, bu_a, r, K, KG, gsh, k0, Ws, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        MMA_ACC_TILE(Xs, w_sg, u0, u1, u2, u3)
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* gbuf = Cg_s + int(sg) * 64;
    threadgroup float* ubuf = Cu_s + int(sg) * 64;
    const int n_base = row_base + int(sg) * 8;
    swiglu_store_tile(g0, u0, 0, gbuf, ubuf, out, M, N, n_base, lane);
    if (MT > 1) {
        if (M > 8)  swiglu_store_tile(g1, u1, 8,  gbuf, ubuf, out, M, N, n_base, lane);
        if (M > 16) swiglu_store_tile(g2, u2, 16, gbuf, ubuf, out, M, N, n_base, lane);
        if (M > 24) swiglu_store_tile(g3, u3, 24, gbuf, ubuf, out, M, N, n_base, lane);
    }
}

#define DECL_SWIG_MMA(NAME, BITS, MT) \
[[max_total_threads_per_threadgroup(128)]] \
kernel void NAME(device const half* x [[buffer(0)]], \
    device const uint32_t* wg [[buffer(1)]], device const ushort* sg_a [[buffer(2)]], device const ushort* bg_a [[buffer(3)]], \
    device const uint32_t* wu [[buffer(4)]], device const ushort* su_a [[buffer(5)]], device const ushort* bu_a [[buffer(6)]], \
    device half* out [[buffer(7)]], constant QMVMultiParams& p [[buffer(8)]], \
    uint tg_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup half Xs[8 * MT * 64], Ws[32 * 72]; threadgroup float Cg_s[4 * 64], Cu_s[4 * 64]; \
    swiglu_bk64_impl<BITS, MT>(x, wg, sg_a, bg_a, wu, su_a, bu_a, out, p, Xs, Ws, Cg_s, Cu_s, tg_x, tid, sg, lane); \
}
DECL_SWIG_MMA(dense_swiglu_4b_mma8, 4, 1)
DECL_SWIG_MMA(dense_swiglu_2b_mma8, 2, 1)
DECL_SWIG_MMA(dense_swiglu_4b_mmaP, 4, 4)
DECL_SWIG_MMA(dense_swiglu_2b_mmaP, 2, 4)
DECL_SWIG_MMA(dense_swiglu_3b_mma8, 3, 1)
DECL_SWIG_MMA(dense_swiglu_3b_mmaP, 3, 4)
DECL_SWIG_MMA(dense_swiglu_6b_mma8, 6, 1)
DECL_SWIG_MMA(dense_swiglu_6b_mmaP, 6, 4)
DECL_SWIG_MMA(dense_swiglu_8b_mma8, 8, 1)
DECL_SWIG_MMA(dense_swiglu_8b_mmaP, 8, 4)

// ─────────────────────── 4G. Prefill GEMM (M=9..MAX_P): tile 32 token × 64 baris bobot, grid (N/64, M/32) ───────────────────────
// 4 simdgroup, masing-masing 16 token × 32 baris = 8 akumulator. Per langkah kk: 2 load A + 4 load B untuk
// 8 MMA (0.75 load/MMA) vs kernel mmaP 1.25 load/MMA. Dekuantisasi 64 baris dibagi untuk 32 token.
#define GEMM_LD 72

template <int BITS>
inline void dequant_row16(device const uint32_t* w, device const ushort* scales, device const ushort* biases,
                          int r, int K, int KG, int gsh, int kidx, threadgroup half* dst) {
    const ulong s_off = ulong(r) * ulong(KG) + ulong(kidx >> gsh);
    const half2 hs = half2(load_sb_h(scales, s_off));
    const half2 hb = half2(load_sb_h(biases, s_off));
    if (BITS == 4) {
        const ulong wi = ulong(r) * ulong(K >> 3) + ulong(kidx >> 3);
        dequant_4bit_to_tg(w[wi],     hs, hb, dst);
        dequant_4bit_to_tg(w[wi + 1], hs, hb, dst + 8);
    } else if (BITS == 2) {
        dequant_2bit_to_tg(w[ulong(r) * ulong(K >> 4) + ulong(kidx >> 4)], hs, hb, dst);
    } else {
        dequant_gen16_to_tg<BITS>(w + ulong(r) * ulong((K * BITS) >> 5), kidx, float(hs.x), float(hb.x), dst);
    }
}

inline void gemm_load_x(device const half* x, int M, int K, int k0, threadgroup half* Xs, uint tid) {
    const int m = int(tid) >> 2, kq = (int(tid) & 3) * 16;
    threadgroup half4* d = (threadgroup half4*)(Xs + m * GEMM_LD + kq);
    if (m < M) {
        const device half4* s = (const device half4*)(x + m * K + k0 + kq);
        d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = s[3];
    } else {
        d[0] = half4(0.0h); d[1] = half4(0.0h); d[2] = half4(0.0h); d[3] = half4(0.0h);
    }
}

template <int BITS>
inline void gemm_load_w(device const uint32_t* w, device const ushort* scales, device const ushort* biases,
                        int row_base, int N, int K, int KG, int gsh, int k0, threadgroup half* Ws, uint tid) {
    const int r_off = int(tid) >> 1, r = min(row_base + r_off, N - 1);
    const int kq = (int(tid) & 1) * 32;
    dequant_row16<BITS>(w, scales, biases, r, K, KG, gsh, k0 + kq,      Ws + r_off * GEMM_LD + kq);
    dequant_row16<BITS>(w, scales, biases, r, K, KG, gsh, k0 + kq + 16, Ws + r_off * GEMM_LD + kq + 16);
}

#define GEMM_MMA(C00, C01, C02, C03, C10, C11, C12, C13) \
    _Pragma("unroll") \
    for (int kk = 0; kk < 64; kk += 8) { \
        simdgroup_half8x8 a0, a1, b0, b1, b2, b3; \
        simdgroup_load(a0, xs_sg + kk, GEMM_LD); \
        simdgroup_load(a1, xs_sg + 8 * GEMM_LD + kk, GEMM_LD); \
        simdgroup_load(b0, ws_sg + kk, GEMM_LD, ulong2(0, 0), true); \
        simdgroup_load(b1, ws_sg + 8 * GEMM_LD + kk, GEMM_LD, ulong2(0, 0), true); \
        simdgroup_load(b2, ws_sg + 16 * GEMM_LD + kk, GEMM_LD, ulong2(0, 0), true); \
        simdgroup_load(b3, ws_sg + 24 * GEMM_LD + kk, GEMM_LD, ulong2(0, 0), true); \
        simdgroup_multiply_accumulate(C00, a0, b0, C00); simdgroup_multiply_accumulate(C01, a0, b1, C01); \
        simdgroup_multiply_accumulate(C02, a0, b2, C02); simdgroup_multiply_accumulate(C03, a0, b3, C03); \
        simdgroup_multiply_accumulate(C10, a1, b0, C10); simdgroup_multiply_accumulate(C11, a1, b1, C11); \
        simdgroup_multiply_accumulate(C12, a1, b2, C12); simdgroup_multiply_accumulate(C13, a1, b3, C13); \
    }

template <int BITS>
inline void qmm_gemm_impl(
    device const half* x, device const uint32_t* w, device const ushort* scales, device const ushort* biases,
    device half* out, QMVMultiParams p, threadgroup half* Xs, threadgroup half* Ws, threadgroup float* Cs,
    uint tg_x, uint tid, uint sg, uint lane)
{
    const int M = p.M, K = p.K, N = p.N, gsh = p.gs_shift, KG = K >> gsh;
    const int row_base = int(tg_x) * 64;
    const int sm = int(sg) >> 1, sn = int(sg) & 1;
    const threadgroup half* xs_sg = Xs + (sm * 16) * GEMM_LD;
    const threadgroup half* ws_sg = Ws + (sn * 32) * GEMM_LD;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00;
    for (int k0 = 0; k0 < K; k0 += 64) {
        gemm_load_x(x, M, K, k0, Xs, tid);
        gemm_load_w<BITS>(w, scales, biases, row_base, N, K, KG, gsh, k0, Ws, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sm * 16 < M) { GEMM_MMA(c00, c01, c02, c03, c10, c11, c12, c13) }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* cbuf = Cs + int(sg) * 64;
    const int m0 = sm * 16, n0 = row_base + sn * 32;
    qmm_store_tile(c00, m0,     cbuf, out, M, N, n0,      lane);
    qmm_store_tile(c01, m0,     cbuf, out, M, N, n0 + 8,  lane);
    qmm_store_tile(c02, m0,     cbuf, out, M, N, n0 + 16, lane);
    qmm_store_tile(c03, m0,     cbuf, out, M, N, n0 + 24, lane);
    qmm_store_tile(c10, m0 + 8, cbuf, out, M, N, n0,      lane);
    qmm_store_tile(c11, m0 + 8, cbuf, out, M, N, n0 + 8,  lane);
    qmm_store_tile(c12, m0 + 8, cbuf, out, M, N, n0 + 16, lane);
    qmm_store_tile(c13, m0 + 8, cbuf, out, M, N, n0 + 24, lane);
}

template <int BITS>
inline void swiglu_gemm_impl(
    device const half* x,
    device const uint32_t* wg, device const ushort* sg_a, device const ushort* bg_a,
    device const uint32_t* wu, device const ushort* su_a, device const ushort* bu_a,
    device half* out, QMVMultiParams p, threadgroup half* Xs, threadgroup half* Ws,
    threadgroup float* Cg_s, threadgroup float* Cu_s, uint tg_x, uint tid, uint sg, uint lane)
{
    const int M = p.M, K = p.K, N = p.N, gsh = p.gs_shift, KG = K >> gsh;
    const int row_base = int(tg_x) * 64;
    const int sm = int(sg) >> 1, sn = int(sg) & 1;
    const threadgroup half* xs_sg = Xs + (sm * 16) * GEMM_LD;
    const threadgroup half* ws_sg = Ws + (sn * 32) * GEMM_LD;

    simdgroup_float8x8 g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g01 = g00, g02 = g00, g03 = g00, g10 = g00, g11 = g00, g12 = g00, g13 = g00;
    simdgroup_float8x8 u00 = g00, u01 = g00, u02 = g00, u03 = g00, u10 = g00, u11 = g00, u12 = g00, u13 = g00;
    for (int k0 = 0; k0 < K; k0 += 64) {
        gemm_load_x(x, M, K, k0, Xs, tid);
        gemm_load_w<BITS>(wg, sg_a, bg_a, row_base, N, K, KG, gsh, k0, Ws, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sm * 16 < M) { GEMM_MMA(g00, g01, g02, g03, g10, g11, g12, g13) }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_load_w<BITS>(wu, su_a, bu_a, row_base, N, K, KG, gsh, k0, Ws, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sm * 16 < M) { GEMM_MMA(u00, u01, u02, u03, u10, u11, u12, u13) }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* gbuf = Cg_s + int(sg) * 64;
    threadgroup float* ubuf = Cu_s + int(sg) * 64;
    const int m0 = sm * 16, n0 = row_base + sn * 32;
    swiglu_store_tile(g00, u00, m0,     gbuf, ubuf, out, M, N, n0,      lane);
    swiglu_store_tile(g01, u01, m0,     gbuf, ubuf, out, M, N, n0 + 8,  lane);
    swiglu_store_tile(g02, u02, m0,     gbuf, ubuf, out, M, N, n0 + 16, lane);
    swiglu_store_tile(g03, u03, m0,     gbuf, ubuf, out, M, N, n0 + 24, lane);
    swiglu_store_tile(g10, u10, m0 + 8, gbuf, ubuf, out, M, N, n0,      lane);
    swiglu_store_tile(g11, u11, m0 + 8, gbuf, ubuf, out, M, N, n0 + 8,  lane);
    swiglu_store_tile(g12, u12, m0 + 8, gbuf, ubuf, out, M, N, n0 + 16, lane);
    swiglu_store_tile(g13, u13, m0 + 8, gbuf, ubuf, out, M, N, n0 + 24, lane);
}

#define DECL_QMM_GEMM(NAME, BITS) \
[[max_total_threads_per_threadgroup(128)]] \
kernel void NAME(device const half* x [[buffer(0)]], device const uint32_t* w [[buffer(1)]], \
    device const ushort* s [[buffer(2)]], device const ushort* b [[buffer(3)]], device half* out [[buffer(4)]], \
    constant QMVMultiParams& p [[buffer(5)]], \
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup half Xs[32 * GEMM_LD], Ws[64 * GEMM_LD]; threadgroup float Cs[4 * 64]; \
    const int mb = int(tgp.y) * 32; QMVMultiParams q = p; q.M = min(32, p.M - mb); \
    qmm_gemm_impl<BITS>(x + ulong(mb) * ulong(p.K), w, s, b, out + ulong(mb) * ulong(p.N), q, Xs, Ws, Cs, tgp.x, tid, sg, lane); \
}
#define DECL_SWIG_GEMM(NAME, BITS) \
[[max_total_threads_per_threadgroup(128)]] \
kernel void NAME(device const half* x [[buffer(0)]], \
    device const uint32_t* wg [[buffer(1)]], device const ushort* sg_a [[buffer(2)]], device const ushort* bg_a [[buffer(3)]], \
    device const uint32_t* wu [[buffer(4)]], device const ushort* su_a [[buffer(5)]], device const ushort* bu_a [[buffer(6)]], \
    device half* out [[buffer(7)]], constant QMVMultiParams& p [[buffer(8)]], \
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup half Xs[32 * GEMM_LD], Ws[64 * GEMM_LD]; threadgroup float Cg_s[4 * 64], Cu_s[4 * 64]; \
    const int mb = int(tgp.y) * 32; QMVMultiParams q = p; q.M = min(32, p.M - mb); \
    swiglu_gemm_impl<BITS>(x + ulong(mb) * ulong(p.K), wg, sg_a, bg_a, wu, su_a, bu_a, out + ulong(mb) * ulong(p.N), q, \
                           Xs, Ws, Cg_s, Cu_s, tgp.x, tid, sg, lane); \
}
DECL_QMM_GEMM(qmm_2b_gemm, 2)
DECL_SWIG_GEMM(dense_swiglu_2b_gemm, 2)
DECL_QMM_GEMM(qmm_3b_gemm, 3)
DECL_SWIG_GEMM(dense_swiglu_3b_gemm, 3)
DECL_QMM_GEMM(qmm_4b_gemm, 4)
DECL_SWIG_GEMM(dense_swiglu_4b_gemm, 4)
DECL_QMM_GEMM(qmm_6b_gemm, 6)
DECL_SWIG_GEMM(dense_swiglu_6b_gemm, 6)
DECL_QMM_GEMM(qmm_8b_gemm, 8)
DECL_SWIG_GEMM(dense_swiglu_8b_gemm, 8)

// ─── 1.7.3.dev6 (salinan dari engine qwen35, 1.7.3.dev5): GEMM prefill tile 64 token, 4-bit & 6-bit (default sejak 1.7.3.dev6; BIHABA_GEMM64=0 → kernel lama) ───
// qmm: TG = 64 token × 64 fitur, 4 simdgroup 2×2, tiap sg 32×32 (16 akumulator 8×8) → 8 simdgroup_load per 16 MMA
// (lama 6 per 8). swiglu: TG = 64 token × 32 fitur, Ws memuat 32 baris gate + 32 baris up dalam SATU fase
// (barrier per langkah K: 2, lama 4); tiap sg 32 token × 16 fitur, gate 8 + up 8 akumulator.
// Urutan akumulasi per elemen keluaran (k0, lalu kk per 8) dan posisi dalam blok 8×8 sama → diharapkan bit-identik.
inline void gemm_load_x64(device const half* x, int M, int K, int k0, threadgroup half* Xs, uint tid) {
    const int m = int(tid) >> 1, kq = (int(tid) & 1) * 32;
    threadgroup half4* d = (threadgroup half4*)(Xs + m * GEMM_LD + kq);
    if (m < M) {
        const device half4* src = (const device half4*)(x + m * K + k0 + kq);
        for (int i = 0; i < 8; ++i) d[i] = src[i];
    } else {
        for (int i = 0; i < 8; ++i) d[i] = half4(0.0h);
    }
}

template <int BITS>
inline void qmm_gemm64_impl(
    device const half* x, device const uint32_t* w, device const ushort* scales, device const ushort* biases,
    device half* out, QMVMultiParams p, threadgroup half* Xs, threadgroup half* Ws, threadgroup float* Cs,
    uint tg_x, uint tid, uint sg, uint lane)
{
    const int M = p.M, K = p.K, N = p.N, gsh = p.gs_shift, KG = K >> gsh;
    const int row_base = int(tg_x) * 64;
    const int sm = int(sg) >> 1, sn = int(sg) & 1;
    const threadgroup half* xs_sg = Xs + (sm * 32) * GEMM_LD;
    const threadgroup half* ws_sg = Ws + (sn * 32) * GEMM_LD;
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00;
    simdgroup_float8x8 c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
    const bool act = sm * 32 < M;
    for (int k0 = 0; k0 < K; k0 += 64) {
        gemm_load_x64(x, M, K, k0, Xs, tid);
        gemm_load_w<BITS>(w, scales, biases, row_base, N, K, KG, gsh, k0, Ws, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (act) {
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3;
                simdgroup_load(a0, xs_sg + kk, GEMM_LD);
                simdgroup_load(a1, xs_sg + 8 * GEMM_LD + kk, GEMM_LD);
                simdgroup_load(a2, xs_sg + 16 * GEMM_LD + kk, GEMM_LD);
                simdgroup_load(a3, xs_sg + 24 * GEMM_LD + kk, GEMM_LD);
                simdgroup_load(b0, ws_sg + kk, GEMM_LD, ulong2(0, 0), true);
                simdgroup_load(b1, ws_sg + 8 * GEMM_LD + kk, GEMM_LD, ulong2(0, 0), true);
                simdgroup_load(b2, ws_sg + 16 * GEMM_LD + kk, GEMM_LD, ulong2(0, 0), true);
                simdgroup_load(b3, ws_sg + 24 * GEMM_LD + kk, GEMM_LD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00); simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c02, a0, b2, c02); simdgroup_multiply_accumulate(c03, a0, b3, c03);
                simdgroup_multiply_accumulate(c10, a1, b0, c10); simdgroup_multiply_accumulate(c11, a1, b1, c11);
                simdgroup_multiply_accumulate(c12, a1, b2, c12); simdgroup_multiply_accumulate(c13, a1, b3, c13);
                simdgroup_multiply_accumulate(c20, a2, b0, c20); simdgroup_multiply_accumulate(c21, a2, b1, c21);
                simdgroup_multiply_accumulate(c22, a2, b2, c22); simdgroup_multiply_accumulate(c23, a2, b3, c23);
                simdgroup_multiply_accumulate(c30, a3, b0, c30); simdgroup_multiply_accumulate(c31, a3, b1, c31);
                simdgroup_multiply_accumulate(c32, a3, b2, c32); simdgroup_multiply_accumulate(c33, a3, b3, c33);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* cbuf = Cs + int(sg) * 64;
    const int m0 = sm * 32, n0 = row_base + sn * 32;
    qmm_store_tile(c00, m0,      cbuf, out, M, N, n0,      lane); qmm_store_tile(c01, m0,      cbuf, out, M, N, n0 + 8,  lane);
    qmm_store_tile(c02, m0,      cbuf, out, M, N, n0 + 16, lane); qmm_store_tile(c03, m0,      cbuf, out, M, N, n0 + 24, lane);
    qmm_store_tile(c10, m0 + 8,  cbuf, out, M, N, n0,      lane); qmm_store_tile(c11, m0 + 8,  cbuf, out, M, N, n0 + 8,  lane);
    qmm_store_tile(c12, m0 + 8,  cbuf, out, M, N, n0 + 16, lane); qmm_store_tile(c13, m0 + 8,  cbuf, out, M, N, n0 + 24, lane);
    qmm_store_tile(c20, m0 + 16, cbuf, out, M, N, n0,      lane); qmm_store_tile(c21, m0 + 16, cbuf, out, M, N, n0 + 8,  lane);
    qmm_store_tile(c22, m0 + 16, cbuf, out, M, N, n0 + 16, lane); qmm_store_tile(c23, m0 + 16, cbuf, out, M, N, n0 + 24, lane);
    qmm_store_tile(c30, m0 + 24, cbuf, out, M, N, n0,      lane); qmm_store_tile(c31, m0 + 24, cbuf, out, M, N, n0 + 8,  lane);
    qmm_store_tile(c32, m0 + 24, cbuf, out, M, N, n0 + 16, lane); qmm_store_tile(c33, m0 + 24, cbuf, out, M, N, n0 + 24, lane);
}

template <int BITS>
inline void swiglu_gemm64_impl(
    device const half* x,
    device const uint32_t* wg, device const ushort* sg_a, device const ushort* bg_a,
    device const uint32_t* wu, device const ushort* su_a, device const ushort* bu_a,
    device half* out, QMVMultiParams p, threadgroup half* Xs, threadgroup half* Ws,
    threadgroup float* Cg_s, threadgroup float* Cu_s, uint tg_x, uint tid, uint sg, uint lane)
{
    const int M = p.M, K = p.K, N = p.N, gsh = p.gs_shift, KG = K >> gsh;
    const int row_base = int(tg_x) * 32;
    const int sm = int(sg) >> 1, sn = int(sg) & 1;
    const threadgroup half* xs_sg = Xs + (sm * 32) * GEMM_LD;
    const threadgroup half* wg_sg = Ws + (sn * 16) * GEMM_LD;          // baris 0..31 = gate
    const threadgroup half* wu_sg = Ws + (32 + sn * 16) * GEMM_LD;     // baris 32..63 = up
    // loader: thread → (baris Ws = tid>>1, separuh K); baris < 32 dari gate, sisanya dari up
    const int r_off = int(tid) >> 1, kq = (int(tid) & 1) * 32;
    const bool is_up = r_off >= 32;
    const int r = min(row_base + (r_off & 31), N - 1);
    device const uint32_t* wsrc = is_up ? wu : wg;
    device const ushort* ssrc = is_up ? su_a : sg_a;
    device const ushort* bsrc = is_up ? bu_a : bg_a;
    simdgroup_float8x8 g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g01 = g00, g10 = g00, g11 = g00, g20 = g00, g21 = g00, g30 = g00, g31 = g00;
    simdgroup_float8x8 u00 = g00, u01 = g00, u10 = g00, u11 = g00, u20 = g00, u21 = g00, u30 = g00, u31 = g00;
    const bool act = sm * 32 < M;
    for (int k0 = 0; k0 < K; k0 += 64) {
        gemm_load_x64(x, M, K, k0, Xs, tid);
        dequant_row16<BITS>(wsrc, ssrc, bsrc, r, K, KG, gsh, k0 + kq,      Ws + r_off * GEMM_LD + kq);
        dequant_row16<BITS>(wsrc, ssrc, bsrc, r, K, KG, gsh, k0 + kq + 16, Ws + r_off * GEMM_LD + kq + 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (act) {
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 a0, a1, a2, a3, bg0, bg1, bu0, bu1;
                simdgroup_load(a0, xs_sg + kk, GEMM_LD);
                simdgroup_load(a1, xs_sg + 8 * GEMM_LD + kk, GEMM_LD);
                simdgroup_load(a2, xs_sg + 16 * GEMM_LD + kk, GEMM_LD);
                simdgroup_load(a3, xs_sg + 24 * GEMM_LD + kk, GEMM_LD);
                simdgroup_load(bg0, wg_sg + kk, GEMM_LD, ulong2(0, 0), true);
                simdgroup_load(bg1, wg_sg + 8 * GEMM_LD + kk, GEMM_LD, ulong2(0, 0), true);
                simdgroup_load(bu0, wu_sg + kk, GEMM_LD, ulong2(0, 0), true);
                simdgroup_load(bu1, wu_sg + 8 * GEMM_LD + kk, GEMM_LD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(g00, a0, bg0, g00); simdgroup_multiply_accumulate(g01, a0, bg1, g01);
                simdgroup_multiply_accumulate(g10, a1, bg0, g10); simdgroup_multiply_accumulate(g11, a1, bg1, g11);
                simdgroup_multiply_accumulate(g20, a2, bg0, g20); simdgroup_multiply_accumulate(g21, a2, bg1, g21);
                simdgroup_multiply_accumulate(g30, a3, bg0, g30); simdgroup_multiply_accumulate(g31, a3, bg1, g31);
                simdgroup_multiply_accumulate(u00, a0, bu0, u00); simdgroup_multiply_accumulate(u01, a0, bu1, u01);
                simdgroup_multiply_accumulate(u10, a1, bu0, u10); simdgroup_multiply_accumulate(u11, a1, bu1, u11);
                simdgroup_multiply_accumulate(u20, a2, bu0, u20); simdgroup_multiply_accumulate(u21, a2, bu1, u21);
                simdgroup_multiply_accumulate(u30, a3, bu0, u30); simdgroup_multiply_accumulate(u31, a3, bu1, u31);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* gbuf = Cg_s + int(sg) * 64;
    threadgroup float* ubuf = Cu_s + int(sg) * 64;
    const int m0 = sm * 32, n0 = row_base + sn * 16;
    swiglu_store_tile(g00, u00, m0,      gbuf, ubuf, out, M, N, n0,     lane); swiglu_store_tile(g01, u01, m0,      gbuf, ubuf, out, M, N, n0 + 8, lane);
    swiglu_store_tile(g10, u10, m0 + 8,  gbuf, ubuf, out, M, N, n0,     lane); swiglu_store_tile(g11, u11, m0 + 8,  gbuf, ubuf, out, M, N, n0 + 8, lane);
    swiglu_store_tile(g20, u20, m0 + 16, gbuf, ubuf, out, M, N, n0,     lane); swiglu_store_tile(g21, u21, m0 + 16, gbuf, ubuf, out, M, N, n0 + 8, lane);
    swiglu_store_tile(g30, u30, m0 + 24, gbuf, ubuf, out, M, N, n0,     lane); swiglu_store_tile(g31, u31, m0 + 24, gbuf, ubuf, out, M, N, n0 + 8, lane);
}

#define DECL_QMM_GEMM64(NAME, BITS) \
[[max_total_threads_per_threadgroup(128)]] \
kernel void NAME(device const half* x [[buffer(0)]], device const uint32_t* w [[buffer(1)]], \
    device const ushort* s [[buffer(2)]], device const ushort* b [[buffer(3)]], device half* out [[buffer(4)]], \
    constant QMVMultiParams& p [[buffer(5)]], \
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup half Xs[64 * GEMM_LD], Ws[64 * GEMM_LD]; threadgroup float Cs[4 * 64]; \
    const int mb = int(tgp.y) * 64; QMVMultiParams q = p; q.M = min(64, p.M - mb); \
    qmm_gemm64_impl<BITS>(x + ulong(mb) * ulong(p.K), w, s, b, out + ulong(mb) * ulong(p.N), q, Xs, Ws, Cs, tgp.x, tid, sg, lane); \
}
#define DECL_SWIG_GEMM64(NAME, BITS) \
[[max_total_threads_per_threadgroup(128)]] \
kernel void NAME(device const half* x [[buffer(0)]], \
    device const uint32_t* wg [[buffer(1)]], device const ushort* sg_a [[buffer(2)]], device const ushort* bg_a [[buffer(3)]], \
    device const uint32_t* wu [[buffer(4)]], device const ushort* su_a [[buffer(5)]], device const ushort* bu_a [[buffer(6)]], \
    device half* out [[buffer(7)]], constant QMVMultiParams& p [[buffer(8)]], \
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup half Xs[64 * GEMM_LD], Ws[64 * GEMM_LD]; threadgroup float Cg_s[4 * 64], Cu_s[4 * 64]; \
    const int mb = int(tgp.y) * 64; QMVMultiParams q = p; q.M = min(64, p.M - mb); \
    swiglu_gemm64_impl<BITS>(x + ulong(mb) * ulong(p.K), wg, sg_a, bg_a, wu, su_a, bu_a, out + ulong(mb) * ulong(p.N), q, \
                             Xs, Ws, Cg_s, Cu_s, tgp.x, tid, sg, lane); \
}
DECL_QMM_GEMM64(qmm_4b_gemm64, 4)
DECL_SWIG_GEMM64(dense_swiglu_4b_gemm64, 4)
DECL_QMM_GEMM64(qmm_6b_gemm64, 6)
DECL_SWIG_GEMM64(dense_swiglu_6b_gemm64, 6)

// ─────────────────────── 5. Unified QK-Norm + Optional QKV Bias + Split-Half RoPE (hd=64/128/256) ───────────────────────
kernel void tr_qknorm_rope_kv(
    device half*       q_buf   [[buffer(0)]],
    device const half* k_in    [[buffer(1)]],
    device const half* v_in    [[buffer(2)]],
    device half*       k_cache [[buffer(3)]],
    device half*       v_cache [[buffer(4)]],
    device const half* cos_t   [[buffer(5)]],
    device const half* sin_t   [[buffer(6)]],
    device const half* q_norm  [[buffer(7)]],
    device const half* k_norm  [[buffer(8)]],
    device const half* q_bias  [[buffer(9)]],
    device const half* k_bias  [[buffer(10)]],
    device const half* v_bias  [[buffer(11)]],
    constant TrRopeParams& p   [[buffer(12)]],
    uint2 tg_id [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    const int h = int(tg_id.x), m = int(tg_id.y);
    if (h >= p.n_heads || m >= p.M) return;

    const int hd = p.head_dim;
    const int iters = hd >> 5;       // 2 (hd=64), 4 (hd=128), 8 (hd=256)
    const int half_it = iters >> 1;  // 1, 2, 4
    const int half_r = hd >> 1;
    const int cur_pos = p.pos + m;
    const int q_stride = p.n_heads * hd;

    device half* q_ptr = q_buf + m * q_stride + h * hd;
    float qv[8], q_ss = 0.0f;
    for (int k = 0; k < iters; ++k) {
        const int idx = k * 32 + int(lane);
        float val = float(q_ptr[idx]);
        if (p.has_qkv_bias) val += float(q_bias[h * hd + idx]);
        qv[k] = val;
        q_ss += val * val;
    }
    if (p.has_qk_norm) {
        const float q_inv = rsqrt(simd_sum(q_ss) / float(hd) + p.eps);
        for (int k = 0; k < iters; ++k) qv[k] *= q_inv * float(q_norm[k * 32 + int(lane)]);
    }
    for (int k = 0; k < half_it; ++k) {
        const int ridx = k * 32 + int(lane);
        const float c = float(cos_t[cur_pos * half_r + ridx]);
        const float s = float(sin_t[cur_pos * half_r + ridx]);
        const float a = qv[k], b = qv[k + half_it];
        qv[k]           = a * c - b * s;
        qv[k + half_it] = b * c + a * s;
    }
    for (int k = 0; k < iters; ++k) q_ptr[k * 32 + int(lane)] = half(qv[k]);

    if (h < p.n_kv_heads) {
        const int kv_stride = p.n_kv_heads * hd;
        const device half* k_src = k_in + m * kv_stride + h * hd;
        const device half* v_src = v_in + m * kv_stride + h * hd;
        const ulong dst = (ulong(h) * ulong(p.max_seq) + ulong(cur_pos)) * ulong(hd);

        float kv[8], k_ss = 0.0f;
        for (int k = 0; k < iters; ++k) {
            const int idx = k * 32 + int(lane);
            float kval = float(k_src[idx]);
            float vval = float(v_src[idx]);
            if (p.has_qkv_bias) {
                kval += float(k_bias[h * hd + idx]);
                vval += float(v_bias[h * hd + idx]);
            }
            kv[k] = kval;
            k_ss += kval * kval;
            v_cache[dst + idx] = half(vval);
        }
        if (p.has_qk_norm) {
            const float k_inv = rsqrt(simd_sum(k_ss) / float(hd) + p.eps);
            for (int k = 0; k < iters; ++k) kv[k] *= k_inv * float(k_norm[k * 32 + int(lane)]);
        }
        for (int k = 0; k < half_it; ++k) {
            const int ridx = k * 32 + int(lane);
            const float c = float(cos_t[cur_pos * half_r + ridx]);
            const float s = float(sin_t[cur_pos * half_r + ridx]);
            const float a = kv[k], b = kv[k + half_it];
            kv[k]           = a * c - b * s;
            kv[k + half_it] = b * c + a * s;
        }
        for (int k = 0; k < iters; ++k) k_cache[dst + k * 32 + int(lane)] = half(kv[k]);
    }
}

// ─────────────────────── 6. Multi-Token GQA FlashAttention (hd = 64 / 128 / 256, M=1..8) ───────────────────────
kernel void gqa_attention_64(
    device const half* q_buf [[buffer(0)]], device const half* k_cache [[buffer(1)]], device const half* v_cache [[buffer(2)]],
    device half* attn_out [[buffer(3)]], constant TrGQAParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int h = int(tg_id.x), m = int(tg_id.y);
    if (h >= p.n_heads || m >= p.M) return;
    const int kv_h = h / (p.n_heads / p.n_kv_heads), seq_len = p.pos + m + 1;
    const float scale_log2e = (1.0f / 8.0f) * LOG2E;
    const int q_base = (m * p.n_heads + h) * 64 + int(lane) * 2;
    const ulong kv_head_base = ulong(kv_h) * ulong(p.max_seq) * 64UL;
    const int blk = (seq_len + 7) >> 3, t0 = int(sg) * blk, t1 = min(t0 + blk, seq_len);

    const float2 q0 = float2(*((const device half2*)(q_buf + q_base))) * scale_log2e;
    float2 o0 = float2(0.0f); float ms = -1e30f, se = 0.0f;
    for (int t = t0; t < t1; ++t) {
        const ulong ko = kv_head_base + ulong(t) * 64UL + ulong(lane * 2);
        const float s0 = simd_sum(dot(q0, float2(*((const device half2*)(k_cache + ko)))));
        const float nm = max(ms, s0), al = (se > 0.0f) ? exp2(ms - nm) : 0.0f, w0 = exp2(s0 - nm);
        se = se * al + w0;
        o0 = o0 * al + w0 * float2(*((const device half2*)(v_cache + ko)));
        ms = nm;
    }
    threadgroup float sm_max[8], sm_sum[8]; threadgroup float2 sm_o0[8][32];
    if (lane == 0) { sm_max[sg] = ms; sm_sum[sg] = se; }
    sm_o0[sg][lane] = o0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float gm = sm_max[0]; for (int s = 1; s < 8; ++s) gm = max(gm, sm_max[s]);
        float gs = 0.0f; float2 go0 = float2(0.0f);
        for (int s = 0; s < 8; ++s) if (sm_sum[s] > 0.0f) {
            const float ws = exp2(sm_max[s] - gm); gs += sm_sum[s] * ws; go0 += sm_o0[s][lane] * ws;
        }
        *((device half2*)(attn_out + q_base)) = half2(go0 / max(gs, 1e-12f));
    }
}

kernel void gqa_attention_128(
    device const half* q_buf [[buffer(0)]], device const half* k_cache [[buffer(1)]], device const half* v_cache [[buffer(2)]],
    device half* attn_out [[buffer(3)]], constant TrGQAParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int h = int(tg_id.x), m = int(tg_id.y);
    if (h >= p.n_heads || m >= p.M) return;
    const int kv_h = h / (p.n_heads / p.n_kv_heads), seq_len = p.pos + m + 1;
    const float scale_log2e = rsqrt(128.0f) * LOG2E;
    const int q_base = (m * p.n_heads + h) * 128 + int(lane) * 4;
    const ulong kv_head_base = ulong(kv_h) * ulong(p.max_seq) * 128UL;
    const int blk = (seq_len + 7) >> 3, t0 = int(sg) * blk, t1 = min(t0 + blk, seq_len);

    const float4 q0 = float4(*((const device half4*)(q_buf + q_base))) * scale_log2e;
    float4 o0 = float4(0.0f); float ms = -1e30f, se = 0.0f;
    for (int t = t0; t < t1; ++t) {
        const ulong ko = kv_head_base + ulong(t) * 128UL + ulong(lane * 4);
        const float s0 = simd_sum(dot(q0, float4(*((const device half4*)(k_cache + ko)))));
        const float nm = max(ms, s0), al = (se > 0.0f) ? exp2(ms - nm) : 0.0f, w0 = exp2(s0 - nm);
        se = se * al + w0;
        o0 = o0 * al + w0 * float4(*((const device half4*)(v_cache + ko)));
        ms = nm;
    }
    threadgroup float sm_max[8], sm_sum[8]; threadgroup float4 sm_o0[8][32];
    if (lane == 0) { sm_max[sg] = ms; sm_sum[sg] = se; }
    sm_o0[sg][lane] = o0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float gm = sm_max[0]; for (int s = 1; s < 8; ++s) gm = max(gm, sm_max[s]);
        float gs = 0.0f; float4 go0 = float4(0.0f);
        for (int s = 0; s < 8; ++s) if (sm_sum[s] > 0.0f) {
            const float ws = exp2(sm_max[s] - gm); gs += sm_sum[s] * ws; go0 += sm_o0[s][lane] * ws;
        }
        *((device half4*)(attn_out + q_base)) = half4(go0 / max(gs, 1e-12f));
    }
}

kernel void gqa_attention_256(
    device const half* q_buf [[buffer(0)]], device const half* k_cache [[buffer(1)]], device const half* v_cache [[buffer(2)]],
    device half* attn_out [[buffer(3)]], constant TrGQAParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int h = int(tg_id.x), m = int(tg_id.y);
    if (h >= p.n_heads || m >= p.M) return;
    const int kv_h = h / (p.n_heads / p.n_kv_heads), seq_len = p.pos + m + 1;
    const float scale_log2e = (1.0f / 16.0f) * LOG2E;
    const int q_base = (m * p.n_heads + h) * 256 + int(lane) * 8;
    const ulong kv_head_base = ulong(kv_h) * ulong(p.max_seq) * 256UL;
    const int blk = (seq_len + 7) >> 3, t0 = int(sg) * blk, t1 = min(t0 + blk, seq_len);

    const float4 q0 = float4(*((const device half4*)(q_buf + q_base)))     * scale_log2e;
    const float4 q1 = float4(*((const device half4*)(q_buf + q_base + 4))) * scale_log2e;
    float4 o0 = float4(0.0f), o1 = float4(0.0f); float ms = -1e30f, se = 0.0f;
    for (int t = t0; t < t1; ++t) {
        const ulong ko = kv_head_base + ulong(t) * 256UL + ulong(lane * 8);
        const float s0 = simd_sum(dot(q0, float4(*((const device half4*)(k_cache + ko))))
                                + dot(q1, float4(*((const device half4*)(k_cache + ko + 4)))));
        const float nm = max(ms, s0), al = (se > 0.0f) ? exp2(ms - nm) : 0.0f, w0 = exp2(s0 - nm);
        se = se * al + w0;
        o0 = o0 * al + w0 * float4(*((const device half4*)(v_cache + ko)));
        o1 = o1 * al + w0 * float4(*((const device half4*)(v_cache + ko + 4)));
        ms = nm;
    }
    threadgroup float sm_max[8], sm_sum[8]; threadgroup float4 sm_o0[8][32], sm_o1[8][32];
    if (lane == 0) { sm_max[sg] = ms; sm_sum[sg] = se; }
    sm_o0[sg][lane] = o0; sm_o1[sg][lane] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float gm = sm_max[0]; for (int s = 1; s < 8; ++s) gm = max(gm, sm_max[s]);
        float gs = 0.0f; float4 go0 = float4(0.0f), go1 = float4(0.0f);
        for (int s = 0; s < 8; ++s) if (sm_sum[s] > 0.0f) {
            const float ws = exp2(sm_max[s] - gm); gs += sm_sum[s] * ws; go0 += sm_o0[s][lane] * ws; go1 += sm_o1[s][lane] * ws;
        }
        const float inv = 1.0f / max(gs, 1e-12f);
        *((device half4*)(attn_out + q_base))     = half4(go0 * inv);
        *((device half4*)(attn_out + q_base + 4)) = half4(go1 * inv);
    }
}

// ─────────────────────── 7. Repetition penalty PER BARIS + Argmax + Top-64 exact ───────────────────────
// Baris m memverifikasi token SETELAH (riwayat + draft 1..m), jadi himpunan penalty-nya harus ikut
// memuat draft itu — persis seperti decode berurutan. rows[m][0] = jumlah slot, rows[m][1..64] = token.
struct RepRowsParams { int M, K_len, stride; float penalty; int rows[8 * 65]; };

kernel void apply_rep_penalty_rows(
    device half* logits [[buffer(0)]], constant RepRowsParams& rp [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    const int i = int(gid.x), m = int(gid.y);
    if (m >= rp.M) return;
    const int base = m * rp.stride;
    if (i >= rp.rows[base]) return;
    const ulong idx = ulong(m) * ulong(rp.K_len) + ulong(rp.rows[base + 1 + i]);
    const float v = float(logits[idx]);
    logits[idx] = half((v > 0.0f) ? (v / rp.penalty) : (v * rp.penalty));
}

kernel void argmax_full(
    device const half* logits [[buffer(0)]], device int* out_tok [[buffer(1)]], constant int& V [[buffer(2)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int m = int(tg_x);
    const device half* row = logits + ulong(m) * ulong(V);
    float b1 = -1e30f; int idx1 = 0;
    for (int i = int(tid); i < V; i += 256) {
        float v = float(row[i]);
        if (v > b1) { b1 = v; idx1 = i; }
    }
    threadgroup float sm_b1[8]; threadgroup int sm_id[8];
    float sg_max = simd_max(b1);
    int win_lane = simd_min((b1 == sg_max) ? int(lane) : 32);
    int win_id = simd_broadcast(idx1, ushort(win_lane));
    if (lane == 0) { sm_b1[sg] = sg_max; sm_id[sg] = win_id; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float fb = -1e30f; int fid = 0;
        for (int s = 0; s < 8; ++s) if (sm_b1[s] > fb) { fb = sm_b1[s]; fid = sm_id[s]; }
        out_tok[m] = fid;
    }
}

// ─── 1.8.4.dev15: argmax dua tahap (argmax_full = 1 threadgroup per baris → 248K logit dipindai satu core, ±150 µs).
// Tahap 1: grid (C, M), chunk ARGMAX_CH logit; thread t memindai i ≡ t (mod 256) di chunk-nya (urutan naik, ">" ketat)
// → (nilai, indeks) per (chunk, t). Tahap 2: thread t menggabungkan chunk 0..C−1 berurutan dengan ">" ketat → sama persis
// dengan b1/idx1 thread t di argmax_full; reduksi simdgroup/antar-simdgroup disalin apa adanya → token identik (termasuk seri).
constant constexpr int ARGMAX_CH = 4096;   // kelipatan 256
kernel void argmax_p1(
    device const half* logits [[buffer(0)]], device float* pv [[buffer(1)]], device int* pi [[buffer(2)]],
    constant int& V [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]])
{
    const int c = int(tg.x), m = int(tg.y), C = int(ntg.x);
    const device half* row = logits + ulong(m) * ulong(V);
    float b1 = -1e30f; int idx1 = 0;
    const int i1 = min(V, (c + 1) * ARGMAX_CH);
    for (int i = c * ARGMAX_CH + int(tid); i < i1; i += 256) {
        const float v = float(row[i]);
        if (v > b1) { b1 = v; idx1 = i; }
    }
    const ulong o = (ulong(m) * ulong(C) + ulong(c)) * 256 + tid;
    pv[o] = b1; pi[o] = idx1;
}
kernel void argmax_p2(
    device const float* pv [[buffer(0)]], device const int* pi [[buffer(1)]], device int* out_tok [[buffer(2)]],
    constant int& C [[buffer(3)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int m = int(tg_x);
    float b1 = -1e30f; int idx1 = 0;
    for (int c = 0; c < C; ++c) {
        const ulong o = (ulong(m) * ulong(C) + ulong(c)) * 256 + tid;
        const float v = pv[o];
        if (v > b1) { b1 = v; idx1 = pi[o]; }
    }
    threadgroup float sm_b1[8]; threadgroup int sm_id[8];
    float sg_max = simd_max(b1);
    int win_lane = simd_min((b1 == sg_max) ? int(lane) : 32);
    int win_id = simd_broadcast(idx1, ushort(win_lane));
    if (lane == 0) { sm_b1[sg] = sg_max; sm_id[sg] = win_id; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float fb = -1e30f; int fid = 0;
        for (int s = 0; s < 8; ++s) if (sm_b1[s] > fb) { fb = sm_b1[s]; fid = sm_id[s]; }
        out_tok[m] = fid;
    }
}


// Top-64 tersortir yang DIJAMIN exact:
//  1) tiap thread menyimpan top-8 dari bagiannya + nilai terbesar yang ia buang (ev_max);
//  2) tiap simdgroup memilih top-64 dari 256 kandidatnya; 3) simdgroup 0 memilih top-64 dari 512;
//  4) bila ADA thread yang membuang nilai > nilai ke-64 hasil akhir, hasilnya mungkin tidak lengkap →
//     out_flag[m] = 1 dan host menghitung ulang top-64 dari logits di CPU. (Versi lama hanya top-2 per
//     thread dan diam-diam kehilangan token ±40% langkah.)
inline void sg_select_top64(thread float* lv, thread int* li, int nreg,
                            threadgroup float* dst_v, threadgroup int* dst_i, uint lane)
{
    for (int k = 0; k < 64; ++k) {
        float best_v = lv[0]; int best_s = 0;
        for (int j = 1; j < nreg; ++j) if (lv[j] > best_v) { best_v = lv[j]; best_s = j; }
        const float gv = simd_max(best_v);
        const int win_lane = simd_min((best_v == gv) ? int(lane) : 32);
        const int win_id   = simd_broadcast(li[best_s], ushort(win_lane));
        if (int(lane) == win_lane) {
            for (int j = 0; j < nreg; ++j) if (j == best_s) lv[j] = -1e30f;
        }
        if (lane == 0) { dst_v[k] = gv; dst_i[k] = win_id; }
    }
}

kernel void topk_logits_64(
    device const half* logits   [[buffer(0)]],
    device int*        out_ids  [[buffer(1)]],   // [M, 64]
    device float*      out_vals [[buffer(2)]],   // [M, 64]
    constant int&      V        [[buffer(3)]],
    device int*        out_flag [[buffer(4)]],   // [M]: 1 = hitung ulang di CPU
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int m = int(tg_x);
    const device half* row = logits + ulong(m) * ulong(V);

    float bv[8]; int bi[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) { bv[j] = -1e30f; bi[j] = 0; }
    float ev_max = -1e30f;
    for (int i = int(tid); i < V; i += 256) {
        const float v = float(row[i]);
        if (v > bv[7]) {
            ev_max = max(ev_max, bv[7]);
            int j = 7;
            while (j > 0 && bv[j - 1] < v) { bv[j] = bv[j - 1]; bi[j] = bi[j - 1]; --j; }
            bv[j] = v; bi[j] = i;
        } else {
            ev_max = max(ev_max, v);
        }
    }

    threadgroup float s_v[512]; threadgroup int s_i[512];
    threadgroup float s_ev[8];
    threadgroup float f_v[64]; threadgroup int f_i[64];   // threadgroup hanya boleh di scope kernel
    sg_select_top64(bv, bi, 8, s_v + int(sg) * 64, s_i + int(sg) * 64, lane);
    const float sg_ev = simd_max(ev_max);
    if (lane == 0) s_ev[sg] = sg_ev;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float lv[16]; int li[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) { lv[j] = s_v[int(lane) + j * 32]; li[j] = s_i[int(lane) + j * 32]; }
        sg_select_top64(lv, li, 16, f_v, f_i, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float ev_all = -1e30f;
        for (int s = 0; s < 8; ++s) ev_all = max(ev_all, s_ev[s]);
        if (lane == 0) out_flag[m] = (ev_all > f_v[63]) ? 1 : 0;
        for (int k = int(lane); k < 64; k += 32) {
            out_ids[m * 64 + k]  = f_i[k];
            out_vals[m * 64 + k] = f_v[k];
        }
    }
}

// ─── 1.8.4.dev16: top-64 dua tahap (topk_logits_64 = 1 threadgroup per baris untuk seluruh vocab).
// Tahap 1: grid (C, M), chunk TOPK_CH; thread t menjalankan sisipan top-8 yang SAMA atas i ≡ t (mod 256) di chunk-nya
// → 8 (nilai, indeks) terurut + ev (maks yang dibuang). Tahap 2: thread t memutar ulang daftar chunk 0..C−1 berurutan
// dengan aturan sisipan yang sama (masuk bila > bv[7] ketat; seri tetap urutan indeks naik) dan ev = maks semua ev chunk
// + yang dibuang saat putar ulang → bv/bi/ev_max identik dengan satu-tahap; sisa kernel disalin apa adanya → hasil identik.
constant constexpr int TOPK_CH = 8192;   // kelipatan 256
inline void topk8_insert(thread float* bv, thread int* bi, thread float& ev_max, const float v, const int i) {
    if (v > bv[7]) {
        ev_max = max(ev_max, bv[7]);
        int j = 7;
        while (j > 0 && bv[j - 1] < v) { bv[j] = bv[j - 1]; bi[j] = bi[j - 1]; --j; }
        bv[j] = v; bi[j] = i;
    } else {
        ev_max = max(ev_max, v);
    }
}
kernel void topk64_p1(
    device const half* logits [[buffer(0)]], device float* pv [[buffer(1)]], device int* pi [[buffer(2)]],
    device float* pev [[buffer(3)]], constant int& V [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]])
{
    const int c = int(tg.x), m = int(tg.y), C = int(ntg.x);
    const device half* row = logits + ulong(m) * ulong(V);
    float bv[8]; int bi[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) { bv[j] = -1e30f; bi[j] = 0; }
    float ev_max = -1e30f;
    const int i1 = min(V, (c + 1) * TOPK_CH);
    for (int i = c * TOPK_CH + int(tid); i < i1; i += 256) topk8_insert(bv, bi, ev_max, float(row[i]), i);
    const ulong base = ulong(m) * ulong(C) + ulong(c);
    #pragma unroll
    for (int j = 0; j < 8; ++j) { const ulong o = (base * 8 + ulong(j)) * 256 + tid; pv[o] = bv[j]; pi[o] = bi[j]; }
    pev[base * 256 + tid] = ev_max;
}
kernel void topk64_p2(
    device const float* pv [[buffer(0)]], device const int* pi [[buffer(1)]], device const float* pev [[buffer(2)]],
    device int*        out_ids  [[buffer(3)]],
    device float*      out_vals [[buffer(4)]],
    constant int&      C        [[buffer(5)]],
    device int*        out_flag [[buffer(6)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int m = int(tg_x);
    float bv[8]; int bi[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) { bv[j] = -1e30f; bi[j] = 0; }
    float ev_max = -1e30f;
    for (int c = 0; c < C; ++c) {
        const ulong base = ulong(m) * ulong(C) + ulong(c);
        for (int j = 0; j < 8; ++j) { const ulong o = (base * 8 + ulong(j)) * 256 + tid; topk8_insert(bv, bi, ev_max, pv[o], pi[o]); }
        ev_max = max(ev_max, pev[base * 256 + tid]);
    }
    threadgroup float s_v[512]; threadgroup int s_i[512];
    threadgroup float s_ev[8];
    threadgroup float f_v[64]; threadgroup int f_i[64];   // threadgroup hanya boleh di scope kernel
    sg_select_top64(bv, bi, 8, s_v + int(sg) * 64, s_i + int(sg) * 64, lane);
    const float sg_ev = simd_max(ev_max);
    if (lane == 0) s_ev[sg] = sg_ev;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float lv[16]; int li[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) { lv[j] = s_v[int(lane) + j * 32]; li[j] = s_i[int(lane) + j * 32]; }
        sg_select_top64(lv, li, 16, f_v, f_i, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float ev_all = -1e30f;
        for (int s = 0; s < 8; ++s) ev_all = max(ev_all, s_ev[s]);
        if (lane == 0) out_flag[m] = (ev_all > f_v[63]) ? 1 : 0;
        for (int k = int(lane); k < 64; k += 32) {
            out_ids[m * 64 + k]  = f_i[k];
            out_vals[m * 64 + k] = f_v[k];
        }
    }
}

// ─────────────────────── Probe bandwidth: baca buffer besar sekali, ukur GB/s nyata ───────────────────────
kernel void bw_probe(device const float4* src [[buffer(0)]], device float* out [[buffer(1)]],
                     constant uint& n4 [[buffer(2)]],
                     uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    float4 acc = float4(0.0f);
    for (uint i = gid; i < n4; i += gsz) acc += src[i];
    out[gid] = acc.x + acc.y + acc.z + acc.w;
}

// ─────────────────────── Attention decode split-sequence (flash-decoding, 2 pass) ───────────────────────
// Kernel lama: 1 threadgroup per head, 8 simdgroup masing-masing memproses seq/8 token SECARA BERURUTAN
// (tiap token = simd_sum + exp yang saling bergantung). Di konteks 5k hanya 16 head × 8 SG aktif di seluruh
// GPU → decode 1.7B turun 132 → 66 tok/s. Di sini sekuens dibagi ke n_blk threadgroup per head (pass 1),
// lalu hasil parsial digabung dengan log-sum-exp (pass 2). Matematika sama; hanya urutan penjumlahan beda.
struct AttnSplitParams { int M, n_heads, n_kv_heads, pos, max_seq, n_blk; };

template <int HD>
inline void attn_split_impl(device const half* q_buf, device const half* k_cache, device const half* v_cache,
                            device float* part_ml, device float* part_o, constant AttnSplitParams& p,
                            threadgroup float* sm_m, threadgroup float* sm_s, threadgroup float* sm_o,
                            uint3 tg, uint sg, uint lane)
{
    constexpr int E = HD / 32;
    const int h = int(tg.x), b = int(tg.y), m = int(tg.z);
    if (h >= p.n_heads || b >= p.n_blk || m >= p.M) return;
    const int kv_h = h / (p.n_heads / p.n_kv_heads), seq_len = p.pos + m + 1;
    const int bl = (seq_len + p.n_blk - 1) / p.n_blk;
    const int b0 = min(b * bl, seq_len), b1 = min(b0 + bl, seq_len);
    const int sl = ((b1 - b0) + 7) >> 3, t0 = b0 + int(sg) * sl, t1 = min(t0 + sl, b1);
    const float scale = rsqrt(float(HD)) * LOG2E;
    const int qb = (m * p.n_heads + h) * HD + int(lane) * E;
    float q[E], o[E];
    #pragma unroll
    for (int e = 0; e < E; ++e) { q[e] = float(q_buf[qb + e]) * scale; o[e] = 0.0f; }
    float ms = -1e30f, se = 0.0f;
    const ulong base = ulong(kv_h) * ulong(p.max_seq) * ulong(HD) + ulong(lane) * ulong(E);
    for (int t = t0; t < t1; ++t) {
        const ulong ko = base + ulong(t) * ulong(HD);
        float d = 0.0f;
        #pragma unroll
        for (int e = 0; e < E; ++e) d += q[e] * float(k_cache[ko + e]);
        const float s = simd_sum(d);
        const float nm = max(ms, s), al = (se > 0.0f) ? exp2(ms - nm) : 0.0f, w = exp2(s - nm);
        se = se * al + w;
        #pragma unroll
        for (int e = 0; e < E; ++e) o[e] = o[e] * al + w * float(v_cache[ko + e]);
        ms = nm;
    }
    // sm_m/sm_s [8], sm_o [8*HD]: dideklarasikan di kernel (threadgroup hanya boleh di scope kernel)
    if (lane == 0) { sm_m[sg] = ms; sm_s[sg] = se; }
    #pragma unroll
    for (int e = 0; e < E; ++e) sm_o[int(sg) * HD + int(lane) * E + e] = o[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float gm = -1e30f;
        for (int s = 0; s < 8; ++s) if (sm_s[s] > 0.0f) gm = max(gm, sm_m[s]);
        float gs = 0.0f, acc[E];
        #pragma unroll
        for (int e = 0; e < E; ++e) acc[e] = 0.0f;
        for (int s = 0; s < 8; ++s) if (sm_s[s] > 0.0f) {
            const float ws = exp2(sm_m[s] - gm);
            gs += sm_s[s] * ws;
            #pragma unroll
            for (int e = 0; e < E; ++e) acc[e] += sm_o[s * HD + int(lane) * E + e] * ws;
        }
        const int pi = (m * p.n_heads + h) * p.n_blk + b;
        if (lane == 0) { part_ml[pi * 2] = gm; part_ml[pi * 2 + 1] = gs; }
        #pragma unroll
        for (int e = 0; e < E; ++e) part_o[ulong(pi) * HD + int(lane) * E + e] = acc[e];
    }
}

template <int HD, bool GATED>
inline void attn_merge_impl(device const float* part_ml, device const float* part_o, device const half* gate_buf,
                            device half* attn_out, constant AttnSplitParams& p, uint2 tg, uint lane)
{
    constexpr int E = HD / 32;
    const int h = int(tg.x), m = int(tg.y);
    if (h >= p.n_heads || m >= p.M) return;
    const int base = (m * p.n_heads + h) * p.n_blk;
    float gm = -1e30f;
    for (int b = 0; b < p.n_blk; ++b) if (part_ml[(base + b) * 2 + 1] > 0.0f) gm = max(gm, part_ml[(base + b) * 2]);
    float gs = 0.0f, acc[E];
    #pragma unroll
    for (int e = 0; e < E; ++e) acc[e] = 0.0f;
    for (int b = 0; b < p.n_blk; ++b) {
        const float s = part_ml[(base + b) * 2 + 1];
        if (s > 0.0f) {
            const float ws = exp2(part_ml[(base + b) * 2] - gm);
            gs += s * ws;
            #pragma unroll
            for (int e = 0; e < E; ++e) acc[e] += part_o[ulong(base + b) * HD + int(lane) * E + e] * ws;
        }
    }
    const float inv = 1.0f / max(gs, 1e-12f);
    const int qb = (m * p.n_heads + h) * HD + int(lane) * E;
    #pragma unroll
    for (int e = 0; e < E; ++e) {
        float v = acc[e] * inv;
        if (GATED) { const float g = float(gate_buf[qb + e]); v = v / (1.0f + exp(-g)); }
        attn_out[qb + e] = half(v);
    }
}

#define DECL_ATTN_SPLIT(NAME, HD) \
kernel void NAME(device const half* q [[buffer(0)]], device const half* kc [[buffer(1)]], device const half* vc [[buffer(2)]], \
    device float* pml [[buffer(3)]], device float* po [[buffer(4)]], constant AttnSplitParams& p [[buffer(5)]], \
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float sm_m[8], sm_s[8], sm_o[8 * HD]; \
    attn_split_impl<HD>(q, kc, vc, pml, po, p, sm_m, sm_s, sm_o, tg, sg, lane); \
}
#define DECL_ATTN_MERGE(NAME, HD, GATED) \
kernel void NAME(device const float* pml [[buffer(0)]], device const float* po [[buffer(1)]], device const half* gate [[buffer(2)]], \
    device half* out [[buffer(3)]], constant AttnSplitParams& p [[buffer(4)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) \
{ attn_merge_impl<HD, GATED>(pml, po, gate, out, p, tg, lane); }
DECL_ATTN_SPLIT(attn_split_64, 64)
DECL_ATTN_SPLIT(attn_split_128, 128)
DECL_ATTN_SPLIT(attn_split_256, 256)
DECL_ATTN_MERGE(attn_merge_64, 64, false)
DECL_ATTN_MERGE(attn_merge_128, 128, false)
DECL_ATTN_MERGE(attn_merge_256, 256, false)

// Fase 0: kernel kosong untuk mengukur biaya dispatch/barrier murni (dipakai hanya oleh bench_overhead)
kernel void null_kernel() {}

// ─── 1.8.2.dev6: attention PREFILL flash kausal (MMA) — port dari qwen35 attn_pf_flash256_t (v1.8.1), tanpa gate.
// Adu konteks panjang vs mlx-lm (§33): 1.7B prefill 8k 367 vs 1110 tok/s — gqa_attention_* menghitung tiap token prompt
// sendiri dengan dot skalar. TG = 32 posisi × 1 head; 8 simdgroup = 4 kelompok query (8 baris) × 2 paruh dimensi (HD/2).
// Per blok 32 kunci: K → threadgroup; S parsial per paruh, ditukar & dijumlah lewat threadgroup (komutatif → identik di
// kedua paruh); V ke buffer yang sama; softmax daring di register (tata letak fragmen vis_flash_r); prefetch register
// (V selama Q·Kᵀ, K berikutnya selama softmax + P·V). Kunci > posisi query dimasker; blok di atas posisi terakhir dilewati.
template <int HD>
inline void tr_pf_fetch(device const half* src, ulong kv_base, int k0, int kend, int tid, thread half4* rg) {
    constexpr int CR = HD / 8, CPT = HD / 64;
    #pragma unroll
    for (int j = 0; j < CPT; ++j) {
        const int c = tid + j * 256, rr = c / CR, kc = (c % CR) * 8, t = k0 + rr;
        if (t < kend) { const device half4* s = (const device half4*)(src + kv_base + ulong(t) * ulong(HD) + ulong(kc)); rg[2 * j] = s[0]; rg[2 * j + 1] = s[1]; }
        else { rg[2 * j] = half4(0.0h); rg[2 * j + 1] = half4(0.0h); }
    }
}
template <int HD>
inline void tr_pf_put(threadgroup half* KVs, int tid, thread const half4* rg) {
    constexpr int CR = HD / 8, CPT = HD / 64, LD = HD + 8;
    #pragma unroll
    for (int j = 0; j < CPT; ++j) {
        const int c = tid + j * 256;
        threadgroup half4* d = (threadgroup half4*)(KVs + (c / CR) * LD + (c % CR) * 8);
        d[0] = rg[2 * j]; d[1] = rg[2 * j + 1];
    }
}

template <int HD>
[[kernel, max_total_threads_per_threadgroup(256)]]
void tr_attn_pf_flash(
    device const half* q_buf [[buffer(0)]], device const half* k_cache [[buffer(1)]], device const half* v_cache [[buffer(2)]],
    device half* attn_out [[buffer(3)]], constant TrGQAParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    constexpr int DH = HD / 2, DT = DH / 8, LD = HD + 8, CPT = HD / 64;   // CPT potongan 8 half per thread per blok
    threadgroup half KVs[32 * LD];
    threadgroup float Sx[8 * 256];
    const int h = int(tgp.y), m0 = int(tgp.x) * 32;
    const int qg = int(sg) >> 1, dh = int(sg) & 1;
    const int kv_h = h / (p.n_heads / p.n_kv_heads);
    const int q_stride = p.n_heads * HD;
    const ulong kv_base = ulong(kv_h) * ulong(p.max_seq) * ulong(HD);
    const int mlast = min(m0 + 31, p.M - 1);
    const int kend = p.pos + mlast + 1;
    const float scale_log2e = rsqrt(float(HD)) * LOG2E;
    const int qd = int(lane) / 4;
    const int fm = (qd & 4) + ((int(lane) / 2) % 4), fn = (qd & 2) * 2 + (int(lane) % 2) * 2;
    const int mrow = m0 + qg * 8 + fm;
    const int qpos = p.pos + mrow;

    simdgroup_half8x8 qf[DT];
    simdgroup_float8x8 of[DT];
    const device half* qsrc = q_buf + ulong(m0 + qg * 8) * ulong(q_stride) + ulong(h * HD + dh * DH);
    #pragma unroll
    for (int i = 0; i < DT; ++i) {
        simdgroup_load(qf[i], qsrc + i * 8, ulong(q_stride));
        of[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup float* smine = Sx + int(sg) * 256;
    threadgroup float* sother = Sx + (int(sg) ^ 1) * 256;
    float m_r = -1e30f, l_r = 0.0f;

    half4 rg[2 * CPT];
    tr_pf_fetch<HD>(k_cache, kv_base, 0, kend, int(tid), rg);
    for (int k0 = 0; k0 < kend; k0 += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tr_pf_put<HD>(KVs, int(tid), rg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tr_pf_fetch<HD>(v_cache, kv_base, k0, kend, int(tid), rg);
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), s1 = s0, s2 = s0, s3 = s0;
        const threadgroup half* kb = KVs + dh * DH;
        #pragma unroll
        for (int i = 0; i < DT; ++i) {
            simdgroup_half8x8 kf;
            simdgroup_load(kf, kb + i * 8,           LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s0, qf[i], kf, s0);
            simdgroup_load(kf, kb + 8 * LD + i * 8,  LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s1, qf[i], kf, s1);
            simdgroup_load(kf, kb + 16 * LD + i * 8, LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s2, qf[i], kf, s2);
            simdgroup_load(kf, kb + 24 * LD + i * 8, LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s3, qf[i], kf, s3);
        }
        simdgroup_store(s0, smine, 32); simdgroup_store(s1, smine + 8, 32);
        simdgroup_store(s2, smine + 16, 32); simdgroup_store(s3, smine + 24, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);          // S parsial terlihat; semua selesai membaca K
        tr_pf_put<HD>(KVs, int(tid), rg);                        // V ke buffer yang sama
        if (k0 + 32 < kend) tr_pf_fetch<HD>(k_cache, kv_base, k0 + 32, kend, int(tid), rg);
        simdgroup_float8x8 o0, o1, o2, o3;
        simdgroup_load(o0, sother, 32); simdgroup_load(o1, sother + 8, 32);
        simdgroup_load(o2, sother + 16, 32); simdgroup_load(o3, sother + 24, 32);
        float x[8];
        x[0] = s0.thread_elements()[0] + o0.thread_elements()[0]; x[1] = s0.thread_elements()[1] + o0.thread_elements()[1];
        x[2] = s1.thread_elements()[0] + o1.thread_elements()[0]; x[3] = s1.thread_elements()[1] + o1.thread_elements()[1];
        x[4] = s2.thread_elements()[0] + o2.thread_elements()[0]; x[5] = s2.thread_elements()[1] + o2.thread_elements()[1];
        x[6] = s3.thread_elements()[0] + o3.thread_elements()[0]; x[7] = s3.thread_elements()[1] + o3.thread_elements()[1];
        float bm = -1e30f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int col = k0 + (e >> 1) * 8 + fn + (e & 1);
            x[e] = col <= qpos ? x[e] * scale_log2e : -1e30f;
            bm = max(bm, x[e]);
        }
        bm = max(bm, simd_shuffle_xor(bm, 1));
        bm = max(bm, simd_shuffle_xor(bm, 8));
        const float mn = max(m_r, bm), alpha = exp2(m_r - mn);
        float sum = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) { x[e] = exp2(x[e] - mn); sum += x[e]; }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 8);
        l_r = l_r * alpha + sum; m_r = mn;
        simdgroup_half8x8 p0, p1, p2, p3;
        p0.thread_elements()[0] = half(x[0]); p0.thread_elements()[1] = half(x[1]);
        p1.thread_elements()[0] = half(x[2]); p1.thread_elements()[1] = half(x[3]);
        p2.thread_elements()[0] = half(x[4]); p2.thread_elements()[1] = half(x[5]);
        p3.thread_elements()[0] = half(x[6]); p3.thread_elements()[1] = half(x[7]);
        threadgroup_barrier(mem_flags::mem_threadgroup);          // V terlihat
        const threadgroup half* vb = KVs + dh * DH;
        #pragma unroll
        for (int i = 0; i < DT; ++i) {
            of[i].thread_elements()[0] *= alpha;
            of[i].thread_elements()[1] *= alpha;
            simdgroup_half8x8 vf;
            simdgroup_load(vf, vb + i * 8,           LD); simdgroup_multiply_accumulate(of[i], p0, vf, of[i]);
            simdgroup_load(vf, vb + 8 * LD + i * 8,  LD); simdgroup_multiply_accumulate(of[i], p1, vf, of[i]);
            simdgroup_load(vf, vb + 16 * LD + i * 8, LD); simdgroup_multiply_accumulate(of[i], p2, vf, of[i]);
            simdgroup_load(vf, vb + 24 * LD + i * 8, LD); simdgroup_multiply_accumulate(of[i], p3, vf, of[i]);
        }
    }
    if (mrow >= p.M) return;
    const float inv = 1.0f / max(l_r, 1e-12f);
    device half* dst = attn_out + ulong(mrow) * ulong(q_stride) + ulong(h * HD + dh * DH + fn);
    #pragma unroll
    for (int i = 0; i < DT; ++i) {
        dst[i * 8]     = half(of[i].thread_elements()[0] * inv);
        dst[i * 8 + 1] = half(of[i].thread_elements()[1] * inv);
    }
}
// ─── 1.8.4.dev24: flash prefill "lebar" — 64 query × 1 head per TG, tiap simdgroup 8 query × HD PENUH.
// Versi di atas membagi HD jadi 2 paruh antar-simdgroup lalu menukar S parsial lewat threadgroup tiap blok 32 kunci;
// untuk hd64 kerja per paruh kecil (32 dim) sehingga pertukaran + barrier mendominasi (0.3B 8k: attention 50% prefill,
// ±3.8 TFLOPS). Di sini: tanpa pertukaran S, ubin K/V dipakai 64 query (bukan 32), dan simdgroup yang seluruh
// querynya < blok kunci (kausal) melewati MMA-nya. Urutan penjumlahan S berbeda (HD penuh dalam satu simdgroup) →
// kebijakan B (Prefill check + uji).
template <int HD>
[[kernel, max_total_threads_per_threadgroup(256)]]
void tr_attn_pf_flash_w(
    device const half* q_buf [[buffer(0)]], device const half* k_cache [[buffer(1)]], device const half* v_cache [[buffer(2)]],
    device half* attn_out [[buffer(3)]], constant TrGQAParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    constexpr int DT = HD / 8, LD = HD + 8, CPT = HD / 64;
    threadgroup half KVs[32 * LD];
    const int h = int(tgp.y), m0 = int(tgp.x) * 64;
    const int kv_h = h / (p.n_heads / p.n_kv_heads);
    const int q_stride = p.n_heads * HD;
    const ulong kv_base = ulong(kv_h) * ulong(p.max_seq) * ulong(HD);
    const int mlast = min(m0 + 63, p.M - 1);
    const int kend = p.pos + mlast + 1;
    const float scale_log2e = rsqrt(float(HD)) * LOG2E;
    const int qd = int(lane) / 4;
    const int fm = (qd & 4) + ((int(lane) / 2) % 4), fn = (qd & 2) * 2 + (int(lane) % 2) * 2;
    const int r0 = m0 + int(sg) * 8;                       // baris pertama simdgroup ini
    const int mrow = r0 + fm;
    const int qpos = p.pos + mrow;
    const int sg_qmax = p.pos + min(r0 + 7, p.M - 1);      // posisi query terbesar simdgroup ini

    simdgroup_half8x8 qf[DT];
    simdgroup_float8x8 of[DT];
    const int rq = min(r0, p.M - 1);                       // baris di luar M: muat baris valid (hasil dibuang)
    const device half* qsrc = q_buf + ulong(rq) * ulong(q_stride) + ulong(h * HD);
    #pragma unroll
    for (int i = 0; i < DT; ++i) {
        simdgroup_load(qf[i], qsrc + i * 8, ulong(q_stride));
        of[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m_r = -1e30f, l_r = 0.0f;

    half4 rg[2 * CPT];
    tr_pf_fetch<HD>(k_cache, kv_base, 0, kend, int(tid), rg);
    for (int k0 = 0; k0 < kend; k0 += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tr_pf_put<HD>(KVs, int(tid), rg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tr_pf_fetch<HD>(v_cache, kv_base, k0, kend, int(tid), rg);
        const bool act = k0 <= sg_qmax && r0 < p.M;
        float x[8];
        if (act) {
            simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), s1 = s0, s2 = s0, s3 = s0;
            #pragma unroll
            for (int i = 0; i < DT; ++i) {
                simdgroup_half8x8 kf;
                simdgroup_load(kf, KVs + i * 8,           LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s0, qf[i], kf, s0);
                simdgroup_load(kf, KVs + 8 * LD + i * 8,  LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s1, qf[i], kf, s1);
                simdgroup_load(kf, KVs + 16 * LD + i * 8, LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s2, qf[i], kf, s2);
                simdgroup_load(kf, KVs + 24 * LD + i * 8, LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s3, qf[i], kf, s3);
            }
            x[0] = s0.thread_elements()[0]; x[1] = s0.thread_elements()[1];
            x[2] = s1.thread_elements()[0]; x[3] = s1.thread_elements()[1];
            x[4] = s2.thread_elements()[0]; x[5] = s2.thread_elements()[1];
            x[6] = s3.thread_elements()[0]; x[7] = s3.thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);          // semua selesai membaca K
        tr_pf_put<HD>(KVs, int(tid), rg);                        // V ke buffer yang sama
        if (k0 + 32 < kend) tr_pf_fetch<HD>(k_cache, kv_base, k0 + 32, kend, int(tid), rg);
        float alpha = 1.0f;
        simdgroup_half8x8 p0, p1, p2, p3;
        if (act) {
            float bm = -1e30f;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int col = k0 + (e >> 1) * 8 + fn + (e & 1);
                x[e] = col <= qpos ? x[e] * scale_log2e : -1e30f;
                bm = max(bm, x[e]);
            }
            bm = max(bm, simd_shuffle_xor(bm, 1));
            bm = max(bm, simd_shuffle_xor(bm, 8));
            const float mn = max(m_r, bm);
            alpha = exp2(m_r - mn);
            float sum = 0.0f;
            #pragma unroll
            for (int e = 0; e < 8; ++e) { x[e] = exp2(x[e] - mn); sum += x[e]; }
            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 8);
            l_r = l_r * alpha + sum; m_r = mn;
            p0.thread_elements()[0] = half(x[0]); p0.thread_elements()[1] = half(x[1]);
            p1.thread_elements()[0] = half(x[2]); p1.thread_elements()[1] = half(x[3]);
            p2.thread_elements()[0] = half(x[4]); p2.thread_elements()[1] = half(x[5]);
            p3.thread_elements()[0] = half(x[6]); p3.thread_elements()[1] = half(x[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);          // V terlihat
        if (act) {
            #pragma unroll
            for (int i = 0; i < DT; ++i) {
                of[i].thread_elements()[0] *= alpha;
                of[i].thread_elements()[1] *= alpha;
                simdgroup_half8x8 vf;
                simdgroup_load(vf, KVs + i * 8,           LD); simdgroup_multiply_accumulate(of[i], p0, vf, of[i]);
                simdgroup_load(vf, KVs + 8 * LD + i * 8,  LD); simdgroup_multiply_accumulate(of[i], p1, vf, of[i]);
                simdgroup_load(vf, KVs + 16 * LD + i * 8, LD); simdgroup_multiply_accumulate(of[i], p2, vf, of[i]);
                simdgroup_load(vf, KVs + 24 * LD + i * 8, LD); simdgroup_multiply_accumulate(of[i], p3, vf, of[i]);
            }
        }
    }
    if (mrow >= p.M) return;
    const float inv = 1.0f / max(l_r, 1e-12f);
    device half* dst = attn_out + ulong(mrow) * ulong(q_stride) + ulong(h * HD + fn);
    #pragma unroll
    for (int i = 0; i < DT; ++i) {
        dst[i * 8]     = half(of[i].thread_elements()[0] * inv);
        dst[i * 8 + 1] = half(of[i].thread_elements()[1] * inv);
    }
}
template [[host_name("tr_attn_pf_flash_w_64")]]  [[kernel]] decltype(tr_attn_pf_flash_w<64>)  tr_attn_pf_flash_w<64>;

template [[host_name("tr_attn_pf_flash_64")]]  [[kernel]] decltype(tr_attn_pf_flash<64>)  tr_attn_pf_flash<64>;
template [[host_name("tr_attn_pf_flash_128")]] [[kernel]] decltype(tr_attn_pf_flash<128>) tr_attn_pf_flash<128>;
template [[host_name("tr_attn_pf_flash_256")]] [[kernel]] decltype(tr_attn_pf_flash<256>) tr_attn_pf_flash<256>;

// ─── 1.8.2.dev10: attn_split_g — split decode yang berbagi K/V antar head query sekelompok GQA.
// Adu 8k (§33.5): decode kalah 1–3% dari mlx; attn_split_impl membaca K/V per head query (GQA: G head membaca baris
// yang sama G kali) dan satu rantai serial per token (dot → simd_sum → exp2 → update). Di sini satu TG mengerjakan GT
// head query yang berbagi head K/V: baris K dan V dimuat SEKALI untuk GT head, GT rantai bebas berjalan berdampingan.
// Aritmetika per head (urutan dot per e, simd_sum, pembaruan, penggabungan 8 sg) sama persis dengan attn_split_impl
// → identik bit; partisi blok & tata letak parsial sama → attn_merge_* tidak berubah. Grid (n_kv_heads·(G/GT), n_blk, M).
template <int HD, int GT>
inline void attn_split_g_impl(device const half* q_buf, device const half* k_cache, device const half* v_cache,
                              device float* part_ml, device float* part_o, constant AttnSplitParams& p,
                              threadgroup float* sm_m, threadgroup float* sm_s, threadgroup float* sm_o,
                              uint3 tg, uint sg, uint lane)
{
    constexpr int E = HD / 32;
    const int G = p.n_heads / p.n_kv_heads, ng = G / GT;
    const int kv_h = int(tg.x) / ng, h0 = kv_h * G + (int(tg.x) % ng) * GT;
    const int b = int(tg.y), m = int(tg.z);
    if (kv_h >= p.n_kv_heads || b >= p.n_blk || m >= p.M) return;
    const int seq_len = p.pos + m + 1;
    const int bl = (seq_len + p.n_blk - 1) / p.n_blk;
    const int b0 = min(b * bl, seq_len), b1 = min(b0 + bl, seq_len);
    const int sl = ((b1 - b0) + 7) >> 3, t0 = b0 + int(sg) * sl, t1 = min(t0 + sl, b1);
    const float scale = rsqrt(float(HD)) * LOG2E;
    float q[GT][E], o[GT][E], ms[GT], se[GT];
    #pragma unroll
    for (int j = 0; j < GT; ++j) {
        const int qb = (m * p.n_heads + h0 + j) * HD + int(lane) * E;
        #pragma unroll
        for (int e = 0; e < E; ++e) { q[j][e] = float(q_buf[qb + e]) * scale; o[j][e] = 0.0f; }
        ms[j] = -1e30f; se[j] = 0.0f;
    }
    const ulong base = ulong(kv_h) * ulong(p.max_seq) * ulong(HD) + ulong(lane) * ulong(E);
    for (int t = t0; t < t1; ++t) {
        const ulong ko = base + ulong(t) * ulong(HD);
        float kv[E];
        #pragma unroll
        for (int e = 0; e < E; ++e) kv[e] = float(k_cache[ko + e]);
        float w[GT], al[GT];
        #pragma unroll
        for (int j = 0; j < GT; ++j) {
            float d = 0.0f;
            #pragma unroll
            for (int e = 0; e < E; ++e) d += q[j][e] * kv[e];
            const float s = simd_sum(d);
            const float nm = max(ms[j], s);
            al[j] = (se[j] > 0.0f) ? exp2(ms[j] - nm) : 0.0f;
            w[j] = exp2(s - nm);
            se[j] = se[j] * al[j] + w[j];
            ms[j] = nm;
        }
        #pragma unroll
        for (int e = 0; e < E; ++e) kv[e] = float(v_cache[ko + e]);
        #pragma unroll
        for (int j = 0; j < GT; ++j) {
            #pragma unroll
            for (int e = 0; e < E; ++e) o[j][e] = o[j][e] * al[j] + w[j] * kv[e];
        }
    }
    #pragma unroll
    for (int j = 0; j < GT; ++j) {
        if (lane == 0) { sm_m[j * 8 + int(sg)] = ms[j]; sm_s[j * 8 + int(sg)] = se[j]; }
        #pragma unroll
        for (int e = 0; e < E; ++e) sm_o[(j * 8 + int(sg)) * HD + int(lane) * E + e] = o[j][e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(sg) < GT) {                                   // sg j menggabungkan 8 sg untuk head h0 + j
        const int j = int(sg);
        float gm = -1e30f;
        for (int s = 0; s < 8; ++s) if (sm_s[j * 8 + s] > 0.0f) gm = max(gm, sm_m[j * 8 + s]);
        float gs = 0.0f, acc[E];
        #pragma unroll
        for (int e = 0; e < E; ++e) acc[e] = 0.0f;
        for (int s = 0; s < 8; ++s) if (sm_s[j * 8 + s] > 0.0f) {
            const float ws = exp2(sm_m[j * 8 + s] - gm);
            gs += sm_s[j * 8 + s] * ws;
            #pragma unroll
            for (int e = 0; e < E; ++e) acc[e] += sm_o[(j * 8 + s) * HD + int(lane) * E + e] * ws;
        }
        const int pi = (m * p.n_heads + h0 + j) * p.n_blk + b;
        if (lane == 0) { part_ml[pi * 2] = gm; part_ml[pi * 2 + 1] = gs; }
        #pragma unroll
        for (int e = 0; e < E; ++e) part_o[ulong(pi) * HD + int(lane) * E + e] = acc[e];
    }
}
#define DECL_ATTN_SPLIT_G(NAME, HD, GT) \
kernel void NAME(device const half* q [[buffer(0)]], device const half* kc [[buffer(1)]], device const half* vc [[buffer(2)]], \
    device float* pml [[buffer(3)]], device float* po [[buffer(4)]], constant AttnSplitParams& p [[buffer(5)]], \
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float sm_m[8 * GT], sm_s[8 * GT], sm_o[8 * GT * HD]; \
    attn_split_g_impl<HD, GT>(q, kc, vc, pml, po, p, sm_m, sm_s, sm_o, tg, sg, lane); \
}
DECL_ATTN_SPLIT_G(attn_split_g2_64, 64, 2)
DECL_ATTN_SPLIT_G(attn_split_g4_64, 64, 4)
DECL_ATTN_SPLIT_G(attn_split_g2_128, 128, 2)
DECL_ATTN_SPLIT_G(attn_split_g4_128, 128, 4)
DECL_ATTN_SPLIT_G(attn_split_g2_256, 256, 2)

// 1.8.5.dev5: salin baris half (injeksi embedding audio ke b_x saat prefill ASR)
kernel void copy_half(device const half* src [[buffer(0)]], device half* dst [[buffer(1)]], constant uint& n [[buffer(2)]],
                      uint i [[thread_position_in_grid]])
{
    if (i < n) dst[i] = src[i];
}

// ════════════════════════════════════════════════════════════════════════════════════════════════════════════
// 1.8.5.dev6: bobot BF16 polos (tanpa kuantisasi) — checkpoint resmi seperti Qwen3-ASR. Bobot dibaca langsung dari
// mmap (zero-copy), BF16 → float lewat geser 16 bit. Aktivasi half, akumulasi float.
// ════════════════════════════════════════════════════════════════════════════════════════════════════════════
inline float bf2f(ushort u) { return as_type<float>(uint(u) << 16); }

kernel void embed_lookup_bf16(device const int* tok_ids [[buffer(0)]], device const ushort* w [[buffer(1)]],
                              device half* out [[buffer(4)]], constant QMVParams& p [[buffer(5)]],
                              uint2 gid [[thread_position_in_grid]])
{
    const int d = int(gid.x), m = int(gid.y);
    if (d >= p.K) return;
    out[ulong(m) * ulong(p.K) + ulong(d)] = half(bf2f(w[ulong(tok_ids[m]) * ulong(p.K) + ulong(d)]));
}

// GEMV dense M = 1..MM (MM ∈ {1, 2, 4, 8}): 4 simdgroup × 2 baris bobot; tiap lane 8 elemen K per langkah (16 B bobot),
// x untuk MM baris dimuat sekali per langkah lalu dipakai 2 baris bobot. Baris input ≥ M dihitung tapi tidak ditulis.
template <int MM, bool ADD>
[[kernel]] void dmv_bf16(device const half* x [[buffer(0)]], device const ushort* W [[buffer(1)]],
                         device half* out [[buffer(4)]], constant QMVMultiParams& p [[buffer(5)]],
                         uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]])
{
    const int K = p.K, N = p.N, M = p.M;
    const int row0 = (int(tg) * 4 + int(sg)) * 2;
    if (row0 >= N) return;
    const int r1 = min(row0 + 1, N - 1);
    float acc0[MM], acc1[MM];
    #pragma unroll
    for (int m = 0; m < MM; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }
    const device ushort* w0 = W + ulong(row0) * ulong(K);
    const device ushort* w1 = W + ulong(r1) * ulong(K);
    for (int k = int(lane) * 8; k < K; k += 256) {
        const ushort4 a0 = *((const device ushort4*)(w0 + k)), a1 = *((const device ushort4*)(w0 + k + 4));
        const ushort4 b0 = *((const device ushort4*)(w1 + k)), b1 = *((const device ushort4*)(w1 + k + 4));
        const float4 wa0 = float4(bf2f(a0.x), bf2f(a0.y), bf2f(a0.z), bf2f(a0.w)), wa1 = float4(bf2f(a1.x), bf2f(a1.y), bf2f(a1.z), bf2f(a1.w));
        const float4 wb0 = float4(bf2f(b0.x), bf2f(b0.y), bf2f(b0.z), bf2f(b0.w)), wb1 = float4(bf2f(b1.x), bf2f(b1.y), bf2f(b1.z), bf2f(b1.w));
        #pragma unroll
        for (int m = 0; m < MM; ++m) {
            const device half4* xp = (const device half4*)(x + ulong(m) * ulong(K) + ulong(k));
            const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
            acc0[m] += dot(wa0, x0) + dot(wa1, x1);
            acc1[m] += dot(wb0, x0) + dot(wb1, x1);
        }
    }
    #pragma unroll
    for (int m = 0; m < MM; ++m) {
        const float s0 = simd_sum(acc0[m]), s1 = simd_sum(acc1[m]);
        if (lane == 0 && m < M) {
            device half* o = out + ulong(m) * ulong(N);
            if (ADD) { o[row0] = half(float(o[row0]) + s0); if (row0 + 1 < N) o[row0 + 1] = half(float(o[row0 + 1]) + s1); }
            else     { o[row0] = half(s0);                  if (row0 + 1 < N) o[row0 + 1] = half(s1); }
        }
    }
}
template [[host_name("dmv_bf16_1")]]     [[kernel]] decltype(dmv_bf16<1, false>) dmv_bf16<1, false>;
template [[host_name("dmv_bf16_2")]]     [[kernel]] decltype(dmv_bf16<2, false>) dmv_bf16<2, false>;
template [[host_name("dmv_bf16_4")]]     [[kernel]] decltype(dmv_bf16<4, false>) dmv_bf16<4, false>;
template [[host_name("dmv_bf16_8")]]     [[kernel]] decltype(dmv_bf16<8, false>) dmv_bf16<8, false>;
template [[host_name("dmv_bf16_1_add")]] [[kernel]] decltype(dmv_bf16<1, true>)  dmv_bf16<1, true>;
template [[host_name("dmv_bf16_2_add")]] [[kernel]] decltype(dmv_bf16<2, true>)  dmv_bf16<2, true>;
template [[host_name("dmv_bf16_4_add")]] [[kernel]] decltype(dmv_bf16<4, true>)  dmv_bf16<4, true>;
template [[host_name("dmv_bf16_8_add")]] [[kernel]] decltype(dmv_bf16<8, true>)  dmv_bf16<8, true>;

// GEMM dense prefill: C[M,N] (half) = A[M,K] (half) · W[N,K]^T (bf16); ubin 64×64, langkah K 16, 4 sg 2×2 masing-masing
// 32×32 (pola vis_gemm_k16). BF16 → half saat masuk threadgroup. ADD: C += hasil (residual).
struct DmmParams { int M, N, K; };
constant constexpr int DM_LD = 24;
inline void dm_fetch_a(const device half* src, int ld, int rows, int K, int k0, int r, int kc, thread half4& x0, thread half4& x1) {
    const int k = k0 + kc;
    if (r < rows && k + 8 <= K) { const device half4* s = (const device half4*)(src + long(r) * ld + k); x0 = s[0]; x1 = s[1]; }
    else {
        half t[8];
        for (int i = 0; i < 8; ++i) t[i] = (r < rows && k + i < K) ? src[long(r) * ld + k + i] : half(0.0h);
        x0 = half4(t[0], t[1], t[2], t[3]); x1 = half4(t[4], t[5], t[6], t[7]);
    }
}
inline void dm_fetch_w(const device ushort* src, int ld, int rows, int K, int k0, int r, int kc, thread half4& x0, thread half4& x1) {
    const int k = k0 + kc;
    if (r < rows && k + 8 <= K) {
        const device ushort4* s = (const device ushort4*)(src + long(r) * ld + k);
        const ushort4 a = s[0], b = s[1];
        x0 = half4(bf2f(a.x), bf2f(a.y), bf2f(a.z), bf2f(a.w)); x1 = half4(bf2f(b.x), bf2f(b.y), bf2f(b.z), bf2f(b.w));
    } else {
        half t[8];
        for (int i = 0; i < 8; ++i) t[i] = (r < rows && k + i < K) ? half(bf2f(src[long(r) * ld + k + i])) : half(0.0h);
        x0 = half4(t[0], t[1], t[2], t[3]); x1 = half4(t[4], t[5], t[6], t[7]);
    }
}
inline void dm_store(simdgroup_float8x8 c, int r0, int c0, int M, int N, device half* C, int fm, int fn, bool add) {
    const int r = r0 + fm;
    if (r >= M) return;
    for (int e = 0; e < 2; ++e) {
        const int col = c0 + fn + e;
        if (col >= N) continue;
        const float v = c.thread_elements()[e];
        device half* d = C + long(r) * N + col;
        *d = add ? half(float(*d) + v) : half(v);
    }
}
template <bool ADD>
[[kernel, max_total_threads_per_threadgroup(128)]]
void dmm_bf16(device const half* A [[buffer(0)]], device const ushort* W [[buffer(1)]], device half* C [[buffer(4)]],
              constant DmmParams& p [[buffer(5)]],
              uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
              uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half As[64 * DM_LD], Ws[64 * DM_LD];
    const int n0 = int(tgp.x) * 64, m0 = int(tgp.y) * 64;
    const int rowsA = min(64, p.M - m0), rowsW = min(64, p.N - n0);
    const device half* Ab = A + long(m0) * p.K;
    const device ushort* Wb = W + long(n0) * p.K;
    const int sm = int(sg) >> 1, sn = int(sg) & 1;
    const threadgroup half* ap = As + (sm * 32) * DM_LD;
    const threadgroup half* bp = Ws + (sn * 32) * DM_LD;
    simdgroup_float8x8 c[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) c[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const bool act = sm * 32 < rowsA && sn * 32 < rowsW;
    const int lr = int(tid) >> 1, lk = (int(tid) & 1) * 8;
    threadgroup half4* da = (threadgroup half4*)(As + lr * DM_LD + lk);
    threadgroup half4* dw = (threadgroup half4*)(Ws + lr * DM_LD + lk);
    half4 a0, a1, w0, w1;
    dm_fetch_a(Ab, p.K, rowsA, p.K, 0, lr, lk, a0, a1);
    dm_fetch_w(Wb, p.K, rowsW, p.K, 0, lr, lk, w0, w1);
    for (int k0 = 0; k0 < p.K; k0 += 16) {
        da[0] = a0; da[1] = a1; dw[0] = w0; dw[1] = w1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + 16 < p.K) {
            dm_fetch_a(Ab, p.K, rowsA, p.K, k0 + 16, lr, lk, a0, a1);
            dm_fetch_w(Wb, p.K, rowsW, p.K, k0 + 16, lr, lk, w0, w1);
        }
        if (act) {
            #pragma unroll
            for (int kk = 0; kk < 16; kk += 8) {
                simdgroup_half8x8 x[4], y[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    simdgroup_load(x[i], ap + i * 8 * DM_LD + kk, DM_LD);
                    simdgroup_load(y[i], bp + i * 8 * DM_LD + kk, DM_LD, ulong2(0, 0), true);
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(c[i][j], x[i], y[j], c[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!act) return;
    const int qd = int(lane) / 4;
    const int fm = (qd & 4) + ((int(lane) / 2) % 4), fn = (qd & 2) * 2 + (int(lane) % 2) * 2;
    const int mr = m0 + sm * 32, nc = n0 + sn * 32;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) dm_store(c[i][j], mr + i * 8, nc + j * 8, p.M, p.N, C, fm, fn, ADD);
}
template [[host_name("dmm_bf16")]]     [[kernel]] decltype(dmm_bf16<false>) dmm_bf16<false>;
template [[host_name("dmm_bf16_add")]] [[kernel]] decltype(dmm_bf16<true>)  dmm_bf16<true>;

kernel void silu_mul(device const half* g [[buffer(0)]], device const half* u [[buffer(1)]], device half* out [[buffer(2)]],
                     constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    const float a = float(g[i]);
    out[i] = half((a / (1.0f + exp(-a))) * float(u[i]));
}

// ─── 1.8.6.dev2: kartu Bihaba Modular (LoRA, format bihaba-card/1) ───────────────────────────────────────────────
// Rumus kartu (CARD_FORMAT §3): y = W·x + Σ_j scale·α_j · ((float32(x) · A_j) · B_j), A: (in, rank), B: (rank, out),
// keduanya f32 row-major seperti di berkas kartu. Dua langkah kecil:
//   lora_down  : t[m, t_off + r] = mult · Σ_k x[m, k] · A[k, r]           (mult = scale·α; f32)
//   lora_up_add: out[m, n] = half(out[m, n] + Σ_r t[m, t_off + r] · B[r, n])  (ditambahkan ke keluaran matmul base)
// lora_down hanya membaca x, jadi boleh jalan bersamaan dengan matmul base dari x yang sama (tanpa barrier tambahan).
struct LoraParams { int M; int K; int R; int N; int t_stride; int t_off; float mult; };

kernel void lora_down(device const half* x [[buffer(0)]], device const float* A [[buffer(1)]],
                      device float* t [[buffer(2)]], constant LoraParams& p [[buffer(3)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    // threadgroup 256 = 8 simdgroup; simdgroup sg menghitung satu kolom r untuk satu baris m (reduksi atas k)
    const int m = int(tg.y);
    const int r = int(tg.x) * 8 + int(sg);
    if (m >= p.M || r >= p.R) return;
    device const half* xr = x + ulong(m) * ulong(p.K);
    float acc = 0.0f;
    for (int k = int(lane); k < p.K; k += 32) acc += float(xr[k]) * A[ulong(k) * ulong(p.R) + ulong(r)];
    acc = simd_sum(acc);
    if (lane == 0) t[ulong(m) * ulong(p.t_stride) + ulong(p.t_off + r)] = acc * p.mult;
}

kernel void lora_up_add(device const float* t [[buffer(0)]], device const float* B [[buffer(1)]],
                        device half* out [[buffer(2)]], constant LoraParams& p [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]])
{
    const int n = int(gid.x), m = int(gid.y);
    if (n >= p.N || m >= p.M) return;
    device const float* tr = t + ulong(m) * ulong(p.t_stride) + ulong(p.t_off);
    float acc = 0.0f;
    for (int r = 0; r < p.R; ++r) acc += tr[r] * B[ulong(r) * ulong(p.N) + ulong(n)];
    device half* o = out + ulong(m) * ulong(p.N) + ulong(n);
    *o = half(float(*o) + acc);
}

// ─── 1.8.6.dev2 P4: kartu terfusi (decode M ≤ 8, base bf16) ─────────────────────────────────────────────────────────
// Tujuan: menghapus dispatch & barrier tambahan jalur P3 (overhead terukur 40% di 0.36B, didominasi barrier).
//   rms_norm_lora : rms_norm + t = mult·(x̂·Aᵀ) dari baris ternormalisasi di memori threadgroup (titik qkv, gate/up)
//   silu_mul_lora : silu(g)·u + t_down dari h di memori threadgroup
//   lora_down_t   : t = mult·(x·Aᵀ) (titik o; satu-satunya dispatch + barrier tambahan per layer)
//   dmv_bf16_lora : SALINAN dmv_bf16 + epilog Σ_r t·B sebelum ditulis (kernel lama tidak diubah → jalur tanpa kartu
//                   identik bit)
// At disimpan transposed (C × K, kolom-kolom semua kartu termuat digabung; kartu tidak aktif → mult 0); B disimpan
// transposed juga (N × R). K setiap titik harus kelipatan 4 (bacaan float4) — dicek host.
#define LORA_MAX_DIM   8192
#define LORA_MAX_INTER 12288
struct LoraNormParams { int dim; float eps; int C; int rsum; int t_stride; int t_off; };
struct LoraSiluParams { int inter; int C; int rsum; int t_stride; int t_off; };
struct LoraDownTParams { int M; int K; int C; int rsum; int t_stride; int t_off; };
struct LoraEpi { int R; int t_stride; int t_off; };

// Grid semua kernel turun: (ceil(C / nsg), M) — tiap simdgroup satu kolom t, tiap threadgroup nsg kolom. (Versi
// pertama memakai satu threadgroup per baris: saat decode hanya 1 dari 32 core GPU yang membaca A → terukur lebih
// lambat dari jalur tidak terfusi.) Threadgroup kolom-0 saja yang menulis keluaran norm / silu.
inline float lora_dot4(threadgroup const half4* v4, device const float* a, int K, uint lane) {
    const device float4* a4 = (const device float4*)a;
    float acc = 0.0f;
    for (int i = int(lane); i < (K >> 2); i += 32) acc += dot(float4(v4[i]), a4[i]);
    return simd_sum(acc);
}

kernel void rms_norm_lora(device const half* x [[buffer(0)]], device const half* weight [[buffer(1)]],
                          device half* out [[buffer(2)]], constant LoraNormParams& p [[buffer(3)]],
                          device const float* At [[buffer(4)]], device float* t [[buffer(5)]],
                          constant float* mult [[buffer(6)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    // 256 thread (8 simdgroup): urutan reduksi sama persis dengan rms_norm → keluaran norm identik bit.
    const int m = int(tg.y);
    threadgroup float partial[8];
    threadgroup half xs[LORA_MAX_DIM];
    const int d4 = p.dim >> 2;
    const device half4* xm = (const device half4*)(x + m * p.dim);
    float ss = 0.0f;
    for (int i = int(tid); i < d4; i += 256) { float4 v = float4(xm[i]); ss += dot(v, v); }
    ss = simd_sum(ss);
    if (lane == 0) partial[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float total = simd_sum((lane < 8) ? partial[lane] : 0.0f);
        if (lane == 0) partial[0] = rsqrt(total / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = partial[0];
    const device half4* wm = (const device half4*)weight;
    device half4* om = (device half4*)(out + m * p.dim);
    threadgroup half4* xs4 = (threadgroup half4*)xs;
    const bool writer = tg.x == 0;
    for (int i = int(tid); i < d4; i += 256) {
        const half4 v = half4(float4(xm[i]) * inv * float4(wm[i]));   // sama persis dengan rms_norm
        xs4[i] = v;
        if (writer) om[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int c = int(tg.x) * 8 + int(sg);
    if (c >= p.C) return;
    const float acc = lora_dot4(xs4, At + ulong(c) * ulong(p.dim), p.dim, lane);
    if (lane == 0) t[ulong(m) * ulong(p.t_stride) + ulong(p.t_off + c)] = acc * mult[c % p.rsum];
}

kernel void silu_mul_lora(device const half* g [[buffer(0)]], device const half* u [[buffer(1)]],
                          device half* out [[buffer(2)]], constant LoraSiluParams& p [[buffer(3)]],
                          device const float* At [[buffer(4)]], device float* t [[buffer(5)]],
                          constant float* mult [[buffer(6)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint2 ntg [[threads_per_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    // half4: 128 thread × 5 iterasi untuk inter 2560 (versi sebelumnya 64 thread × 40 iterasi skalar berurutan — antrean
    // latensi panjang di jalur kritis; silu_mul base memakai satu thread per elemen).
    const int m = int(tg.y);
    threadgroup half hs[LORA_MAX_INTER];
    const ulong off = ulong(m) * ulong(p.inter);
    const bool writer = tg.x == 0;
    const device half4* g4 = (const device half4*)(g + off);
    const device half4* u4 = (const device half4*)(u + off);
    device half4* o4 = (device half4*)(out + off);
    threadgroup half4* hs4 = (threadgroup half4*)hs;
    for (int i = int(tid); i < (p.inter >> 2); i += int(ntg.x)) {   // ntg uint2: Metal menuntut lebar sama dengan tg
        const float4 a = float4(g4[i]), uu = float4(u4[i]);
        half4 h;
        h.x = half((a.x / (1.0f + exp(-a.x))) * uu.x);   // per komponen, rumus sama persis dengan silu_mul
        h.y = half((a.y / (1.0f + exp(-a.y))) * uu.y);
        h.z = half((a.z / (1.0f + exp(-a.z))) * uu.z);
        h.w = half((a.w / (1.0f + exp(-a.w))) * uu.w);
        hs4[i] = h;
        if (writer) o4[i] = h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int c = int(tg.x * nsg + sg);
    if (c >= p.C) return;
    const float acc = lora_dot4((threadgroup const half4*)hs, At + ulong(c) * ulong(p.inter), p.inter, lane);
    if (lane == 0) t[ulong(m) * ulong(p.t_stride) + ulong(p.t_off + c)] = acc * mult[c % p.rsum];
}

kernel void lora_down_t(device const half* x [[buffer(0)]], device const float* At [[buffer(1)]],
                        device float* t [[buffer(2)]], constant LoraDownTParams& p [[buffer(3)]],
                        constant float* mult [[buffer(4)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint nsg [[simdgroups_per_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int m = int(tg.y);
    const int c = int(tg.x * nsg + sg);
    if (m >= p.M || c >= p.C) return;
    const device half4* x4 = (const device half4*)(x + ulong(m) * ulong(p.K));
    const device float4* a4 = (const device float4*)(At + ulong(c) * ulong(p.K));
    float acc = 0.0f;
    for (int i = int(lane); i < (p.K >> 2); i += 32) acc += dot(float4(x4[i]), a4[i]);
    acc = simd_sum(acc);
    if (lane == 0) t[ulong(m) * ulong(p.t_stride) + ulong(p.t_off + c)] = acc * mult[c % p.rsum];
}

template <int MM, bool ADD>
[[kernel]] void dmv_bf16_lora(device const half* x [[buffer(0)]], device const ushort* W [[buffer(1)]],
                              device half* out [[buffer(4)]], constant QMVMultiParams& p [[buffer(5)]],
                              device const float* t [[buffer(6)]], device const float* B [[buffer(7)]],
                              constant LoraEpi& le [[buffer(8)]],
                              uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]])
{
    const int K = p.K, N = p.N, M = p.M;
    const int row0 = (int(tg) * 4 + int(sg)) * 2;
    if (row0 >= N) return;
    const int r1 = min(row0 + 1, N - 1);
    float acc0[MM], acc1[MM];
    #pragma unroll
    for (int m = 0; m < MM; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }
    const device ushort* w0 = W + ulong(row0) * ulong(K);
    const device ushort* w1 = W + ulong(r1) * ulong(K);
    // t dan B sudah siap sejak dispatch sebelumnya → dimuat SEBELUM loop utama (latensinya tersembunyi di balik loop),
    // satu lane per r bila Σrank ≤ 32; lebih dari itu → loop di epilog seperti biasa.
    const bool fastR = le.R <= 32;
    float tq[MM], bq0 = 0.0f, bq1 = 0.0f;
    #pragma unroll
    for (int m = 0; m < MM; ++m) tq[m] = 0.0f;
    if (fastR && int(lane) < le.R) {
        bq0 = B[ulong(row0) * ulong(le.R) + ulong(lane)];   // Bt: N × R
        bq1 = B[ulong(r1) * ulong(le.R) + ulong(lane)];
        #pragma unroll
        for (int m = 0; m < MM; ++m)
            if (m < M) tq[m] = t[ulong(m) * ulong(le.t_stride) + ulong(le.t_off) + ulong(lane)];
    }
    for (int k = int(lane) * 8; k < K; k += 256) {
        const ushort4 a0 = *((const device ushort4*)(w0 + k)), a1 = *((const device ushort4*)(w0 + k + 4));
        const ushort4 b0 = *((const device ushort4*)(w1 + k)), b1 = *((const device ushort4*)(w1 + k + 4));
        const float4 wa0 = float4(bf2f(a0.x), bf2f(a0.y), bf2f(a0.z), bf2f(a0.w)), wa1 = float4(bf2f(a1.x), bf2f(a1.y), bf2f(a1.z), bf2f(a1.w));
        const float4 wb0 = float4(bf2f(b0.x), bf2f(b0.y), bf2f(b0.z), bf2f(b0.w)), wb1 = float4(bf2f(b1.x), bf2f(b1.y), bf2f(b1.z), bf2f(b1.w));
        #pragma unroll
        for (int m = 0; m < MM; ++m) {
            const device half4* xp = (const device half4*)(x + ulong(m) * ulong(K) + ulong(k));
            const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
            acc0[m] += dot(wa0, x0) + dot(wa1, x1);
            acc1[m] += dot(wb0, x0) + dot(wb1, x1);
        }
    }
    #pragma unroll
    for (int m = 0; m < MM; ++m) {
        const float s0 = simd_sum(acc0[m]), s1 = simd_sum(acc1[m]);
        // epilog kartu: Σ_r t[m, t_off + r] · B[r, kolom] (lane membagi r)
        float l0, l1;
        if (fastR) { l0 = simd_sum(tq[m] * bq0); l1 = simd_sum(tq[m] * bq1); }
        else {
            device const float* tr = t + ulong(m) * ulong(le.t_stride) + ulong(le.t_off);
            l0 = 0.0f; l1 = 0.0f;
            for (int r = int(lane); r < le.R; r += 32) {
                const float tv = tr[r];
                l0 += tv * B[ulong(row0) * ulong(le.R) + ulong(r)];
                l1 += tv * B[ulong(r1) * ulong(le.R) + ulong(r)];
            }
            l0 = simd_sum(l0); l1 = simd_sum(l1);
        }
        if (lane == 0 && m < M) {
            device half* o = out + ulong(m) * ulong(N);
            if (ADD) { o[row0] = half(float(o[row0]) + s0 + l0); if (row0 + 1 < N) o[row0 + 1] = half(float(o[row0 + 1]) + s1 + l1); }
            else     { o[row0] = half(s0 + l0);                  if (row0 + 1 < N) o[row0 + 1] = half(s1 + l1); }
        }
    }
}
template [[host_name("dmv_bf16_lora_1")]]     [[kernel]] decltype(dmv_bf16_lora<1, false>) dmv_bf16_lora<1, false>;
template [[host_name("dmv_bf16_lora_2")]]     [[kernel]] decltype(dmv_bf16_lora<2, false>) dmv_bf16_lora<2, false>;
template [[host_name("dmv_bf16_lora_4")]]     [[kernel]] decltype(dmv_bf16_lora<4, false>) dmv_bf16_lora<4, false>;
template [[host_name("dmv_bf16_lora_8")]]     [[kernel]] decltype(dmv_bf16_lora<8, false>) dmv_bf16_lora<8, false>;
template [[host_name("dmv_bf16_lora_1_add")]] [[kernel]] decltype(dmv_bf16_lora<1, true>)  dmv_bf16_lora<1, true>;
template [[host_name("dmv_bf16_lora_2_add")]] [[kernel]] decltype(dmv_bf16_lora<2, true>)  dmv_bf16_lora<2, true>;
template [[host_name("dmv_bf16_lora_4_add")]] [[kernel]] decltype(dmv_bf16_lora<4, true>)  dmv_bf16_lora<4, true>;
template [[host_name("dmv_bf16_lora_8_add")]] [[kernel]] decltype(dmv_bf16_lora<8, true>)  dmv_bf16_lora<8, true>;
