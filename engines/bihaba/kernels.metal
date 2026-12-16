// ============================================================================
// bihaba-serve — Native Apple Metal Compute Kernels (Qwen3.5 Dense & MoE)
// Powered by Bihaba-Metal Engine | Created by Boy Barley from Bihaba (Team Pasai Aceh)
//
// Highlights:
//   • Native FP16 & BF16 affine quantized matvec/matmul (2b / 3b / 4b / 8b)
//   • BM=8, BN=32, BK=64 Compact-Half Hardware MMA (simdgroup_half8x8)
//   • Zero-Copy Speculative Chunked Gated DeltaNet (M=1..8) + Delayed Commit
//   • Gated Full Attention (hd=256) with Partial RoPE (Standard & YaRN)
//   • Register-Only 32-Lane SIMD Top-K + 3D Contiguous-Expert 256-Expert MoE
//   • Exact 256-Thread Top-2 -> 512 -> 1-SG SIMD Top-64 Logit Extractor
// ============================================================================

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant bool ADD_RES_C [[function_constant(0)]];
constant bool IS_BF16_C [[function_constant(1)]];   // true for Direct Zero-Copy .safetensors (BF16 scales/biases), false = FP16 scales/biases (jalur lama, tetap tersedia lewat function constant)
// 1.8.5.dev7: gerbang keluaran DeltaNet — Qwen3.5 silu(z), Qwen4 σ(z) (output_gate_type sigmoid). Function constant
// (bukan cabang runtime) agar pipeline Qwen3.5 dikompilasi persis seperti sebelumnya: cabang runtime mengubah susunan
// aritmetika fast-math dan menggeser bit (regresi jawaban chat MoE di dev7 awal).
constant bool DN_SIG_C [[function_constant(2)]];
#define DN_GATE(z) (DN_SIG_C ? (1.0f / (1.0f + exp(-(z)))) : ((z) / (1.0f + exp(-(z)))))

constant float LOG2E = 1.4426950408889634f;

struct NormParams       { int dim; float eps; };
struct QMVParams        { int K, N, gs_shift; };
struct QMVMultiParams   { int M, K, N, gs_shift; };
struct Conv1dParams     { int M, C, k_size; };
struct DeltaNetParams   { int M, n_kh, n_vh, k_hd, v_hd; float eps; };
struct QKNormRopeParams { int M, n_heads, n_kv_heads, head_dim, rope_dim, pos, max_seq; float eps; int mrope, mr_hlim, mr_wlim; };
struct GQA256Params     { int M, n_heads, n_kv_heads, pos, max_seq; };
struct TopKParams       { int M, E, top_k; };
struct MoEProjParams    { int M, K, N, top_k, gs_shift; ulong stride_w, stride_s; int small; };   // small: expert ≤ small token → jalur g4 (1.8.5.dev7)
struct DeltaNetInParams { int M, K, gs_shift, n_qkv, n_z, n_a, n_b; };
struct FullQKVParams    { int M, K, gs_shift, n_q, n_k, n_v; };

// ─────────────────────── 0. Zero-Overhead Native FP16 / BF16 Scale-Bias Loader ───────────────────────
inline half load_sb_h(device const ushort* ptr, ulong idx) {
    const ushort u = ptr[idx];
    return IS_BF16_C ? half(as_type<float>(uint(u) << 16)) : as_type<half>(u);
}

inline float load_sb_f(device const ushort* ptr, ulong idx) {
    const ushort u = ptr[idx];
    return IS_BF16_C ? as_type<float>(uint(u) << 16) : float(as_type<half>(u));
}

// ─────────────────────── 1. Multi-Token Embedding Lookup (M=1..8, 2b/3b/4b/8b) ───────────────────────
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
    const int d = int(gid.x);
    const int m = int(gid.y);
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

// ─────────────────────── 2. Multi-Token Parallel RMSNorm (grid=(M,1,1)) ───────────────────────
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

// ─────────────────────── 3. Quantized Word Dot Helpers (2b, 3b, 4b, 8b) ───────────────────────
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

// ─────────────────────── 4A. Fast M=1 Dual-Row QMV (4-Byte Aligned Zero-Copy Safe!) ───────────────────────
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
        const uint32_t w0a = w[wo0 + wi], w0b = w[wo0 + wi + 1];
        const uint32_t w1a = w[wo1 + wi], w1b = w[wo1 + wi + 1];
        const half2 hs0 = half2(load_sb_h(scales, so0 + g)), hb0 = half2(load_sb_h(biases, so0 + g));
        const half2 hs1 = half2(load_sb_h(scales, so1 + g)), hb1 = half2(load_sb_h(biases, so1 + g));
        const device half4* xp = (const device half4*)(x + gk);
        a0 += dot_4bit_word(w0a, hs0, hb0, xp) + dot_4bit_word(w0b, hs0, hb0, xp + 2);
        a1 += dot_4bit_word(w1a, hs1, hb1, xp) + dot_4bit_word(w1b, hs1, hb1, xp + 2);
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

// ─────────────────────── 4B. Multi-Token Weight-Reuse QMV (M=2..8, 4-Byte Safe!) ───────────────────────
kernel void qmv_4b_m(
    device const half* x [[buffer(0)]], device const uint32_t* w [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]],
    device half* out [[buffer(4)]], constant QMVMultiParams& p [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int M = p.M, K = p.K, N = p.N, gsh = p.gs_shift;
    const int row = int(tg_x) * 4 + int(sg);
    if (row >= N) return;
    const ulong kw = ulong(K >> 3), kg = ulong(K >> gsh);
    const ulong wo = ulong(row) * kw, so = ulong(row) * kg;
    const half2 c1024 = half2(1024.0h);

    float acc[8] = {0,0,0,0,0,0,0,0};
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
    for (int m = 0; m < M; ++m) {
        const float v = simd_sum(acc[m]);
        if (lane == 0) {
            if (ADD_RES_C) out[m * N + row] += half(v);
            else           out[m * N + row]  = half(v);
        }
    }
}

kernel void qmv_2b_m(
    device const half* x [[buffer(0)]], device const uint32_t* w [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]],
    device half* out [[buffer(4)]], constant QMVMultiParams& p [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int M = p.M, K = p.K, N = p.N, gsh = p.gs_shift;
    const int row = int(tg_x) * 4 + int(sg);
    if (row >= N) return;
    const ulong kw = ulong(K >> 4), kg = ulong(K >> gsh);
    const ulong wo = ulong(row) * kw, so = ulong(row) * kg;
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int k0 = 0; k0 < K; k0 += 512) {
        const int gk = k0 + int(lane) * 16;
        if (gk >= K) break;
        const uint32_t wv = w[wo + (gk >> 4)];
        const int g = gk >> gsh;
        const half2 hs = half2(load_sb_h(scales, so + g)), hb = half2(load_sb_h(biases, so + g));
        for (int m = 0; m < M; ++m)
            acc[m] += dot_2bit_word(wv, hs, hb, (const device half4*)(x + m * K + gk));
    }
    for (int m = 0; m < M; ++m) {
        const float v = simd_sum(acc[m]);
        if (lane == 0) {
            if (ADD_RES_C) out[m * N + row] += half(v);
            else           out[m * N + row]  = half(v);
        }
    }
}

kernel void qmv_3b_m(
    device const half* x [[buffer(0)]], device const uint32_t* w [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]],
    device half* out [[buffer(4)]], constant QMVMultiParams& p [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int M = p.M, K = p.K, N = p.N, gsh = p.gs_shift;
    const int row = int(tg_x) * 4 + int(sg);
    if (row >= N) return;
    const ulong kw = ulong((K * 3) >> 5), kg = ulong(K >> gsh);
    const ulong wo = ulong(row) * kw, so = ulong(row) * kg;
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int k0 = 0; k0 < K; k0 += 1024) {
        const int gk = k0 + int(lane) * 32;
        if (gk >= K) break;
        const int blk = (gk >> 5) * 3, g = gk >> gsh;
        const uint32_t w0 = w[wo+blk], w1 = w[wo+blk+1], w2 = w[wo+blk+2];
        const float s = load_sb_f(scales, so+g), b = load_sb_f(biases, so+g);
        for (int m = 0; m < M; ++m)
            acc[m] += dot_3bit_block32(w0, w1, w2, s, b, (const device half4*)(x + m * K + gk));
    }
    for (int m = 0; m < M; ++m) {
        const float v = simd_sum(acc[m]);
        if (lane == 0) {
            if (ADD_RES_C) out[m * N + row] += half(v);
            else           out[m * N + row]  = half(v);
        }
    }
}

kernel void qmv_8b_m(
    device const half* x [[buffer(0)]], device const uint32_t* w [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]],
    device half* out [[buffer(4)]], constant QMVMultiParams& p [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int M = p.M, K = p.K, N = p.N, gsh = p.gs_shift;
    const int row = int(tg_x) * 4 + int(sg);
    if (row >= N) return;
    const ulong kw = ulong(K >> 2), kg = ulong(K >> gsh);
    const ulong wo = ulong(row) * kw, so = ulong(row) * kg;
    float acc[8] = {0,0,0,0,0,0,0,0};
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
    for (int m = 0; m < M; ++m) {
        const float v = simd_sum(acc[m]);
        if (lane == 0) {
            if (ADD_RES_C) out[m * N + row] += half(v);
            else           out[m * N + row]  = half(v);
        }
    }
}

// ─────────────────────── 4C. Fused DeltaNet QKVZAB & FullAttn QKV (M=2..3) ───────────────────────
kernel void deltanet_in_proj_4b(
    device const half* x [[buffer(0)]],
    device const uint32_t* w_qkv [[buffer(1)]], device const ushort* s_qkv [[buffer(2)]], device const ushort* b_qkv [[buffer(3)]],
    device const uint32_t* w_z   [[buffer(4)]], device const ushort* s_z   [[buffer(5)]], device const ushort* b_z   [[buffer(6)]],
    device const uint32_t* w_a   [[buffer(7)]], device const ushort* s_a   [[buffer(8)]], device const ushort* b_a   [[buffer(9)]],
    device const uint32_t* w_b   [[buffer(10)]],device const ushort* s_b   [[buffer(11)]],device const ushort* b_b   [[buffer(12)]],
    device half* o_qkv [[buffer(13)]], device half* o_z [[buffer(14)]], device half* o_a [[buffer(15)]], device half* o_b [[buffer(16)]],
    constant DeltaNetInParams& p [[buffer(17)]],
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int M = p.M, c0 = p.n_qkv, c1 = c0 + p.n_z, c2 = c1 + p.n_a, c3 = c2 + p.n_b;
    const int g_row = int(tg_x) * 4 + int(sg);
    if (g_row >= c3) return;
    device const uint32_t* wp; device const ushort *sp, *bp; device half* op;
    int lr, stride;
    if (g_row < c0)      { wp = w_qkv; sp = s_qkv; bp = b_qkv; op = o_qkv; lr = g_row;      stride = p.n_qkv; }
    else if (g_row < c1) { wp = w_z;   sp = s_z;   bp = b_z;   op = o_z;   lr = g_row - c0; stride = p.n_z;   }
    else if (g_row < c2) { wp = w_a;   sp = s_a;   bp = b_a;   op = o_a;   lr = g_row - c1; stride = p.n_a;   }
    else                 { wp = w_b;   sp = s_b;   bp = b_b;   op = o_b;   lr = g_row - c2; stride = p.n_b;   }

    const int K = p.K, gsh = p.gs_shift;
    const ulong kw = ulong(K >> 3), kg = ulong(K >> gsh);
    const ulong wo = ulong(lr) * kw, so = ulong(lr) * kg;
    const half2 c1024 = half2(1024.0h);

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int k0 = 0; k0 < K; k0 += 512) {
        const int gk = k0 + int(lane) * 16;
        if (gk >= K) break;
        const int wi = gk >> 3, g = gk >> gsh;
        const uint32_t wvx = wp[wo + wi], wvy = wp[wo + wi + 1];
        const half2 hs = half2(load_sb_h(sp, so + g)), hb = half2(load_sb_h(bp, so + g));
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
    for (int m = 0; m < M; ++m) {
        const float v = simd_sum(acc[m]);
        if (lane == 0) op[m * stride + lr] = half(v);
    }
}

kernel void q35_qkv_proj_4b(
    device const half* x [[buffer(0)]],
    device const uint32_t* w_q [[buffer(1)]], device const ushort* s_q [[buffer(2)]], device const ushort* b_q [[buffer(3)]],
    device const uint32_t* w_k [[buffer(4)]], device const ushort* s_k [[buffer(5)]], device const ushort* b_k [[buffer(6)]],
    device const uint32_t* w_v [[buffer(7)]], device const ushort* s_v [[buffer(8)]], device const ushort* b_v [[buffer(9)]],
    device half* o_q [[buffer(10)]], device half* o_k [[buffer(11)]], device half* o_v [[buffer(12)]],
    constant FullQKVParams& p [[buffer(13)]],
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int M = p.M, c0 = p.n_q, c1 = c0 + p.n_k, c2 = c1 + p.n_v;
    const int g_row = int(tg_x) * 4 + int(sg);
    if (g_row >= c2) return;
    device const uint32_t* wp; device const ushort *sp, *bp; device half* op;
    int lr, stride;
    if (g_row < c0)      { wp = w_q; sp = s_q; bp = b_q; op = o_q; lr = g_row;      stride = p.n_q; }
    else if (g_row < c1) { wp = w_k; sp = s_k; bp = b_k; op = o_k; lr = g_row - c0; stride = p.n_k; }
    else                 { wp = w_v; sp = s_v; bp = b_v; op = o_v; lr = g_row - c1; stride = p.n_v; }

    const int K = p.K, gsh = p.gs_shift;
    const ulong kw = ulong(K >> 3), kg = ulong(K >> gsh);
    const ulong wo = ulong(lr) * kw, so = ulong(lr) * kg;
    const half2 c1024 = half2(1024.0h);

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int k0 = 0; k0 < K; k0 += 512) {
        const int gk = k0 + int(lane) * 16;
        if (gk >= K) break;
        const int wi = gk >> 3, g = gk >> gsh;
        const uint32_t wvx = wp[wo + wi], wvy = wp[wo + wi + 1];
        const half2 hs = half2(load_sb_h(sp, so + g)), hb = half2(load_sb_h(bp, so + g));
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
    for (int m = 0; m < M; ++m) {
        const float v = simd_sum(acc[m]);
        if (lane == 0) op[m * stride + lr] = half(v);
    }
}

// ─────────────────────── 4D. Multi-Token Fused Single-Pass Gate+Up SwiGLU (4-Byte Safe!) ───────────────────────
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
        const ulong kw = ulong(K >> 3), wo = ulong(row) * kw;
        for (int k0 = 0; k0 < K; k0 += 512) {
            const int gk = k0 + int(lane) * 16;
            if (gk >= K) break;
            const int wi = gk >> 3, g = gk >> gsh;
            const uint32_t ga = wg[wo+wi], gb = wg[wo+wi+1], ua = wu[wo+wi], ub = wu[wo+wi+1];
            const half2 hsg = half2(load_sb_h(sg_a, so + g)), hbg = half2(load_sb_h(bg_a, so + g));
            const half2 hsu = half2(load_sb_h(su_a, so + g)), hbu = half2(load_sb_h(bu_a, so + g));
            for (int m = 0; m < M; ++m) {
                const device half4* xp = (const device half4*)(x + m * K + gk);
                ag[m] += dot_4bit_word(ga, hsg, hbg, xp) + dot_4bit_word(gb, hsg, hbg, xp + 2);
                au[m] += dot_4bit_word(ua, hsu, hbu, xp) + dot_4bit_word(ub, hsu, hbu, xp + 2);
            }
        }
    } else if (BITS == 2) {
        const ulong kw = ulong(K >> 4), wo = ulong(row) * kw;
        for (int k0 = 0; k0 < K; k0 += 512) {
            const int gk = k0 + int(lane) * 16;
            if (gk >= K) break;
            const int kwi = gk >> 4, g = gk >> gsh;
            const uint32_t wgv = wg[wo + kwi], wuv = wu[wo + kwi];
            const half2 hsg = half2(load_sb_h(sg_a, so + g)), hbg = half2(load_sb_h(bg_a, so + g));
            const half2 hsu = half2(load_sb_h(su_a, so + g)), hbu = half2(load_sb_h(bu_a, so + g));
            for (int m = 0; m < M; ++m) {
                const device half4* xp = (const device half4*)(x + m * K + gk);
                ag[m] += dot_2bit_word(wgv, hsg, hbg, xp);
                au[m] += dot_2bit_word(wuv, hsu, hbu, xp);
            }
        }
    } else if (BITS == 3) {
        const ulong kw = ulong((K * 3) >> 5), wo = ulong(row) * kw;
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
    } else {
        const ulong kw = ulong(K >> 2), wo = ulong(row) * kw;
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
        const ulong kw = ulong(K >> 3), wo = ulong(row) * kw;
        for (int k0 = 0; k0 < K; k0 += 512) {
            const int gk = k0 + int(lane) * 16;
            if (gk >= K) break;
            const int wi = gk >> 3, g = gk >> gsh;
            const uint32_t ga = wg[wo+wi], gb = wg[wo+wi+1], ua = wu[wo+wi], ub = wu[wo+wi+1];
            const half2 hsg = half2(load_sb_h(sg_a, so + g)), hbg = half2(load_sb_h(bg_a, so + g));
            const half2 hsu = half2(load_sb_h(su_a, so + g)), hbu = half2(load_sb_h(bu_a, so + g));
            {
                const device half4* xp = (const device half4*)(x + gk);
                ag0 += dot_4bit_word(ga, hsg, hbg, xp) + dot_4bit_word(gb, hsg, hbg, xp + 2);
                au0 += dot_4bit_word(ua, hsu, hbu, xp) + dot_4bit_word(ub, hsu, hbu, xp + 2);
            }
        }
    } else if (BITS == 2) {
        const ulong kw = ulong(K >> 4), wo = ulong(row) * kw;
        for (int k0 = 0; k0 < K; k0 += 512) {
            const int gk = k0 + int(lane) * 16;
            if (gk >= K) break;
            const int kwi = gk >> 4, g = gk >> gsh;
            const uint32_t wgv = wg[wo + kwi], wuv = wu[wo + kwi];
            const half2 hsg = half2(load_sb_h(sg_a, so + g)), hbg = half2(load_sb_h(bg_a, so + g));
            const half2 hsu = half2(load_sb_h(su_a, so + g)), hbu = half2(load_sb_h(bu_a, so + g));
            {
                const device half4* xp = (const device half4*)(x + gk);
                ag0 += dot_2bit_word(wgv, hsg, hbg, xp);
                au0 += dot_2bit_word(wuv, hsu, hbu, xp);
            }
        }
    } else if (BITS == 3) {
        const ulong kw = ulong((K * 3) >> 5), wo = ulong(row) * kw;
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
    } else {
        const ulong kw = ulong(K >> 2), wo = ulong(row) * kw;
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
DECL_SWIG_M1(dense_swiglu_8b_m1, 8)

// ─────────────────────── 4E. Fast M=1 Dual-Row Fused DeltaNet-In & Full-QKV (4-Byte Safe!) ───────────────────────
kernel void deltanet_in_proj_4b_m1(
    device const half*     x      [[buffer(0)]],
    device const uint32_t* w_qkv  [[buffer(1)]],  device const ushort* s_qkv [[buffer(2)]],  device const ushort* b_qkv [[buffer(3)]],
    device const uint32_t* w_z    [[buffer(4)]],  device const ushort* s_z   [[buffer(5)]],  device const ushort* b_z   [[buffer(6)]],
    device const uint32_t* w_a    [[buffer(7)]],  device const ushort* s_a   [[buffer(8)]],  device const ushort* b_a   [[buffer(9)]],
    device const uint32_t* w_b    [[buffer(10)]], device const ushort* s_b   [[buffer(11)]], device const ushort* b_b   [[buffer(12)]],
    device half*           o_qkv  [[buffer(13)]],
    device half*           o_z    [[buffer(14)]],
    device half*           o_a    [[buffer(15)]],
    device half*           o_b    [[buffer(16)]],
    constant DeltaNetInParams& p  [[buffer(17)]],
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int g_row = (int(tg_x) * 4 + int(sg)) * 2;
    const int c0 = p.n_qkv, c1 = c0 + p.n_z, c2 = c1 + p.n_a, c3 = c2 + p.n_b;
    if (g_row >= c3) return;
    device const uint32_t* wp; device const ushort *sp, *bp; device half* op;
    int lr0, stride;
    if (g_row < c0)      { wp = w_qkv; sp = s_qkv; bp = b_qkv; op = o_qkv; lr0 = g_row;      stride = p.n_qkv; }
    else if (g_row < c1) { wp = w_z;   sp = s_z;   bp = b_z;   op = o_z;   lr0 = g_row - c0; stride = p.n_z;   }
    else if (g_row < c2) { wp = w_a;   sp = s_a;   bp = b_a;   op = o_a;   lr0 = g_row - c1; stride = p.n_a;   }
    else                 { wp = w_b;   sp = s_b;   bp = b_b;   op = o_b;   lr0 = g_row - c2; stride = p.n_b;   }

    const int K = p.K, gsh = p.gs_shift;
    const int r0 = lr0, r1 = min(lr0 + 1, stride - 1);
    const ulong kw = ulong(K >> 3), kg = ulong(K >> gsh);
    const ulong wo0 = ulong(r0)*kw, wo1 = ulong(r1)*kw;
    const ulong so0 = ulong(r0)*kg, so1 = ulong(r1)*kg;

    float a0 = 0.0f, a1 = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 512) {
        const int gk = k0 + int(lane) * 16;
        if (gk >= K) break;
        const int wi = gk >> 3, g = gk >> gsh;
        const uint32_t w0a = wp[wo0+wi], w0b = wp[wo0+wi+1];
        const uint32_t w1a = wp[wo1+wi], w1b = wp[wo1+wi+1];
        const half2 hs0 = half2(load_sb_h(sp, so0 + g)), hb0 = half2(load_sb_h(bp, so0 + g));
        const half2 hs1 = half2(load_sb_h(sp, so1 + g)), hb1 = half2(load_sb_h(bp, so1 + g));
        const device half4* xp = (const device half4*)(x + gk);
        a0 += dot_4bit_word(w0a, hs0, hb0, xp) + dot_4bit_word(w0b, hs0, hb0, xp + 2);
        a1 += dot_4bit_word(w1a, hs1, hb1, xp) + dot_4bit_word(w1b, hs1, hb1, xp + 2);
    }
    const float v0 = simd_sum(a0), v1 = simd_sum(a1);
    if (lane == 0) { op[r0] = half(v0); if (lr0 + 1 < stride) op[r1] = half(v1); }
}

kernel void q35_qkv_proj_4b_m1(
    device const half*     x   [[buffer(0)]],
    device const uint32_t* w_q [[buffer(1)]], device const ushort* s_q [[buffer(2)]], device const ushort* b_q [[buffer(3)]],
    device const uint32_t* w_k [[buffer(4)]], device const ushort* s_k [[buffer(5)]], device const ushort* b_k [[buffer(6)]],
    device const uint32_t* w_v [[buffer(7)]], device const ushort* s_v [[buffer(8)]], device const ushort* b_v [[buffer(9)]],
    device half* o_q [[buffer(10)]], device half* o_k [[buffer(11)]], device half* o_v [[buffer(12)]],
    constant FullQKVParams& p [[buffer(13)]],
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int g_row = (int(tg_x) * 4 + int(sg)) * 2;
    const int c0 = p.n_q, c1 = c0 + p.n_k, c2 = c1 + p.n_v;
    if (g_row >= c2) return;
    device const uint32_t* wp; device const ushort *sp, *bp; device half* op;
    int lr0, stride;
    if (g_row < c0)      { wp = w_q; sp = s_q; bp = b_q; op = o_q; lr0 = g_row;      stride = p.n_q; }
    else if (g_row < c1) { wp = w_k; sp = s_k; bp = b_k; op = o_k; lr0 = g_row - c0; stride = p.n_k; }
    else                 { wp = w_v; sp = s_v; bp = b_v; op = o_v; lr0 = g_row - c1; stride = p.n_v; }

    const int K = p.K, gsh = p.gs_shift;
    const int r0 = lr0, r1 = min(lr0 + 1, stride - 1);
    const ulong kw = ulong(K >> 3), kg = ulong(K >> gsh);
    const ulong wo0 = ulong(r0)*kw, wo1 = ulong(r1)*kw;
    const ulong so0 = ulong(r0)*kg, so1 = ulong(r1)*kg;

    float a0 = 0.0f, a1 = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 512) {
        const int gk = k0 + int(lane) * 16;
        if (gk >= K) break;
        const int wi = gk >> 3, g = gk >> gsh;
        const uint32_t w0a = wp[wo0+wi], w0b = wp[wo0+wi+1];
        const uint32_t w1a = wp[wo1+wi], w1b = wp[wo1+wi+1];
        const half2 hs0 = half2(load_sb_h(sp, so0 + g)), hb0 = half2(load_sb_h(bp, so0 + g));
        const half2 hs1 = half2(load_sb_h(sp, so1 + g)), hb1 = half2(load_sb_h(bp, so1 + g));
        const device half4* xp = (const device half4*)(x + gk);
        a0 += dot_4bit_word(w0a, hs0, hb0, xp) + dot_4bit_word(w0b, hs0, hb0, xp + 2);
        a1 += dot_4bit_word(w1a, hs1, hb1, xp) + dot_4bit_word(w1b, hs1, hb1, xp + 2);
    }
    const float v0 = simd_sum(a0), v1 = simd_sum(a1);
    if (lane == 0) { op[r0] = half(v0); if (lr0 + 1 < stride) op[r1] = half(v1); }
}

// ─────────────────────── 4F. BM=8·MT, BN=32, BK=64 Compact-Half Hardware MMA ───────────────────────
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

#define DECL_DN_IN_MMA(NAME, MT) \
[[max_total_threads_per_threadgroup(128)]] \
kernel void NAME( \
    device const half* x [[buffer(0)]], \
    device const uint32_t* w_qkv [[buffer(1)]], device const ushort* s_qkv [[buffer(2)]], device const ushort* b_qkv [[buffer(3)]], \
    device const uint32_t* w_z   [[buffer(4)]], device const ushort* s_z   [[buffer(5)]], device const ushort* b_z   [[buffer(6)]], \
    device const uint32_t* w_a   [[buffer(7)]], device const ushort* s_a   [[buffer(8)]], device const ushort* b_a   [[buffer(9)]], \
    device const uint32_t* w_b   [[buffer(10)]],device const ushort* s_b   [[buffer(11)]],device const ushort* b_b   [[buffer(12)]], \
    device half* o_qkv [[buffer(13)]], device half* o_z [[buffer(14)]], device half* o_a [[buffer(15)]], device half* o_b [[buffer(16)]], \
    constant DeltaNetInParams& p [[buffer(17)]], \
    uint tg_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ \
    const int t0 = (p.n_qkv + 31) >> 5, t1 = t0 + ((p.n_z + 31) >> 5), \
              t2 = t1 + ((p.n_a + 31) >> 5), t3 = t2 + ((p.n_b + 31) >> 5); \
    const int t = int(tg_x); \
    if (t >= t3) return; \
    device const uint32_t* wp; device const ushort *sp, *bp; device half* op; \
    int tile_idx, N; \
    if (t < t0)      { wp = w_qkv; sp = s_qkv; bp = b_qkv; op = o_qkv; tile_idx = t;      N = p.n_qkv; } \
    else if (t < t1) { wp = w_z;   sp = s_z;   bp = b_z;   op = o_z;   tile_idx = t - t0; N = p.n_z;   } \
    else if (t < t2) { wp = w_a;   sp = s_a;   bp = b_a;   op = o_a;   tile_idx = t - t1; N = p.n_a;   } \
    else             { wp = w_b;   sp = s_b;   bp = b_b;   op = o_b;   tile_idx = t - t2; N = p.n_b;   } \
    threadgroup half Xs[8 * MT * 64], Ws[32 * 72]; threadgroup float Cs[4 * 64]; \
    QMVMultiParams mp{p.M, p.K, N, p.gs_shift}; \
    qmm_bk64_impl<4, MT>(x, wp, sp, bp, op, mp, Xs, Ws, Cs, uint(tile_idx), tid, sg, lane); \
}
DECL_DN_IN_MMA(deltanet_in_proj_4b_mma8, 1)
DECL_DN_IN_MMA(deltanet_in_proj_4b_mmaP, 4)

#define DECL_QKV_MMA(NAME, MT) \
[[max_total_threads_per_threadgroup(128)]] \
kernel void NAME( \
    device const half* x [[buffer(0)]], \
    device const uint32_t* w_q [[buffer(1)]], device const ushort* s_q [[buffer(2)]], device const ushort* b_q [[buffer(3)]], \
    device const uint32_t* w_k [[buffer(4)]], device const ushort* s_k [[buffer(5)]], device const ushort* b_k [[buffer(6)]], \
    device const uint32_t* w_v [[buffer(7)]], device const ushort* s_v [[buffer(8)]], device const ushort* b_v [[buffer(9)]], \
    device half* o_q [[buffer(10)]], device half* o_k [[buffer(11)]], device half* o_v [[buffer(12)]], \
    constant FullQKVParams& p [[buffer(13)]], \
    uint tg_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ \
    const int t0 = (p.n_q + 31) >> 5, t1 = t0 + ((p.n_k + 31) >> 5), t2 = t1 + ((p.n_v + 31) >> 5); \
    const int t = int(tg_x); \
    if (t >= t2) return; \
    device const uint32_t* wp; device const ushort *sp, *bp; device half* op; \
    int tile_idx, N; \
    if (t < t0)      { wp = w_q; sp = s_q; bp = b_q; op = o_q; tile_idx = t;      N = p.n_q; } \
    else if (t < t1) { wp = w_k; sp = s_k; bp = b_k; op = o_k; tile_idx = t - t0; N = p.n_k; } \
    else             { wp = w_v; sp = s_v; bp = b_v; op = o_v; tile_idx = t - t1; N = p.n_v; } \
    threadgroup half Xs[8 * MT * 64], Ws[32 * 72]; threadgroup float Cs[4 * 64]; \
    QMVMultiParams mp{p.M, p.K, N, p.gs_shift}; \
    qmm_bk64_impl<4, MT>(x, wp, sp, bp, op, mp, Xs, Ws, Cs, uint(tile_idx), tid, sg, lane); \
}
DECL_QKV_MMA(q35_qkv_proj_4b_mma8, 1)
DECL_QKV_MMA(q35_qkv_proj_4b_mmaP, 4)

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

// ─── 1.7.3.dev5: GEMM prefill tile 64 token (default sejak 1.7.3.dev6; BIHABA_GEMM64=0 → kernel lama) ───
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

// ─────────────────────── 5. Zero-Copy Speculative Chunked DeltaNet (M=1 & M=2..8 + Delayed Commit) ───────────────────────
kernel void deltanet_conv1d_silu_m1(
    device half* qkv [[buffer(0)]], device half* conv_state [[buffer(1)]],
    device const half* conv_w [[buffer(2)]], constant Conv1dParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const int c = int(gid);
    if (c >= p.C) return;
    const float s0 = float(conv_state[0 * p.C + c]);
    const float s1 = float(conv_state[1 * p.C + c]);
    const float s2 = float(conv_state[2 * p.C + c]);
    const float x  = float(qkv[c]);
    const float y  = s0 * float(conv_w[c * 4 + 0]) + s1 * float(conv_w[c * 4 + 1])
                   + s2 * float(conv_w[c * 4 + 2]) + x  * float(conv_w[c * 4 + 3]);
    conv_state[0 * p.C + c] = half(s1);
    conv_state[1 * p.C + c] = half(s2);
    conv_state[2 * p.C + c] = half(x);
    qkv[c] = half(y / (1.0f + exp(-y)));
}

// 1.8.6.dev2: decode greedy berpipa (BIHABA_PIPE=1). Aritmetika sama persis dengan deltanet_conv1d_silu_m1, tetapi state
// dibaca dari conv_in dan ditulis ke conv_out (buffer kedua). Langkah ekstra yang sudah dikirim saat EOS/cancel bisa
// dibuang tanpa jejak: state lama tidak pernah ditimpa. Ketiga baris state selalu ditulis, jadi conv_out lengkap.
kernel void deltanet_conv1d_silu_m1_pp(
    device half* qkv [[buffer(0)]], device const half* conv_in [[buffer(1)]],
    device const half* conv_w [[buffer(2)]], constant Conv1dParams& p [[buffer(3)]],
    device half* conv_out [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    const int c = int(gid);
    if (c >= p.C) return;
    const float s0 = float(conv_in[0 * p.C + c]);
    const float s1 = float(conv_in[1 * p.C + c]);
    const float s2 = float(conv_in[2 * p.C + c]);
    const float x  = float(qkv[c]);
    const float y  = s0 * float(conv_w[c * 4 + 0]) + s1 * float(conv_w[c * 4 + 1])
                   + s2 * float(conv_w[c * 4 + 2]) + x  * float(conv_w[c * 4 + 3]);
    conv_out[0 * p.C + c] = half(s1);
    conv_out[1 * p.C + c] = half(s2);
    conv_out[2 * p.C + c] = half(x);
    qkv[c] = half(y / (1.0f + exp(-y)));
}

kernel void deltanet_conv1d_silu_spec(
    device half* qkv [[buffer(0)]], device const half* conv_state [[buffer(1)]],
    device const half* conv_w [[buffer(2)]], device half* raw_hist [[buffer(3)]],
    constant Conv1dParams& p [[buffer(4)]], uint gid [[thread_position_in_grid]])
{
    const int c = int(gid);
    if (c >= p.C) return;
    float w0 = float(conv_state[0 * p.C + c]);
    float w1 = float(conv_state[1 * p.C + c]);
    float w2 = float(conv_state[2 * p.C + c]);
    const float cw0 = float(conv_w[c * 4 + 0]), cw1 = float(conv_w[c * 4 + 1]);
    const float cw2 = float(conv_w[c * 4 + 2]), cw3 = float(conv_w[c * 4 + 3]);
    for (int m = 0; m < p.M; ++m) {
        const int idx = m * p.C + c;
        const float x = float(qkv[idx]);
        raw_hist[idx] = half(x);
        const float y = w0 * cw0 + w1 * cw1 + w2 * cw2 + x * cw3;
        qkv[idx] = half(y / (1.0f + exp(-y)));
        w0 = w1; w1 = w2; w2 = x;
    }
}

template <int NSG>
inline void deltanet_recurrent_m1_impl(
    device const half* qkv, device const half* z_buf,
    device const half* a_buf, device const half* b_buf,
    device const float* A_log, device const float* dt_bias,
    device const half* norm_w, device const float* S_in, device float* S_out,
    device half* out, constant DeltaNetParams& p,
    uint tg_x, uint tid, uint sg, uint lane, threadgroup float* q_s, threadgroup float* k_s, threadgroup float* y_s,
    threadgroup float* sm_ss)
{
    const int hv = int(tg_x);
    if (hv >= p.n_vh) return;
    const int rep = p.n_vh / p.n_kh, hk = hv / rep, k_dim = p.n_kh * p.k_hd;


    const device half* q_ptr = qkv + hk * p.k_hd;
    const device half* k_ptr = qkv + k_dim + hk * p.k_hd;
    const device half* v_ptr = qkv + 2 * k_dim + hv * p.v_hd;

    float qv_t = (int(tid) < p.k_hd) ? float(q_ptr[tid]) : 0.0f;
    float kv_t = (int(tid) < p.k_hd) ? float(k_ptr[tid]) : 0.0f;
    float q_ss = simd_sum(qv_t * qv_t), k_ss = simd_sum(kv_t * kv_t);
    if (lane == 0) sm_ss[sg] = q_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float q_inv = rsqrt(sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3] + 1e-6f) * rsqrt(float(p.k_hd));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) sm_ss[sg] = k_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float k_inv = rsqrt(sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3] + 1e-6f);
    if (int(tid) < p.k_hd) { q_s[tid] = qv_t * q_inv; k_s[tid] = kv_t * k_inv; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sp_in = float(a_buf[hv]) + dt_bias[hv];
    const float sp    = (sp_in > 20.0f) ? sp_in : log(1.0f + exp(sp_in));
    const float decay = exp(-exp(A_log[hv]) * sp);
    const float beta  = 1.0f / (1.0f + exp(-float(b_buf[hv])));

    const int col4 = int(lane) * 4;
    const float4 q_vec = float4(q_s[col4], q_s[col4+1], q_s[col4+2], q_s[col4+3]);
    const float4 k_vec = float4(k_s[col4], k_s[col4+1], k_s[col4+2], k_s[col4+3]);
    // S_in == S_out (kernel lama, in place) atau dua buffer (_pp, decode berpipa): tiap elemen dibaca lalu ditulis
    // oleh thread yang sama, jadi kedua bentuk memberi angka identik; semua v_hd × k_hd elemen ditulis.
    const ulong head_off = ulong(hv) * ulong(p.v_hd * p.k_hd);
    const device float4* S_head_in = (const device float4*)(S_in + head_off);
    device float4* S_head = (device float4*)(S_out + head_off);
    const int stride4 = p.k_hd >> 2;

    for (int vi = int(sg); vi < p.v_hd; vi += NSG) {
        const device float4* s_row_in = S_head_in + vi * stride4;
        device float4* s_row = S_head + vi * stride4;
        float4 sv = s_row_in[lane] * decay;
        const float v_pred = simd_sum(dot(sv, k_vec));
        const float delta  = beta * (float(v_ptr[vi]) - v_pred);
        sv = fma(float4(delta), k_vec, sv);
        s_row[lane] = sv;
        const float yv = simd_sum(dot(sv, q_vec));
        if (lane == 0) y_s[vi] = yv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float yv_t = (int(tid) < p.v_hd) ? y_s[tid] : 0.0f;
    float y_ss = simd_sum(yv_t * yv_t);
    if (lane == 0) sm_ss[sg] = y_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float y_inv = rsqrt((sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3]) / float(p.v_hd) + p.eps);
    if (int(tid) < p.v_hd) {
        const float zv = float(z_buf[hv * p.v_hd + int(tid)]);
        out[hv * p.v_hd + int(tid)] = half((yv_t * y_inv * float(norm_w[tid])) * DN_GATE(zv));
    }
}

// Rekurensi DeltaNet M=1 (template NSG; dev11 mencoba NSG=32/1024 thread: aktif, tanpa untung → hanya NSG=8).
#define DECL_DN_M1(NAME, NSG) \
kernel void NAME( \
    device const half* qkv [[buffer(0)]], device const half* z_buf [[buffer(1)]], \
    device const half* a_buf [[buffer(2)]], device const half* b_buf [[buffer(3)]], \
    device const float* A_log [[buffer(4)]], device const float* dt_bias [[buffer(5)]], \
    device const half* norm_w [[buffer(6)]], device float* S_state [[buffer(7)]], \
    device half* out [[buffer(8)]], constant DeltaNetParams& p [[buffer(9)]], \
    uint tg_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float q_s[128], k_s[128], y_s[128], sm_ss[NSG]; \
    deltanet_recurrent_m1_impl<NSG>(qkv, z_buf, a_buf, b_buf, A_log, dt_bias, norm_w, S_state, S_state, out, p, \
                                    tg_x, tid, sg, lane, q_s, k_s, y_s, sm_ss); \
}
DECL_DN_M1(deltanet_recurrent_m1, 8)

// 1.8.6.dev2: varian ping-pong untuk decode greedy berpipa — state dibaca dari S_in (buffer 7), ditulis ke S_out
// (buffer 10). Lalu lintas memori sama dengan versi in place (baca + tulis state sekali), aritmetika identik.
kernel void deltanet_recurrent_m1_pp(
    device const half* qkv [[buffer(0)]], device const half* z_buf [[buffer(1)]],
    device const half* a_buf [[buffer(2)]], device const half* b_buf [[buffer(3)]],
    device const float* A_log [[buffer(4)]], device const float* dt_bias [[buffer(5)]],
    device const half* norm_w [[buffer(6)]], device const float* S_in [[buffer(7)]],
    device half* out [[buffer(8)]], constant DeltaNetParams& p [[buffer(9)]],
    device float* S_out [[buffer(10)]],
    uint tg_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float q_s[128], k_s[128], y_s[128], sm_ss[8];
    deltanet_recurrent_m1_impl<8>(qkv, z_buf, a_buf, b_buf, A_log, dt_bias, norm_w, S_in, S_out, out, p,
                                  tg_x, tid, sg, lane, q_s, k_s, y_s, sm_ss);
}

kernel void deltanet_recurrent_spec(
    device const half* qkv [[buffer(0)]], device const half* z_buf [[buffer(1)]],
    device const half* a_buf [[buffer(2)]], device const half* b_buf [[buffer(3)]],
    device const float* A_log [[buffer(4)]], device const float* dt_bias [[buffer(5)]],
    device const half* norm_w [[buffer(6)]], device const float* S_state [[buffer(7)]],
    device half* out [[buffer(8)]],
    device float* hist_k [[buffer(9)]], device float* hist_d [[buffer(10)]], device float* hist_dec [[buffer(11)]],
    constant DeltaNetParams& p [[buffer(12)]],
    uint tg_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int hv = int(tg_x);
    if (hv >= p.n_vh) return;
    const int M = p.M, rep = p.n_vh / p.n_kh, hk = hv / rep;
    const int k_dim = p.n_kh * p.k_hd, v_dim = p.n_vh * p.v_hd, qkv_stride = 2 * k_dim + v_dim;

    threadgroup float q_s[8][128], k_s[8][128], y_s[8][128], dec_s[8], bet_s[8], sm_ss[8];

    for (int m = 0; m < M; ++m) {
        const device half* q_ptr = qkv + m * qkv_stride + hk * p.k_hd;
        const device half* k_ptr = qkv + m * qkv_stride + k_dim + hk * p.k_hd;
        float qv_t = (int(tid) < p.k_hd) ? float(q_ptr[tid]) : 0.0f;
        float kv_t = (int(tid) < p.k_hd) ? float(k_ptr[tid]) : 0.0f;
        float q_ss = simd_sum(qv_t * qv_t), k_ss = simd_sum(kv_t * kv_t);
        if (lane == 0) sm_ss[sg] = q_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float q_inv = rsqrt(sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3] + 1e-6f) * rsqrt(float(p.k_hd));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) sm_ss[sg] = k_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float k_inv = rsqrt(sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3] + 1e-6f);
        if (int(tid) < p.k_hd) {
            const float kn = kv_t * k_inv;
            q_s[m][tid] = qv_t * q_inv;
            k_s[m][tid] = kn;
            hist_k[(m * p.n_vh + hv) * p.k_hd + int(tid)] = kn;
        }
        if (tid == 0) {
            const float sp_in = float(a_buf[m * p.n_vh + hv]) + dt_bias[hv];
            const float sp    = (sp_in > 20.0f) ? sp_in : log(1.0f + exp(sp_in));
            const float dec   = exp(-exp(A_log[hv]) * sp);
            dec_s[m] = dec;
            bet_s[m] = 1.0f / (1.0f + exp(-float(b_buf[m * p.n_vh + hv])));
            hist_dec[m * p.n_vh + hv] = dec;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int col4 = int(lane) * 4;
    const device float4* S_head = (const device float4*)(S_state + ulong(hv) * ulong(p.v_hd * p.k_hd));
    const int stride4 = p.k_hd >> 2;

    for (int vi = int(sg); vi < p.v_hd; vi += 8) {
        float4 sv = S_head[vi * stride4 + lane];
        for (int m = 0; m < M; ++m) {
            const float4 k_vec = float4(k_s[m][col4], k_s[m][col4+1], k_s[m][col4+2], k_s[m][col4+3]);
            const float4 q_vec = float4(q_s[m][col4], q_s[m][col4+1], q_s[m][col4+2], q_s[m][col4+3]);
            sv = sv * dec_s[m];
            const float v_pred = simd_sum(dot(sv, k_vec));
            const float v_val  = float(qkv[m * qkv_stride + 2 * k_dim + hv * p.v_hd + vi]);
            const float delta  = bet_s[m] * (v_val - v_pred);
            sv = fma(float4(delta), k_vec, sv);
            const float yv = simd_sum(dot(sv, q_vec));
            if (lane == 0) {
                y_s[m][vi] = yv;
                hist_d[(m * p.n_vh + hv) * p.v_hd + vi] = delta;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int m = 0; m < M; ++m) {
        float yv_t = (int(tid) < p.v_hd) ? y_s[m][tid] : 0.0f;
        float y_ss = simd_sum(yv_t * yv_t);
        if (lane == 0) sm_ss[sg] = y_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float y_inv = rsqrt((sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3]) / float(p.v_hd) + p.eps);
        if (int(tid) < p.v_hd) {
            const int o_idx = m * v_dim + hv * p.v_hd + int(tid);
            const float zv = float(z_buf[o_idx]);
            out[o_idx] = half((yv_t * y_inv * float(norm_w[tid])) * DN_GATE(zv));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ─────────────────────── 5B. Prefill DeltaNet (M bebas, state langsung diperbarui) ───────────────────────
// Prefill tidak butuh rollback: state diperbarui token demi token di dalam SATU dispatch, dengan urutan
// operasi yang sama persis dengan jalur M=1 (deltanet_recurrent_m1) → hasil identik dengan decode satu-satu.
// Baris state S (v_hd × k_hd float) disimpan di register selama seluruh chunk: dibaca & ditulis sekali.
kernel void deltanet_conv1d_silu_prefill(
    device half* qkv [[buffer(0)]], device half* conv_state [[buffer(1)]],
    device const half* conv_w [[buffer(2)]], constant Conv1dParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const int c = int(gid);
    if (c >= p.C) return;
    float w0 = float(conv_state[0 * p.C + c]);
    float w1 = float(conv_state[1 * p.C + c]);
    float w2 = float(conv_state[2 * p.C + c]);
    const float cw0 = float(conv_w[c * 4 + 0]), cw1 = float(conv_w[c * 4 + 1]);
    const float cw2 = float(conv_w[c * 4 + 2]), cw3 = float(conv_w[c * 4 + 3]);
    for (int m = 0; m < p.M; ++m) {
        const int idx = m * p.C + c;
        const float x = float(qkv[idx]);
        const float y = w0 * cw0 + w1 * cw1 + w2 * cw2 + x * cw3;
        qkv[idx] = half(y / (1.0f + exp(-y)));
        w0 = w1; w1 = w2; w2 = x;
    }
    conv_state[0 * p.C + c] = half(w0);
    conv_state[1 * p.C + c] = half(w1);
    conv_state[2 * p.C + c] = half(w2);
}

kernel void deltanet_recurrent_prefill(
    device const half* qkv [[buffer(0)]], device const half* z_buf [[buffer(1)]],
    device const half* a_buf [[buffer(2)]], device const half* b_buf [[buffer(3)]],
    device const float* A_log [[buffer(4)]], device const float* dt_bias [[buffer(5)]],
    device const half* norm_w [[buffer(6)]], device float* S_state [[buffer(7)]],
    device half* out [[buffer(8)]], constant DeltaNetParams& p [[buffer(9)]],
    uint tg_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int hv = int(tg_x);
    if (hv >= p.n_vh) return;
    const int rep = p.n_vh / p.n_kh, hk = hv / rep;
    const int k_dim = p.n_kh * p.k_hd, v_dim = p.n_vh * p.v_hd, qkv_stride = 2 * k_dim + v_dim;

    threadgroup float q_s[128], k_s[128], y_s[128], sm_ss[8];

    const int col4 = int(lane) * 4;
    device float4* S_head = (device float4*)(S_state + ulong(hv) * ulong(p.v_hd * p.k_hd));
    const int stride4 = p.k_hd >> 2;
    const int nrows = (p.v_hd - int(sg) + 7) >> 3;      // baris vi = sg + 8j, j < nrows (≤ 16)

    float4 sv[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) if (j < nrows) sv[j] = S_head[(int(sg) + 8 * j) * stride4 + lane];

    for (int m = 0; m < p.M; ++m) {
        const device half* q_ptr = qkv + m * qkv_stride + hk * p.k_hd;
        const device half* k_ptr = qkv + m * qkv_stride + k_dim + hk * p.k_hd;
        const device half* v_ptr = qkv + m * qkv_stride + 2 * k_dim + hv * p.v_hd;

        float qv_t = (int(tid) < p.k_hd) ? float(q_ptr[tid]) : 0.0f;
        float kv_t = (int(tid) < p.k_hd) ? float(k_ptr[tid]) : 0.0f;
        float q_ss = simd_sum(qv_t * qv_t), k_ss = simd_sum(kv_t * kv_t);
        if (lane == 0) sm_ss[sg] = q_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float q_inv = rsqrt(sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3] + 1e-6f) * rsqrt(float(p.k_hd));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) sm_ss[sg] = k_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float k_inv = rsqrt(sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3] + 1e-6f);
        if (int(tid) < p.k_hd) { q_s[tid] = qv_t * q_inv; k_s[tid] = kv_t * k_inv; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float sp_in = float(a_buf[m * p.n_vh + hv]) + dt_bias[hv];
        const float sp    = (sp_in > 20.0f) ? sp_in : log(1.0f + exp(sp_in));
        const float decay = exp(-exp(A_log[hv]) * sp);
        const float beta  = 1.0f / (1.0f + exp(-float(b_buf[m * p.n_vh + hv])));

        const float4 q_vec = float4(q_s[col4], q_s[col4+1], q_s[col4+2], q_s[col4+3]);
        const float4 k_vec = float4(k_s[col4], k_s[col4+1], k_s[col4+2], k_s[col4+3]);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (j < nrows) {
                const int vi = int(sg) + 8 * j;
                float4 s = sv[j] * decay;
                const float v_pred = simd_sum(dot(s, k_vec));
                const float delta  = beta * (float(v_ptr[vi]) - v_pred);
                s = fma(float4(delta), k_vec, s);
                sv[j] = s;
                const float yv = simd_sum(dot(s, q_vec));
                if (lane == 0) y_s[vi] = yv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float yv_t = (int(tid) < p.v_hd) ? y_s[tid] : 0.0f;
        float y_ss = simd_sum(yv_t * yv_t);
        if (lane == 0) sm_ss[sg] = y_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float y_inv = rsqrt((sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3]) / float(p.v_hd) + p.eps);
        if (int(tid) < p.v_hd) {
            const int o_idx = m * v_dim + hv * p.v_hd + int(tid);
            const float zv = float(z_buf[o_idx]);
            out[o_idx] = half((yv_t * y_inv * float(norm_w[tid])) * DN_GATE(zv));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);   // sm_ss / q_s / y_s dipakai ulang token berikutnya
    }

    #pragma unroll
    for (int j = 0; j < 16; ++j) if (j < nrows) S_head[(int(sg) + 8 * j) * stride4 + lane] = sv[j];
}

// ─── 1.7.4.dev5: prefill DeltaNet paralel (pola gated_delta MLX), opt-in BIHABA_DN_SCAN=1 ───
// Kernel lama: lin_vh threadgroup (±32 untuk seluruh GPU), tiap simdgroup 16 baris state berurutan per token, 5 barrier/token.
// Baru, 3 kernel, rumus per elemen DISALIN dari deltanet_recurrent_prefill → diharapkan bit-identik:
//  1) dn_prep  : grid (n_kh, M), TG 128 — q/k ternormalisasi (float) + decay/beta per (token, head v).
//  2) dn_scan  : TG 128 = 4 simdgroup, tiap simdgroup DN_R baris state (k_hd = 128 → float4 per lane), loop token.
//  3) dn_gate  : grid (n_vh, M), TG 128 — RMSNorm keluaran per head × silu(z).
constant constexpr int DN_R = 4;

kernel void deltanet_pf_prep(
    device const half* qkv [[buffer(0)]], device const half* a_buf [[buffer(1)]], device const half* b_buf [[buffer(2)]],
    device const float* A_log [[buffer(3)]], device const float* dt_bias [[buffer(4)]],
    device float* qn [[buffer(5)]], device float* kn [[buffer(6)]], device float* dec [[buffer(7)]], device float* bet [[buffer(8)]],
    constant DeltaNetParams& p [[buffer(9)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sm_ss[4];
    const int hk = int(tgp.x), m = int(tgp.y);
    if (hk >= p.n_kh || m >= p.M) return;
    const int k_dim = p.n_kh * p.k_hd, v_dim = p.n_vh * p.v_hd, qkv_stride = 2 * k_dim + v_dim;
    const device half* q_ptr = qkv + m * qkv_stride + hk * p.k_hd;
    const device half* k_ptr = qkv + m * qkv_stride + k_dim + hk * p.k_hd;
    const float qv_t = (int(tid) < p.k_hd) ? float(q_ptr[tid]) : 0.0f;
    const float kv_t = (int(tid) < p.k_hd) ? float(k_ptr[tid]) : 0.0f;
    const float q_ss = simd_sum(qv_t * qv_t), k_ss = simd_sum(kv_t * kv_t);
    if (lane == 0) sm_ss[sg] = q_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float q_inv = rsqrt(sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3] + 1e-6f) * rsqrt(float(p.k_hd));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) sm_ss[sg] = k_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float k_inv = rsqrt(sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3] + 1e-6f);
    if (int(tid) < p.k_hd) {
        const ulong o = (ulong(m) * ulong(p.n_kh) + ulong(hk)) * ulong(p.k_hd) + tid;
        qn[o] = qv_t * q_inv; kn[o] = kv_t * k_inv;
    }
    const int rep = p.n_vh / p.n_kh;
    if (int(tid) < rep) {
        const int hv = hk * rep + int(tid);
        const float sp_in = float(a_buf[m * p.n_vh + hv]) + dt_bias[hv];
        const float sp    = (sp_in > 20.0f) ? sp_in : log(1.0f + exp(sp_in));
        dec[m * p.n_vh + hv] = exp(-exp(A_log[hv]) * sp);
        bet[m * p.n_vh + hv] = 1.0f / (1.0f + exp(-float(b_buf[m * p.n_vh + hv])));
    }
}

kernel void deltanet_pf_scan(
    device const half* qkv [[buffer(0)]], device const float* qn [[buffer(1)]], device const float* kn [[buffer(2)]],
    device const float* dec [[buffer(3)]], device const float* bet [[buffer(4)]],
    device float* S_state [[buffer(5)]], device float* yraw [[buffer(6)]], constant DeltaNetParams& p [[buffer(7)]],
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int gr0 = (int(tg_x) * 4 + int(sg)) * DN_R;          // baris global pertama (hv * v_hd + vi)
    if (gr0 >= p.n_vh * p.v_hd) return;
    const int hv = gr0 / p.v_hd, vi0 = gr0 - hv * p.v_hd;
    const int rep = p.n_vh / p.n_kh, hk = hv / rep;
    const int k_dim = p.n_kh * p.k_hd, v_dim = p.n_vh * p.v_hd, qkv_stride = 2 * k_dim + v_dim;
    device float4* S_head = (device float4*)(S_state + ulong(hv) * ulong(p.v_hd * p.k_hd));
    const int stride4 = p.k_hd >> 2;
    float4 sv[DN_R];
    #pragma unroll
    for (int r = 0; r < DN_R; ++r) sv[r] = S_head[(vi0 + r) * stride4 + int(lane)];
    for (int m = 0; m < p.M; ++m) {
        const ulong qo = (ulong(m) * ulong(p.n_kh) + ulong(hk)) * ulong(p.k_hd);
        const float4 q_vec = ((const device float4*)(qn + qo))[lane];
        const float4 k_vec = ((const device float4*)(kn + qo))[lane];
        const float decay = dec[m * p.n_vh + hv], beta = bet[m * p.n_vh + hv];
        const device half* v_ptr = qkv + m * qkv_stride + 2 * k_dim + hv * p.v_hd;
        #pragma unroll
        for (int r = 0; r < DN_R; ++r) {
            const int vi = vi0 + r;
            float4 s = sv[r] * decay;
            const float v_pred = simd_sum(dot(s, k_vec));
            const float delta  = beta * (float(v_ptr[vi]) - v_pred);
            s = fma(float4(delta), k_vec, s);
            sv[r] = s;
            const float yv = simd_sum(dot(s, q_vec));
            if (lane == 0) yraw[ulong(m) * ulong(v_dim) + ulong(hv * p.v_hd + vi)] = yv;
        }
    }
    #pragma unroll
    for (int r = 0; r < DN_R; ++r) S_head[(vi0 + r) * stride4 + int(lane)] = sv[r];
}

kernel void deltanet_pf_gate(
    device const float* yraw [[buffer(0)]], device const half* z_buf [[buffer(1)]], device const half* norm_w [[buffer(2)]],
    device half* out [[buffer(3)]], constant DeltaNetParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sm_ss[4];
    const int hv = int(tgp.x), m = int(tgp.y);
    if (hv >= p.n_vh || m >= p.M) return;
    const int v_dim = p.n_vh * p.v_hd;
    const int o_idx = m * v_dim + hv * p.v_hd + int(tid);
    const float yv_t = (int(tid) < p.v_hd) ? yraw[o_idx] : 0.0f;
    const float y_ss = simd_sum(yv_t * yv_t);
    if (lane == 0) sm_ss[sg] = y_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float y_inv = rsqrt((sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3]) / float(p.v_hd) + p.eps);
    if (int(tid) < p.v_hd) {
        const float zv = float(z_buf[o_idx]);
        out[o_idx] = half((yv_t * y_inv * float(norm_w[tid])) * DN_GATE(zv));
    }
}

kernel void deltanet_commit_conv1d(
    device half* conv_state [[buffer(0)]], device const half* raw_hist [[buffer(1)]],
    constant Conv1dParams& p [[buffer(2)]], uint gid [[thread_position_in_grid]])
{
    const int c = int(gid);
    if (c >= p.C) return;
    half w0 = conv_state[0 * p.C + c], w1 = conv_state[1 * p.C + c], w2 = conv_state[2 * p.C + c];
    for (int m = 0; m < p.M; ++m) { half x = raw_hist[m * p.C + c]; w0 = w1; w1 = w2; w2 = x; }
    conv_state[0 * p.C + c] = w0; conv_state[1 * p.C + c] = w1; conv_state[2 * p.C + c] = w2;
}

kernel void deltanet_commit_state(
    device float* S_state [[buffer(0)]], device const float* hist_k [[buffer(1)]],
    device const float* hist_d [[buffer(2)]], device const float* hist_dec [[buffer(3)]],
    constant DeltaNetParams& p [[buffer(4)]],
    uint tg_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int hv = int(tg_x);
    if (hv >= p.n_vh) return;
    threadgroup float k_s[8][128];
    for (int m = 0; m < p.M; ++m)
        if (int(tid) < p.k_hd) k_s[m][tid] = hist_k[(m * p.n_vh + hv) * p.k_hd + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int col4 = int(lane) * 4;
    device float4* S_head = (device float4*)(S_state + ulong(hv) * ulong(p.v_hd * p.k_hd));
    const int stride4 = p.k_hd >> 2;
    for (int vi = int(sg); vi < p.v_hd; vi += 8) {
        float4 sv = S_head[vi * stride4 + lane];
        for (int m = 0; m < p.M; ++m) {
            const float4 k_vec = float4(k_s[m][col4], k_s[m][col4+1], k_s[m][col4+2], k_s[m][col4+3]);
            sv = fma(float4(hist_d[(m * p.n_vh + hv) * p.v_hd + vi]), k_vec, sv * hist_dec[m * p.n_vh + hv]);
        }
        S_head[vi * stride4 + lane] = sv;
    }
}

// ─────────────────────── 6. Multi-Token Gated Full Attention hd=256 (M=1..8) ───────────────────────
kernel void q35_qknorm_rope_kv(
    device const half* q_and_gate [[buffer(0)]], device const half* k_in [[buffer(1)]], device const half* v_in [[buffer(2)]],
    device half* q_out [[buffer(3)]], device half* gate_out [[buffer(4)]],
    device half* k_cache [[buffer(5)]], device half* v_cache [[buffer(6)]],
    device const half* cos_t [[buffer(7)]], device const half* sin_t [[buffer(8)]],
    device const half* q_norm [[buffer(9)]], device const half* k_norm [[buffer(10)]],
    constant QKNormRopeParams& p [[buffer(11)]],
    device const int* mpos [[buffer(12)]],
    uint2 tg_id [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    const int h = int(tg_id.x), m = int(tg_id.y);
    if (h >= p.n_heads || m >= p.M) return;
    const int hd = p.head_dim, half_r = p.rope_dim >> 1, cur_pos = p.pos + m, q_stride = p.n_heads * hd;
    // 1.7.6.dev8 MRoPE (vision): posisi rotary per baris (t, h, w) dari mpos; frekuensi j (= lane) memakai posisi h bila
    // j ≡ 1 (mod 3) dan j < mr_hlim, posisi w bila j ≡ 2 (mod 3) dan j < mr_wlim, selain itu t. Slot KV tetap cur_pos.
    // mrope = 0 (tanpa gambar) → rpos = cur_pos, identik dengan sebelumnya.
    int rpos = cur_pos;
    if (p.mrope) {
        const int j = int(lane);
        const int axis = (j % 3 == 1 && j < p.mr_hlim) ? 1 : ((j % 3 == 2 && j < p.mr_wlim) ? 2 : 0);
        rpos = mpos[m * 3 + axis];
    }
    const device half* q_src = q_and_gate + m * (2 * q_stride) + h * (2 * hd);
    const device half* g_src = q_src + hd;

    float qv[8], q_ss = 0.0f;
    for (int k = 0; k < 8; ++k) {
        const int idx = k * 32 + int(lane);
        qv[k] = float(q_src[idx]); q_ss += qv[k] * qv[k];
        gate_out[m * q_stride + h * hd + idx] = g_src[idx];
    }
    const float q_inv = rsqrt(simd_sum(q_ss) / float(hd) + p.eps);
    for (int k = 0; k < 8; ++k) qv[k] *= q_inv * float(q_norm[k * 32 + int(lane)]);
    const float c = float(cos_t[rpos * half_r + int(lane)]), s = float(sin_t[rpos * half_r + int(lane)]);
    const float rq0 = qv[0] * c - qv[1] * s, rq1 = qv[1] * c + qv[0] * s;
    qv[0] = rq0; qv[1] = rq1;
    for (int k = 0; k < 8; ++k) q_out[m * q_stride + h * hd + k * 32 + int(lane)] = half(qv[k]);

    if (h < p.n_kv_heads) {
        const int kv_stride = p.n_kv_heads * hd;
        const device half *k_src = k_in + m * kv_stride + h * hd, *v_src = v_in + m * kv_stride + h * hd;
        const ulong dst = (ulong(h) * ulong(p.max_seq) + ulong(cur_pos)) * ulong(hd);
        float kv[8], k_ss = 0.0f;
        for (int k = 0; k < 8; ++k) {
            const int idx = k * 32 + int(lane);
            kv[k] = float(k_src[idx]); k_ss += kv[k] * kv[k]; v_cache[dst + idx] = v_src[idx];
        }
        const float k_inv = rsqrt(simd_sum(k_ss) / float(hd) + p.eps);
        for (int k = 0; k < 8; ++k) kv[k] *= k_inv * float(k_norm[k * 32 + int(lane)]);
        const float rk0 = kv[0] * c - kv[1] * s, rk1 = kv[1] * c + kv[0] * s;
        kv[0] = rk0; kv[1] = rk1;
        for (int k = 0; k < 8; ++k) k_cache[dst + k * 32 + int(lane)] = half(kv[k]);
    }
}

// 1.7.6.dev8 vision: salin baris embedding gambar (half) ke aliran residual b_x. p = (dim, baris_sumber0, baris_tujuan0, jumlah)
kernel void vis_inject_rows(device const half* src [[buffer(0)]], device half* x [[buffer(1)]], constant int4& p [[buffer(2)]],
                            uint2 gid [[thread_position_in_grid]])
{
    if (int(gid.x) >= p.x || int(gid.y) >= p.w) return;
    x[ulong(p.z + int(gid.y)) * ulong(p.x) + gid.x] = src[ulong(p.y + int(gid.y)) * ulong(p.x) + gid.x];
}

kernel void gqa_attention_256_gated(
    device const half* q_buf [[buffer(0)]], device const half* gate_buf [[buffer(1)]],
    device const half* k_cache [[buffer(2)]], device const half* v_cache [[buffer(3)]],
    device half* attn_out [[buffer(4)]], constant GQA256Params& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int h = int(tg_id.x), m = int(tg_id.y);
    if (h >= p.n_heads || m >= p.M) return;
    const int kv_h = h / (p.n_heads / p.n_kv_heads), seq_len = p.pos + m + 1;
    const float scale_log2e = (1.0f / 16.0f) * LOG2E;
    const int q_stride = p.n_heads * 256, q_base = m * q_stride + h * 256 + int(lane) * 8;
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

    threadgroup float sm_max[8], sm_sum[8];
    threadgroup float4 sm_o0[8][32], sm_o1[8][32];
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
        const float4 g0 = float4(*((const device half4*)(gate_buf + q_base)));
        const float4 g1 = float4(*((const device half4*)(gate_buf + q_base + 4)));
        *((device half4*)(attn_out + q_base))     = half4((go0 * inv) / (1.0f + exp(-g0)));
        *((device half4*)(attn_out + q_base + 4)) = half4((go1 * inv) / (1.0f + exp(-g1)));
    }
}

// ─────────────────────── 7. v13.1 High-Occupancy Low-Register 3D Contiguous-Expert MoE (4-Byte Safe!) ───────────────────────
template <int BITS>
inline void moe_router_shgate_impl(
    device const half*     x,
    device const uint32_t* w_r, device const ushort* s_r, device const ushort* b_r,
    device const uint32_t* w_g, device const ushort* s_g, device const ushort* b_g,
    device half* out_r, device half* out_g, constant QMVMultiParams& p,
    uint tg_x, uint sg, uint lane)
{
    const int M = p.M, K = p.K, N = p.N, gsh = p.gs_shift;
    const int row = int(tg_x) * 4 + int(sg);
    const ulong kg = ulong(K >> gsh);

    device const uint32_t* wp; device const ushort *sp, *bp; device half* op;
    int lr = 0, out_stride = N;
    if (row < N)       { wp = w_r; sp = s_r; bp = b_r; op = out_r; lr = row; out_stride = N; }
    else if (row == N) { wp = w_g; sp = s_g; bp = b_g; op = out_g; lr = 0;   out_stride = 1; }
    else return;

    const ulong so = ulong(lr) * kg;
    float acc[8] = {0,0,0,0,0,0,0,0};
    if (BITS == 8) {
        const ulong wo = ulong(lr) * ulong(K >> 2);
        for (int k0 = 0; k0 < K; k0 += 512) {
            const int gk = k0 + int(lane) * 16;
            if (gk >= K) break;
            const int wi = gk >> 2, g = gk >> gsh;
            const uint32_t w0 = wp[wo+wi], w1 = wp[wo+wi+1], w2 = wp[wo+wi+2], w3 = wp[wo+wi+3];
            const float s = load_sb_f(sp, so + g), b = load_sb_f(bp, so + g);
            for (int m = 0; m < M; ++m) {
                const device half4* xp = (const device half4*)(x + m * K + gk);
                acc[m] += dot_8bit_word(w0, s, b, xp[0]) + dot_8bit_word(w1, s, b, xp[1])
                        + dot_8bit_word(w2, s, b, xp[2]) + dot_8bit_word(w3, s, b, xp[3]);
            }
        }
    } else {
        const ulong wo = ulong(lr) * ulong(K >> 3);
        for (int k0 = 0; k0 < K; k0 += 512) {
            const int gk = k0 + int(lane) * 16;
            if (gk >= K) break;
            const int wi = gk >> 3, g = gk >> gsh;
            const uint32_t wvx = wp[wo+wi], wvy = wp[wo+wi+1];
            const half2 hs = half2(load_sb_h(sp, so + g)), hb = half2(load_sb_h(bp, so + g));
            for (int m = 0; m < M; ++m) {
                const device half4* xp = (const device half4*)(x + m * K + gk);
                acc[m] += dot_4bit_word(wvx, hs, hb, xp) + dot_4bit_word(wvy, hs, hb, xp + 2);
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        const float v = simd_sum(acc[m]);
        if (lane == 0) op[m * out_stride + lr] = half(v);
    }
}

kernel void moe_router_shgate_8b(
    device const half* x [[buffer(0)]],
    device const uint32_t* wr [[buffer(1)]], device const ushort* sr [[buffer(2)]], device const ushort* br [[buffer(3)]],
    device const uint32_t* wg [[buffer(4)]], device const ushort* sg_a [[buffer(5)]], device const ushort* bg_a [[buffer(6)]],
    device half* out_r [[buffer(7)]], device half* out_g [[buffer(8)]], constant QMVMultiParams& p [[buffer(9)]],
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{ moe_router_shgate_impl<8>(x, wr, sr, br, wg, sg_a, bg_a, out_r, out_g, p, tg_x, sg, lane); }

kernel void moe_router_shgate_4b(
    device const half* x [[buffer(0)]],
    device const uint32_t* wr [[buffer(1)]], device const ushort* sr [[buffer(2)]], device const ushort* br [[buffer(3)]],
    device const uint32_t* wg [[buffer(4)]], device const ushort* sg_a [[buffer(5)]], device const ushort* bg_a [[buffer(6)]],
    device half* out_r [[buffer(7)]], device half* out_g [[buffer(8)]], constant QMVMultiParams& p [[buffer(9)]],
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{ moe_router_shgate_impl<4>(x, wr, sr, br, wg, sg_a, bg_a, out_r, out_g, p, tg_x, sg, lane); }

// 7B. Register-Only 32-Lane Parallel SIMD Top-K across M tokens
kernel void moe_topk_and_shgate(
    device const half* router_logits [[buffer(0)]], device const half* sh_gate_logit [[buffer(1)]],
    device int* top_ids [[buffer(2)]], device float* top_w [[buffer(3)]],
    device float* out_sh_g [[buffer(4)]], constant TopKParams& p [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    const int m = int(tg_x);
    if (m >= p.M) return;
    const device half* r_row = router_logits + m * p.E;
    float v[8];
    float local_mx = -1e30f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = int(lane) + i * 32;
        const float val = (e < p.E) ? float(r_row[e]) : -1e30f;
        v[i] = val; local_mx = max(local_mx, val);
    }
    const float mx = simd_max(local_mx);
    float local_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = int(lane) + i * 32;
        const float ev = (e < p.E) ? exp(v[i] - mx) : 0.0f;
        v[i] = ev; local_sum += ev;
    }
    const float inv = 1.0f / max(simd_sum(local_sum), 1e-12f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= inv;

    float w_sum = 0.0f;
    for (int k = 0; k < p.top_k; ++k) {
        float lv = v[0]; int lslot = 0;
        #pragma unroll
        for (int i = 1; i < 8; ++i) if (v[i] > lv) { lv = v[i]; lslot = i; }
        const float gv = simd_max(lv);
        const int win_lane = simd_min((lv == gv) ? int(lane) : 32);
        const int win_e = simd_broadcast(int(lane) + lslot * 32, ushort(win_lane));
        if (int(lane) == win_lane) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) if (i == lslot) v[i] = -2.0f;
        }
        if (lane == 0) { top_ids[m * p.top_k + k] = win_e; top_w[m * p.top_k + k] = gv; w_sum += gv; }
    }
    if (lane == 0) {
        out_sh_g[m] = 1.0f / (1.0f + exp(-float(sh_gate_logit[m])));
        const float w_inv = 1.0f / max(w_sum, 1e-12f);
        for (int k = 0; k < p.top_k; ++k) top_w[m * p.top_k + k] *= w_inv;
    }
}

// 7C. High-Occupancy 3D Dual-Row Fused Gate+Up MoE SwiGLU: grid = ((N+7)/8, top_k, M), 4-Byte Safe!
template <int BITS>
inline void moe_swiglu_3d_impl(
    device const half* x, device const int* top_ids,
    device const uint32_t* wg, device const ushort* sg_a, device const ushort* bg_a,
    device const uint32_t* wu, device const ushort* su_a, device const ushort* bu_a,
    device half* out, constant MoEProjParams& p, uint3 tg_id, uint sg, uint lane)
{
    const int row0 = (int(tg_id.x) * 4 + int(sg)) * 2;
    const int k_i  = int(tg_id.y);
    const int m    = int(tg_id.z);
    if (row0 >= p.N || k_i >= p.top_k || m >= p.M) return;

    const int r0 = row0, r1 = min(row0 + 1, p.N - 1);
    const ulong e = ulong(top_ids[m * p.top_k + k_i]);
    const int K = p.K, gsh = p.gs_shift;
    const ulong kg = ulong(K >> gsh);
    const ulong so0 = e * p.stride_s + ulong(r0) * kg, so1 = e * p.stride_s + ulong(r1) * kg;
    const device half* xm = x + m * K;

    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;

    if (BITS == 4) {
        const ulong kw = ulong(K >> 3);
        const ulong wo0 = e * p.stride_w + ulong(r0) * kw, wo1 = e * p.stride_w + ulong(r1) * kw;
        for (int k0 = 0; k0 < K; k0 += 512) {
            const int gk = k0 + int(lane) * 16;
            if (gk >= K) break;
            const int wi = gk >> 3, g = gk >> gsh;
            const device half4* xp = (const device half4*)(xm + gk);
            const half2 hsg0 = half2(load_sb_h(sg_a, so0+g)), hbg0 = half2(load_sb_h(bg_a, so0+g));
            const half2 hsg1 = half2(load_sb_h(sg_a, so1+g)), hbg1 = half2(load_sb_h(bg_a, so1+g));
            const half2 hsu0 = half2(load_sb_h(su_a, so0+g)), hbu0 = half2(load_sb_h(bu_a, so0+g));
            const half2 hsu1 = half2(load_sb_h(su_a, so1+g)), hbu1 = half2(load_sb_h(bu_a, so1+g));
            ag0 += dot_4bit_word(wg[wo0+wi], hsg0, hbg0, xp) + dot_4bit_word(wg[wo0+wi+1], hsg0, hbg0, xp + 2);
            ag1 += dot_4bit_word(wg[wo1+wi], hsg1, hbg1, xp) + dot_4bit_word(wg[wo1+wi+1], hsg1, hbg1, xp + 2);
            au0 += dot_4bit_word(wu[wo0+wi], hsu0, hbu0, xp) + dot_4bit_word(wu[wo0+wi+1], hsu0, hbu0, xp + 2);
            au1 += dot_4bit_word(wu[wo1+wi], hsu1, hbu1, xp) + dot_4bit_word(wu[wo1+wi+1], hsu1, hbu1, xp + 2);
        }
    } else if (BITS == 3) {
        const ulong kw = ulong((K * 3) >> 5);
        const ulong wo0 = e * p.stride_w + ulong(r0) * kw, wo1 = e * p.stride_w + ulong(r1) * kw;
        for (int k0 = 0; k0 < K; k0 += 1024) {
            const int gk = k0 + int(lane) * 32;
            if (gk >= K) break;
            const int blk = (gk >> 5) * 3, g = gk >> gsh;
            const device half4* xp = (const device half4*)(xm + gk);
            ag0 += dot_3bit_block32(wg[wo0+blk], wg[wo0+blk+1], wg[wo0+blk+2], load_sb_f(sg_a, so0+g), load_sb_f(bg_a, so0+g), xp);
            ag1 += dot_3bit_block32(wg[wo1+blk], wg[wo1+blk+1], wg[wo1+blk+2], load_sb_f(sg_a, so1+g), load_sb_f(bg_a, so1+g), xp);
            au0 += dot_3bit_block32(wu[wo0+blk], wu[wo0+blk+1], wu[wo0+blk+2], load_sb_f(su_a, so0+g), load_sb_f(bu_a, so0+g), xp);
            au1 += dot_3bit_block32(wu[wo1+blk], wu[wo1+blk+1], wu[wo1+blk+2], load_sb_f(su_a, so1+g), load_sb_f(bu_a, so1+g), xp);
        }
    } else {
        const ulong kw = ulong(K >> 4);
        const ulong wo0 = e * p.stride_w + ulong(r0) * kw, wo1 = e * p.stride_w + ulong(r1) * kw;
        for (int k0 = 0; k0 < K; k0 += 512) {
            const int gk = k0 + int(lane) * 16;
            if (gk >= K) break;
            const int kwi = gk >> 4, g = gk >> gsh;
            const device half4* xp = (const device half4*)(xm + gk);
            ag0 += dot_2bit_word(wg[wo0+kwi], half2(load_sb_h(sg_a, so0+g)), half2(load_sb_h(bg_a, so0+g)), xp);
            ag1 += dot_2bit_word(wg[wo1+kwi], half2(load_sb_h(sg_a, so1+g)), half2(load_sb_h(bg_a, so1+g)), xp);
            au0 += dot_2bit_word(wu[wo0+kwi], half2(load_sb_h(su_a, so0+g)), half2(load_sb_h(bu_a, so0+g)), xp);
            au1 += dot_2bit_word(wu[wo1+kwi], half2(load_sb_h(su_a, so1+g)), half2(load_sb_h(bu_a, so1+g)), xp);
        }
    }

    const float gv0 = simd_sum(ag0), uv0 = simd_sum(au0);
    const float gv1 = simd_sum(ag1), uv1 = simd_sum(au1);
    const int o_base = (m * p.top_k + k_i) * p.N;
    if (lane == 0) {
        out[o_base + r0] = half((gv0 / (1.0f + exp(-gv0))) * uv0);
        if (row0 + 1 < p.N) out[o_base + r1] = half((gv1 / (1.0f + exp(-gv1))) * uv1);
    }
}

#define DECL_MOE_SW3D(NAME, BITS) \
kernel void NAME(device const half* x [[buffer(0)]], device const int* top_ids [[buffer(1)]], \
    device const uint32_t* wg [[buffer(2)]], device const ushort* sg_a [[buffer(3)]], device const ushort* bg_a [[buffer(4)]], \
    device const uint32_t* wu [[buffer(5)]], device const ushort* su_a [[buffer(6)]], device const ushort* bu_a [[buffer(7)]], \
    device half* out [[buffer(8)]], constant MoEProjParams& p [[buffer(9)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ moe_swiglu_3d_impl<BITS>(x, top_ids, wg, sg_a, bg_a, wu, su_a, bu_a, out, p, tg_id, sg, lane); }

DECL_MOE_SW3D(moe_swiglu_2b, 2)
DECL_MOE_SW3D(moe_swiglu_3b, 3)
DECL_MOE_SW3D(moe_swiglu_4b, 4)

// 7D. High-Occupancy 3D 4-Row Contiguous-Expert MoE Down: grid = ((N+15)/16, top_k, M), 4-Byte Safe!
template <int BITS>
inline void moe_down_3d_impl(
    device const half* moe_h, device const int* top_ids,
    device const uint32_t* wd, device const ushort* sd, device const ushort* bd,
    device half* moe_out, constant MoEProjParams& p, uint3 tg_id, uint sg, uint lane)
{
    const int row0 = (int(tg_id.x) * 4 + int(sg)) * 4;
    const int k_i  = int(tg_id.y);
    const int m    = int(tg_id.z);
    if (row0 >= p.N || k_i >= p.top_k || m >= p.M) return;

    const int r0 = row0, r1 = min(row0 + 1, p.N - 1), r2 = min(row0 + 2, p.N - 1), r3 = min(row0 + 3, p.N - 1);
    const ulong e = ulong(top_ids[m * p.top_k + k_i]);
    const int K = p.K, gsh = p.gs_shift;
    const ulong kg = ulong(K >> gsh);
    const ulong so0 = e * p.stride_s + ulong(r0) * kg, so1 = e * p.stride_s + ulong(r1) * kg;
    const ulong so2 = e * p.stride_s + ulong(r2) * kg, so3 = e * p.stride_s + ulong(r3) * kg;
    const device half* hk = moe_h + (m * p.top_k + k_i) * K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (BITS == 4) {
        const ulong kw = ulong(K >> 3);
        const ulong wo0 = e * p.stride_w + ulong(r0) * kw, wo1 = e * p.stride_w + ulong(r1) * kw;
        const ulong wo2 = e * p.stride_w + ulong(r2) * kw, wo3 = e * p.stride_w + ulong(r3) * kw;
        for (int k0 = 0; k0 < K; k0 += 512) {
            const int gk = k0 + int(lane) * 16;
            if (gk >= K) break;
            const int wi = gk >> 3, g = gk >> gsh;
            const half2 hs0 = half2(load_sb_h(sd, so0+g)), hb0 = half2(load_sb_h(bd, so0+g));
            const half2 hs1 = half2(load_sb_h(sd, so1+g)), hb1 = half2(load_sb_h(bd, so1+g));
            const half2 hs2 = half2(load_sb_h(sd, so2+g)), hb2 = half2(load_sb_h(bd, so2+g));
            const half2 hs3 = half2(load_sb_h(sd, so3+g)), hb3 = half2(load_sb_h(bd, so3+g));
            const device half4* xp = (const device half4*)(hk + gk);
            a0 += dot_4bit_word(wd[wo0+wi], hs0, hb0, xp) + dot_4bit_word(wd[wo0+wi+1], hs0, hb0, xp + 2);
            a1 += dot_4bit_word(wd[wo1+wi], hs1, hb1, xp) + dot_4bit_word(wd[wo1+wi+1], hs1, hb1, xp + 2);
            a2 += dot_4bit_word(wd[wo2+wi], hs2, hb2, xp) + dot_4bit_word(wd[wo2+wi+1], hs2, hb2, xp + 2);
            a3 += dot_4bit_word(wd[wo3+wi], hs3, hb3, xp) + dot_4bit_word(wd[wo3+wi+1], hs3, hb3, xp + 2);
        }
    } else if (BITS == 3) {
        const ulong kw = ulong((K * 3) >> 5);
        const ulong wo0 = e * p.stride_w + ulong(r0) * kw, wo1 = e * p.stride_w + ulong(r1) * kw;
        const ulong wo2 = e * p.stride_w + ulong(r2) * kw, wo3 = e * p.stride_w + ulong(r3) * kw;
        for (int k0 = 0; k0 < K; k0 += 1024) {
            const int gk = k0 + int(lane) * 32;
            if (gk >= K) break;
            const int blk = (gk >> 5) * 3, g = gk >> gsh;
            const device half4* xp = (const device half4*)(hk + gk);
            a0 += dot_3bit_block32(wd[wo0+blk], wd[wo0+blk+1], wd[wo0+blk+2], load_sb_f(sd, so0+g), load_sb_f(bd, so0+g), xp);
            a1 += dot_3bit_block32(wd[wo1+blk], wd[wo1+blk+1], wd[wo1+blk+2], load_sb_f(sd, so1+g), load_sb_f(bd, so1+g), xp);
            a2 += dot_3bit_block32(wd[wo2+blk], wd[wo2+blk+1], wd[wo2+blk+2], load_sb_f(sd, so2+g), load_sb_f(bd, so2+g), xp);
            a3 += dot_3bit_block32(wd[wo3+blk], wd[wo3+blk+1], wd[wo3+blk+2], load_sb_f(sd, so3+g), load_sb_f(bd, so3+g), xp);
        }
    } else {
        const ulong kw = ulong(K >> 4);
        const ulong wo0 = e * p.stride_w + ulong(r0) * kw, wo1 = e * p.stride_w + ulong(r1) * kw;
        const ulong wo2 = e * p.stride_w + ulong(r2) * kw, wo3 = e * p.stride_w + ulong(r3) * kw;
        for (int k0 = 0; k0 < K; k0 += 512) {
            const int gk = k0 + int(lane) * 16;
            if (gk >= K) break;
            const int kwi = gk >> 4, g = gk >> gsh;
            const device half4* xp = (const device half4*)(hk + gk);
            a0 += dot_2bit_word(wd[wo0+kwi], half2(load_sb_h(sd, so0+g)), half2(load_sb_h(bd, so0+g)), xp);
            a1 += dot_2bit_word(wd[wo1+kwi], half2(load_sb_h(sd, so1+g)), half2(load_sb_h(bd, so1+g)), xp);
            a2 += dot_2bit_word(wd[wo2+kwi], half2(load_sb_h(sd, so2+g)), half2(load_sb_h(bd, so2+g)), xp);
            a3 += dot_2bit_word(wd[wo3+kwi], half2(load_sb_h(sd, so3+g)), half2(load_sb_h(bd, so3+g)), xp);
        }
    }
    const float v0 = simd_sum(a0), v1 = simd_sum(a1), v2 = simd_sum(a2), v3 = simd_sum(a3);
    const int o_base = (m * p.top_k + k_i) * p.N;
    if (lane == 0) {
        moe_out[o_base + r0] = half(v0);
        if (row0 + 1 < p.N) moe_out[o_base + r1] = half(v1);
        if (row0 + 2 < p.N) moe_out[o_base + r2] = half(v2);
        if (row0 + 3 < p.N) moe_out[o_base + r3] = half(v3);
    }
}

#define DECL_MOE_DN3D(NAME, BITS) \
kernel void NAME(device const half* moe_h [[buffer(0)]], device const int* top_ids [[buffer(1)]], \
    device const uint32_t* wd [[buffer(2)]], device const ushort* sd [[buffer(3)]], device const ushort* bd [[buffer(4)]], \
    device half* moe_out [[buffer(5)]], constant MoEProjParams& p [[buffer(6)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ moe_down_3d_impl<BITS>(moe_h, top_ids, wd, sd, bd, moe_out, p, tg_id, sg, lane); }

DECL_MOE_DN3D(moe_down_2d_2b, 2)
DECL_MOE_DN3D(moe_down_2d_3b, 3)
DECL_MOE_DN3D(moe_down_2d_4b, 4)

// 7E. 2D Vectorized half4 MoE Weighted Combine + Shared Expert + Fused Residual
kernel void moe_combine_res(
    device const half4* moe_out [[buffer(0)]], device const float* top_w [[buffer(1)]],
    device const half4* sh_out [[buffer(2)]], device const float* sh_gate [[buffer(3)]],
    device half4* x_res [[buffer(4)]], constant TopKParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    const int d4 = int(gid.x), m = int(gid.y);
    if (d4 >= p.E || m >= p.M) return;
    float4 acc = sh_gate[m] * float4(sh_out[m * p.E + d4]);
    for (int k = 0; k < p.top_k; ++k) {
        acc = fma(float4(top_w[m * p.top_k + k]), float4(moe_out[(m * p.top_k + k) * p.E + d4]), acc);
    }
    x_res[m * p.E + d4] = half4(float4(x_res[m * p.E + d4]) + acc);
}

// ─────────────────────── 8. Repetition penalty PER BARIS + Argmax + Top-64 exact ───────────────────────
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
DECL_ATTN_SPLIT(attn_split_256, 256)
DECL_ATTN_MERGE(attn_merge_256_gated, 256, true)



// ─── 1.7.0.dev19: qmv 4-bit M=1 split-K (K panjang, mis. proyeksi down 9B/27B) ───
// TG 4 simdgroup = 2 pasang; tiap pasang menghitung 2 baris, simdgroup 0/1 masing-masing separuh K,
// lalu dijumlah lewat threadgroup memory. Unit kerja 2× lebih banyak → gelombang terakhir GPU lebih penuh.
// Urutan penjumlahan beda dari qmv_4b (simd_sum per separuh) → kebijakan B.
kernel void qmv_4b_sk(
    device const half* x [[buffer(0)]], device const uint32_t* w [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]],
    device half* out [[buffer(4)]], constant QMVParams& p [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[4][2];
    const int K = p.K, N = p.N, gsh = p.gs_shift;
    const int pair = int(sg) >> 1, half_k = int(sg) & 1;
    const int row0 = (int(tg_x) * 2 + pair) * 2;
    const int r0 = min(row0, N - 1), r1 = min(row0 + 1, N - 1);
    const ulong kw = ulong(K >> 3), kg = ulong(K >> gsh);
    const ulong wo0 = ulong(r0) * kw, wo1 = ulong(r1) * kw;
    const ulong so0 = ulong(r0) * kg, so1 = ulong(r1) * kg;
    const int nblk = (K + 511) / 512, kh = (nblk / 2) * 512;
    const int kbeg = half_k ? kh : 0, kend = half_k ? K : kh;

    float a0 = 0.0f, a1 = 0.0f;
    for (int k0 = kbeg; k0 < kend; k0 += 512) {
        const int gk = k0 + int(lane) * 16;
        if (gk >= K) break;
        const int wi = gk >> 3, g = gk >> gsh;
        const uint32_t w0a = w[wo0 + wi], w0b = w[wo0 + wi + 1];
        const uint32_t w1a = w[wo1 + wi], w1b = w[wo1 + wi + 1];
        const half2 hs0 = half2(load_sb_h(scales, so0 + g)), hb0 = half2(load_sb_h(biases, so0 + g));
        const half2 hs1 = half2(load_sb_h(scales, so1 + g)), hb1 = half2(load_sb_h(biases, so1 + g));
        const device half4* xp = (const device half4*)(x + gk);
        a0 += dot_4bit_word(w0a, hs0, hb0, xp) + dot_4bit_word(w0b, hs0, hb0, xp + 2);
        a1 += dot_4bit_word(w1a, hs1, hb1, xp) + dot_4bit_word(w1b, hs1, hb1, xp + 2);
    }
    const float v0 = simd_sum(a0), v1 = simd_sum(a1);
    if (lane == 0) { part[sg][0] = v0; part[sg][1] = v1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (half_k == 0 && lane == 0 && row0 < N) {
        const float s0 = part[sg][0] + part[sg + 1][0], s1 = part[sg][1] + part[sg + 1][1];
        if (ADD_RES_C) { out[r0] += half(s0); if (row0 + 1 < N) out[r1] += half(s1); }
        else           { out[r0]  = half(s0); if (row0 + 1 < N) out[r1]  = half(s1); }
    }
}


// ─── 1.7.2: qmv 4-bit M=1 "w16" (default sejak 1.7.2.dev2; env BIHABA_QMV_VAR=0 → kernel lama) ───
// Tiap lane membaca 16 byte bobot per baris per putaran (4 word = 32 nilai), langkah K 1024.
// R = baris per simdgroup. TG = 4 simdgroup → 4·R baris per TG. Syarat host: K%32==0, offset w 16-byte, gs>=32.
// Sweep 1.7.2.dev1 (M1 Max): R=2 lm_head 27B 2462→2218 us, down 183→166 us; R=4 lebih lambat (dibuang).
template <int R>
inline void qmv_4b_w16_impl(device const half* x, device const uint32_t* w, device const ushort* scales,
                            device const ushort* biases, device half* out, constant QMVParams& p,
                            uint tg_x, uint sg, uint lane) {
    const int K = p.K, N = p.N, gsh = p.gs_shift;
    const int row0 = (int(tg_x) * 4 + int(sg)) * R;
    if (row0 >= N) return;
    const ulong kw = ulong(K >> 3), kg = ulong(K >> gsh);
    int rr[R]; float acc[R];
    for (int r = 0; r < R; ++r) { rr[r] = min(row0 + r, N - 1); acc[r] = 0.0f; }
    for (int k0 = 0; k0 < K; k0 += 1024) {
        const int gk = k0 + int(lane) * 32;
        if (gk >= K) break;
        const int wi = gk >> 3, g = gk >> gsh;
        const device half4* xp = (const device half4*)(x + gk);
        for (int r = 0; r < R; ++r) {
            const ulong wo = ulong(rr[r]) * kw + ulong(wi);
            const uint4 wv = *((const device uint4*)(w + wo));
            const half2 hs = half2(load_sb_h(scales, ulong(rr[r]) * kg + ulong(g)));
            const half2 hb = half2(load_sb_h(biases, ulong(rr[r]) * kg + ulong(g)));
            acc[r] += dot_4bit_word(wv.x, hs, hb, xp) + dot_4bit_word(wv.y, hs, hb, xp + 2)
                    + dot_4bit_word(wv.z, hs, hb, xp + 4) + dot_4bit_word(wv.w, hs, hb, xp + 6);
        }
    }
    for (int r = 0; r < R; ++r) {
        const float v = simd_sum(acc[r]);
        if (lane == 0 && row0 + r < N) {
            if (ADD_RES_C) out[row0 + r] += half(v);
            else           out[row0 + r]  = half(v);
        }
    }
}
#define DECL_QMV_W16(NAME, R) \
kernel void NAME(device const half* x [[buffer(0)]], device const uint32_t* w [[buffer(1)]], \
    device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]], \
    device half* out [[buffer(4)]], constant QMVParams& p [[buffer(5)]], \
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ qmv_4b_w16_impl<R>(x, w, scales, biases, out, p, tg_x, sg, lane); }
DECL_QMV_W16(qmv_4b_w16r2, 2)

// ─── 1.8.4.dev4 (uji): qmv 4-bit w16 untuk M = 2..3 (verifikasi spekulatif) — bobot dibaca SEKALI untuk MM baris.
// §37: n2 33.7 ms ≈ 1.93 × n1 17.4 ms karena M = 2..3 memakai qmv_4b_m lama. Aritmetika per (baris bobot, baris input)
// sama persis dengan qmv_4b_w16_impl M = 1 (urutan dot_4bit_word, simd_sum) → tiap baris identik bit dengan decode M = 1.
// dev6: dequant sekali per word, dipakai MM baris. Ekspresi identik dengan dot_4bit_word → hasil identik bit.
struct Deq4w { half2 d[16]; };
inline void deq_4bit_uint4(const uint4 wv, const half2 hs, const half2 hb, thread Deq4w& o) {
    const half2 c1024 = half2(1024.0h);
    const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
    _Pragma("unroll") for (int j = 0; j < 4; ++j)
        _Pragma("unroll") for (int t = 0; t < 4; ++t)
            o.d[j * 4 + t] = fma(hs, as_type<half2>(((ws[j] >> (4 * t)) & 0x000F000Fu) | 0x64006400u) - c1024, hb);
}
inline float dot_deq_word(thread const Deq4w& q, const int j, const device half4* xp) {
    const half4 lo = xp[0], hi = xp[1];
    half2 acc = half2(lo.x, hi.x) * q.d[j * 4 + 0];
    acc = fma(half2(lo.y, hi.y), q.d[j * 4 + 1], acc);
    acc = fma(half2(lo.z, hi.z), q.d[j * 4 + 2], acc);
    acc = fma(half2(lo.w, hi.w), q.d[j * 4 + 3], acc);
    return float(acc.x) + float(acc.y);
}
inline float dot_deq_uint4(thread const Deq4w& q, const device half4* xp) {
    return dot_deq_word(q, 0, xp) + dot_deq_word(q, 1, xp + 2) + dot_deq_word(q, 2, xp + 4) + dot_deq_word(q, 3, xp + 6);
}

// dev7: x untuk MM baris dimuat SEKALI per iterasi ke register, dipakai R baris bobot (dev4–6 memuat ulang x per baris
// bobot → lalu lintas x 8× bobot di M=2). Aritmetika per (baris bobot, baris input) tetap = dot_4bit_word → identik bit.
inline float dot_deq_reg(thread const Deq4w& q, thread const half4* xv) {
    float s = 0.0f;
    _Pragma("unroll") for (int j = 0; j < 4; ++j) {
        const half4 lo = xv[2 * j], hi = xv[2 * j + 1];
        half2 acc = half2(lo.x, hi.x) * q.d[j * 4 + 0];
        acc = fma(half2(lo.y, hi.y), q.d[j * 4 + 1], acc);
        acc = fma(half2(lo.z, hi.z), q.d[j * 4 + 2], acc);
        acc = fma(half2(lo.w, hi.w), q.d[j * 4 + 3], acc);
        s = (j == 0) ? (float(acc.x) + float(acc.y)) : s + (float(acc.x) + float(acc.y));
    }
    return s;
}
template <int R, int MM>
inline void qmv_4b_w16m_impl(device const half* x, device const uint32_t* w, device const ushort* scales,
                             device const ushort* biases, device half* out, constant QMVMultiParams& p,
                             uint tg_x, uint sg, uint lane) {
    const int K = p.K, N = p.N, gsh = p.gs_shift;
    const int row0 = (int(tg_x) * 4 + int(sg)) * R;
    if (row0 >= N) return;
    const ulong kw = ulong(K >> 3), kg = ulong(K >> gsh);
    int rr[R]; float acc[R][MM];
    _Pragma("unroll") for (int r = 0; r < R; ++r) { rr[r] = min(row0 + r, N - 1); _Pragma("unroll") for (int m = 0; m < MM; ++m) acc[r][m] = 0.0f; }
    for (int k0 = 0; k0 < K; k0 += 1024) {
        const int gk = k0 + int(lane) * 32;
        if (gk >= K) break;
        const int wi = gk >> 3, g = gk >> gsh;
        half4 xv[MM][8];
        _Pragma("unroll") for (int m = 0; m < MM; ++m) {
            const device half4* xp = (const device half4*)(x + ulong(m) * ulong(K) + ulong(gk));
            _Pragma("unroll") for (int i = 0; i < 8; ++i) xv[m][i] = xp[i];
        }
        _Pragma("unroll") for (int r = 0; r < R; ++r) {
            const uint4 wv = *((const device uint4*)(w + ulong(rr[r]) * kw + ulong(wi)));
            const half2 hs = half2(load_sb_h(scales, ulong(rr[r]) * kg + ulong(g)));
            const half2 hb = half2(load_sb_h(biases, ulong(rr[r]) * kg + ulong(g)));
            Deq4w q; deq_4bit_uint4(wv, hs, hb, q);
            _Pragma("unroll") for (int m = 0; m < MM; ++m) acc[r][m] += dot_deq_reg(q, xv[m]);
        }
    }
    _Pragma("unroll") for (int r = 0; r < R; ++r) {
        _Pragma("unroll") for (int m = 0; m < MM; ++m) {
            const float v = simd_sum(acc[r][m]);
            if (lane == 0 && row0 + r < N) {
                device half* o = out + ulong(m) * ulong(N) + ulong(row0 + r);
                if (ADD_RES_C) *o += half(v);
                else           *o  = half(v);
            }
        }
    }
}
#define DECL_QMV_W16M(NAME, R, MM) \
kernel void NAME(device const half* x [[buffer(0)]], device const uint32_t* w [[buffer(1)]], \
    device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]], \
    device half* out [[buffer(4)]], constant QMVMultiParams& p [[buffer(5)]], \
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ qmv_4b_w16m_impl<R, MM>(x, w, scales, biases, out, p, tg_x, sg, lane); }
DECL_QMV_W16M(qmv_4b_w16m2, 2, 2)
DECL_QMV_W16M(qmv_4b_w16m3, 2, 3)
DECL_QMV_W16M(qmv_4b_w16m2_r4, 4, 2)
DECL_QMV_W16M(qmv_4b_w16m3_r4, 4, 3)

// SwiGLU dense 4-bit w16 untuk M = 2..3: per baris sama persis dengan dense_swiglu_4b_m1w (identik bit per baris input).
template <int R, int MM>
inline void dense_swiglu_4b_w16m_impl(device const half* x,
    device const uint32_t* wg, device const ushort* sg_a, device const ushort* bg_a,
    device const uint32_t* wu, device const ushort* su_a, device const ushort* bu_a,
    device half* out, constant QMVMultiParams& p, uint tg_x, uint sg, uint lane)
{
    const int K = p.K, N = p.N, gsh = p.gs_shift;
    const int row0 = (int(tg_x) * 4 + int(sg)) * R;
    if (row0 >= N) return;
    const ulong kw = ulong(K >> 3), kg = ulong(K >> gsh);
    int rr[R]; float ag[R][MM], au[R][MM];
    _Pragma("unroll") for (int r = 0; r < R; ++r) { rr[r] = min(row0 + r, N - 1); _Pragma("unroll") for (int m = 0; m < MM; ++m) { ag[r][m] = 0.0f; au[r][m] = 0.0f; } }
    for (int k0 = 0; k0 < K; k0 += 1024) {
        const int gk = k0 + int(lane) * 32;
        if (gk >= K) break;
        const int wi = gk >> 3, g = gk >> gsh;
        half4 xv[MM][8];
        _Pragma("unroll") for (int m = 0; m < MM; ++m) {
            const device half4* xp = (const device half4*)(x + ulong(m) * ulong(K) + ulong(gk));
            _Pragma("unroll") for (int i = 0; i < 8; ++i) xv[m][i] = xp[i];
        }
        _Pragma("unroll") for (int r = 0; r < R; ++r) {
            const ulong wo = ulong(rr[r]) * kw + ulong(wi), so = ulong(rr[r]) * kg + ulong(g);
            const uint4 gv = *((const device uint4*)(wg + wo));
            const uint4 uv = *((const device uint4*)(wu + wo));
            Deq4w qg, qu;
            deq_4bit_uint4(gv, half2(load_sb_h(sg_a, so)), half2(load_sb_h(bg_a, so)), qg);
            deq_4bit_uint4(uv, half2(load_sb_h(su_a, so)), half2(load_sb_h(bu_a, so)), qu);
            _Pragma("unroll") for (int m = 0; m < MM; ++m) { ag[r][m] += dot_deq_reg(qg, xv[m]); au[r][m] += dot_deq_reg(qu, xv[m]); }
        }
    }
    _Pragma("unroll") for (int r = 0; r < R; ++r)
        _Pragma("unroll") for (int m = 0; m < MM; ++m) {
            const float gsum = simd_sum(ag[r][m]), usum = simd_sum(au[r][m]);
            if (lane == 0 && row0 + r < N) out[ulong(m) * ulong(N) + ulong(row0 + r)] = half((gsum / (1.0f + exp(-gsum))) * usum);
        }
}
#define DECL_SW_W16M(NAME, R, MM) \
kernel void NAME(device const half* x [[buffer(0)]], \
    device const uint32_t* wg [[buffer(1)]], device const ushort* sg_a [[buffer(2)]], device const ushort* bg_a [[buffer(3)]], \
    device const uint32_t* wu [[buffer(4)]], device const ushort* su_a [[buffer(5)]], device const ushort* bu_a [[buffer(6)]], \
    device half* out [[buffer(7)]], constant QMVMultiParams& p [[buffer(8)]], \
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ dense_swiglu_4b_w16m_impl<R, MM>(x, wg, sg_a, bg_a, wu, su_a, bu_a, out, p, tg_x, sg, lane); }
DECL_SW_W16M(dense_swiglu_4b_w16m2, 1, 2)
DECL_SW_W16M(dense_swiglu_4b_w16m3, 1, 3)
DECL_SW_W16M(dense_swiglu_4b_w16m2_r2, 2, 2)
DECL_SW_W16M(dense_swiglu_4b_w16m3_r2, 2, 3)

// dev8: varian SwiGLU tanpa hoist x (bentuk dev6, terukur tercepat: FFN M=2 15.6 ms vs hoist R=1 16.0 / R=2 18.7)
template <int MM>
inline void dense_swiglu_4b_w16m_nx_impl(device const half* x,
    device const uint32_t* wg, device const ushort* sg_a, device const ushort* bg_a,
    device const uint32_t* wu, device const ushort* su_a, device const ushort* bu_a,
    device half* out, constant QMVMultiParams& p, uint tg_x, uint sg, uint lane)
{
    const int K = p.K, N = p.N, gsh = p.gs_shift;
    const int row = int(tg_x) * 4 + int(sg);
    if (row >= N) return;
    const ulong kw = ulong(K >> 3), wo = ulong(row) * kw, kg = ulong(K >> gsh), so = ulong(row) * kg;
    float ag[MM], au[MM];
    _Pragma("unroll") for (int m = 0; m < MM; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }
    for (int k0 = 0; k0 < K; k0 += 1024) {
        const int gk = k0 + int(lane) * 32;
        if (gk >= K) break;
        const int wi = gk >> 3, g = gk >> gsh;
        const uint4 gv = *((const device uint4*)(wg + wo + wi));
        const uint4 uv = *((const device uint4*)(wu + wo + wi));
        Deq4w qg, qu;
        deq_4bit_uint4(gv, half2(load_sb_h(sg_a, so + g)), half2(load_sb_h(bg_a, so + g)), qg);
        deq_4bit_uint4(uv, half2(load_sb_h(su_a, so + g)), half2(load_sb_h(bu_a, so + g)), qu);
        _Pragma("unroll") for (int m = 0; m < MM; ++m) {
            const device half4* xp = (const device half4*)(x + ulong(m) * ulong(K) + ulong(gk));
            ag[m] += dot_deq_uint4(qg, xp);
            au[m] += dot_deq_uint4(qu, xp);
        }
    }
    _Pragma("unroll") for (int m = 0; m < MM; ++m) {
        const float gsum = simd_sum(ag[m]), usum = simd_sum(au[m]);
        if (lane == 0) out[ulong(m) * ulong(N) + ulong(row)] = half((gsum / (1.0f + exp(-gsum))) * usum);
    }
}
#define DECL_SW_W16M_NX(NAME, MM) \
kernel void NAME(device const half* x [[buffer(0)]], \
    device const uint32_t* wg [[buffer(1)]], device const ushort* sg_a [[buffer(2)]], device const ushort* bg_a [[buffer(3)]], \
    device const uint32_t* wu [[buffer(4)]], device const ushort* su_a [[buffer(5)]], device const ushort* bu_a [[buffer(6)]], \
    device half* out [[buffer(7)]], constant QMVMultiParams& p [[buffer(8)]], \
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ dense_swiglu_4b_w16m_nx_impl<MM>(x, wg, sg_a, bg_a, wu, su_a, bu_a, out, p, tg_x, sg, lane); }
DECL_SW_W16M_NX(dense_swiglu_4b_w16m2_nx, 2)
DECL_SW_W16M_NX(dense_swiglu_4b_w16m3_nx, 3)

// ─── 1.7.2.dev2: proyeksi fusi M=1 versi w16 (opt-in BIHABA_W16_FUSED=1, kebijakan B) ───
// Sama dengan versi m1 lama, hanya lebar baca per lane 16 byte (uint4) dan langkah K 1024.
inline void dual_row_w16(device const half* x, device const uint32_t* wp, device const ushort* sp, device const ushort* bp,
                         int r0, int r1, int K, int gsh, uint lane, thread float& a0, thread float& a1) {
    const ulong kw = ulong(K >> 3), kg = ulong(K >> gsh);
    const ulong wo0 = ulong(r0) * kw, wo1 = ulong(r1) * kw, so0 = ulong(r0) * kg, so1 = ulong(r1) * kg;
    for (int k0 = 0; k0 < K; k0 += 1024) {
        const int gk = k0 + int(lane) * 32;
        if (gk >= K) break;
        const int wi = gk >> 3, g = gk >> gsh;
        const uint4 w0 = *((const device uint4*)(wp + wo0 + wi));
        const uint4 w1 = *((const device uint4*)(wp + wo1 + wi));
        const half2 hs0 = half2(load_sb_h(sp, so0 + g)), hb0 = half2(load_sb_h(bp, so0 + g));
        const half2 hs1 = half2(load_sb_h(sp, so1 + g)), hb1 = half2(load_sb_h(bp, so1 + g));
        const device half4* xp = (const device half4*)(x + gk);
        a0 += dot_4bit_word(w0.x, hs0, hb0, xp) + dot_4bit_word(w0.y, hs0, hb0, xp + 2)
            + dot_4bit_word(w0.z, hs0, hb0, xp + 4) + dot_4bit_word(w0.w, hs0, hb0, xp + 6);
        a1 += dot_4bit_word(w1.x, hs1, hb1, xp) + dot_4bit_word(w1.y, hs1, hb1, xp + 2)
            + dot_4bit_word(w1.z, hs1, hb1, xp + 4) + dot_4bit_word(w1.w, hs1, hb1, xp + 6);
    }
}

kernel void dense_swiglu_4b_m1w(device const half* x [[buffer(0)]],
    device const uint32_t* wg [[buffer(1)]], device const ushort* sg_a [[buffer(2)]], device const ushort* bg_a [[buffer(3)]],
    device const uint32_t* wu [[buffer(4)]], device const ushort* su_a [[buffer(5)]], device const ushort* bu_a [[buffer(6)]],
    device half* out [[buffer(7)]], constant QMVMultiParams& p [[buffer(8)]],
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int K = p.K, N = p.N, gsh = p.gs_shift;
    const int row = int(tg_x) * 4 + int(sg);
    if (row >= N) return;
    const ulong kw = ulong(K >> 3), wo = ulong(row) * kw, kg = ulong(K >> gsh), so = ulong(row) * kg;
    float ag0 = 0.0f, au0 = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 1024) {
        const int gk = k0 + int(lane) * 32;
        if (gk >= K) break;
        const int wi = gk >> 3, g = gk >> gsh;
        const uint4 gv = *((const device uint4*)(wg + wo + wi));
        const uint4 uv = *((const device uint4*)(wu + wo + wi));
        const half2 hsg = half2(load_sb_h(sg_a, so + g)), hbg = half2(load_sb_h(bg_a, so + g));
        const half2 hsu = half2(load_sb_h(su_a, so + g)), hbu = half2(load_sb_h(bu_a, so + g));
        const device half4* xp = (const device half4*)(x + gk);
        ag0 += dot_4bit_word(gv.x, hsg, hbg, xp) + dot_4bit_word(gv.y, hsg, hbg, xp + 2)
             + dot_4bit_word(gv.z, hsg, hbg, xp + 4) + dot_4bit_word(gv.w, hsg, hbg, xp + 6);
        au0 += dot_4bit_word(uv.x, hsu, hbu, xp) + dot_4bit_word(uv.y, hsu, hbu, xp + 2)
             + dot_4bit_word(uv.z, hsu, hbu, xp + 4) + dot_4bit_word(uv.w, hsu, hbu, xp + 6);
    }
    const float gsum = simd_sum(ag0), usum = simd_sum(au0);
    if (lane == 0) out[row] = half((gsum / (1.0f + exp(-gsum))) * usum);
}

kernel void deltanet_in_proj_4b_m1w(
    device const half*     x      [[buffer(0)]],
    device const uint32_t* w_qkv  [[buffer(1)]],  device const ushort* s_qkv [[buffer(2)]],  device const ushort* b_qkv [[buffer(3)]],
    device const uint32_t* w_z    [[buffer(4)]],  device const ushort* s_z   [[buffer(5)]],  device const ushort* b_z   [[buffer(6)]],
    device const uint32_t* w_a    [[buffer(7)]],  device const ushort* s_a   [[buffer(8)]],  device const ushort* b_a   [[buffer(9)]],
    device const uint32_t* w_b    [[buffer(10)]], device const ushort* s_b   [[buffer(11)]], device const ushort* b_b   [[buffer(12)]],
    device half* o_qkv [[buffer(13)]], device half* o_z [[buffer(14)]], device half* o_a [[buffer(15)]], device half* o_b [[buffer(16)]],
    constant DeltaNetInParams& p  [[buffer(17)]],
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int g_row = (int(tg_x) * 4 + int(sg)) * 2;
    const int c0 = p.n_qkv, c1 = c0 + p.n_z, c2 = c1 + p.n_a, c3 = c2 + p.n_b;
    if (g_row >= c3) return;
    device const uint32_t* wp; device const ushort *sp, *bp; device half* op;
    int lr0, stride;
    if (g_row < c0)      { wp = w_qkv; sp = s_qkv; bp = b_qkv; op = o_qkv; lr0 = g_row;      stride = p.n_qkv; }
    else if (g_row < c1) { wp = w_z;   sp = s_z;   bp = b_z;   op = o_z;   lr0 = g_row - c0; stride = p.n_z;   }
    else if (g_row < c2) { wp = w_a;   sp = s_a;   bp = b_a;   op = o_a;   lr0 = g_row - c1; stride = p.n_a;   }
    else                 { wp = w_b;   sp = s_b;   bp = b_b;   op = o_b;   lr0 = g_row - c2; stride = p.n_b;   }
    const int r0 = lr0, r1 = min(lr0 + 1, stride - 1);
    float a0 = 0.0f, a1 = 0.0f;
    dual_row_w16(x, wp, sp, bp, r0, r1, p.K, p.gs_shift, lane, a0, a1);
    const float v0 = simd_sum(a0), v1 = simd_sum(a1);
    if (lane == 0) { op[r0] = half(v0); if (lr0 + 1 < stride) op[r1] = half(v1); }
}

kernel void q35_qkv_proj_4b_m1w(
    device const half*     x   [[buffer(0)]],
    device const uint32_t* w_q [[buffer(1)]], device const ushort* s_q [[buffer(2)]], device const ushort* b_q [[buffer(3)]],
    device const uint32_t* w_k [[buffer(4)]], device const ushort* s_k [[buffer(5)]], device const ushort* b_k [[buffer(6)]],
    device const uint32_t* w_v [[buffer(7)]], device const ushort* s_v [[buffer(8)]], device const ushort* b_v [[buffer(9)]],
    device half* o_q [[buffer(10)]], device half* o_k [[buffer(11)]], device half* o_v [[buffer(12)]],
    constant FullQKVParams& p [[buffer(13)]],
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int g_row = (int(tg_x) * 4 + int(sg)) * 2;
    const int c0 = p.n_q, c1 = c0 + p.n_k, c2 = c1 + p.n_v;
    if (g_row >= c2) return;
    device const uint32_t* wp; device const ushort *sp, *bp; device half* op;
    int lr0, stride;
    if (g_row < c0)      { wp = w_q; sp = s_q; bp = b_q; op = o_q; lr0 = g_row;      stride = p.n_q; }
    else if (g_row < c1) { wp = w_k; sp = s_k; bp = b_k; op = o_k; lr0 = g_row - c0; stride = p.n_k; }
    else                 { wp = w_v; sp = s_v; bp = b_v; op = o_v; lr0 = g_row - c1; stride = p.n_v; }
    const int r0 = lr0, r1 = min(lr0 + 1, stride - 1);
    float a0 = 0.0f, a1 = 0.0f;
    dual_row_w16(x, wp, sp, bp, r0, r1, p.K, p.gs_shift, lane, a0, a1);
    const float v0 = simd_sum(a0), v1 = simd_sum(a1);
    if (lane == 0) { op[r0] = half(v0); if (lr0 + 1 < stride) op[r1] = half(v1); }
}

// ═════════════ 1.7.0.dev10: expert MoE berkelompok (prefill, 4-bit, bit-identik) ═════════════
// moe_group: 1 threadgroup. Hitung jumlah pasangan per expert, offset (prefix), dan daftar pasangan per expert
// berurutan menurut id pasangan (deterministik, tanpa ketergantungan urutan atomik).
kernel void moe_group(
    device const int* top_ids [[buffer(0)]], device int* g_cnt [[buffer(1)]], device int* g_off [[buffer(2)]],
    device int* g_pairs [[buffer(3)]], constant TopKParams& p [[buffer(4)]], device int* g_tiles [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]], uint ntg [[threads_per_threadgroup]])
{
    // 1.7.1.dev3: juga menulis tabel ubin 16 token per expert: g_tiles[0] = jumlah, g_tiles[1+i] = (expert << 16) | t0
    // 1.7.0.dev11: satu thread per expert memindai semua pasangan berurutan (P ≤ MAX_P·16) → deterministik,
    // tanpa salinan id di threadgroup memory (muat untuk chunk 512 × top-k 16).
    threadgroup int cnt[512];
    const int P = p.M * p.top_k, E = p.E;
    for (int ex = int(tid); ex < E; ex += int(ntg)) {
        int c = 0;
        for (int i = 0; i < P; ++i) c += (top_ids[i] == ex) ? 1 : 0;
        cnt[ex] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int s = 0;
        int nt = 0;
        for (int ex = 0; ex < E; ++ex) {
            const int c = cnt[ex]; g_off[ex] = s; g_cnt[ex] = c; cnt[ex] = s; s += c;
            for (int t0 = 0; t0 < c; t0 += 16) g_tiles[1 + nt++] = (ex << 16) | t0;
        }
        g_tiles[0] = nt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int ex = int(tid); ex < E; ex += int(ntg)) {
        int w = cnt[ex];
        for (int i = 0; i < P; ++i) if (top_ids[i] == ex) g_pairs[w++] = i;
    }
}

// 1.8.2.dev20: sama dengan moe_group, tabel ubin per 32 token (untuk moe_swiglu_t32 / moe_down_t32)
kernel void moe_group32(
    device const int* top_ids [[buffer(0)]], device int* g_cnt [[buffer(1)]], device int* g_off [[buffer(2)]],
    device int* g_pairs [[buffer(3)]], constant TopKParams& p [[buffer(4)]], device int* g_tiles [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]], uint ntg [[threads_per_threadgroup]])
{
    // 1.7.1.dev3: juga menulis tabel ubin 16 token per expert: g_tiles[0] = jumlah, g_tiles[1+i] = (expert << 16) | t0
    // 1.7.0.dev11: satu thread per expert memindai semua pasangan berurutan (P ≤ MAX_P·16) → deterministik,
    // tanpa salinan id di threadgroup memory (muat untuk chunk 512 × top-k 16).
    threadgroup int cnt[512];
    const int P = p.M * p.top_k, E = p.E;
    for (int ex = int(tid); ex < E; ex += int(ntg)) {
        int c = 0;
        for (int i = 0; i < P; ++i) c += (top_ids[i] == ex) ? 1 : 0;
        cnt[ex] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int s = 0;
        int nt = 0;
        for (int ex = 0; ex < E; ++ex) {
            const int c = cnt[ex]; g_off[ex] = s; g_cnt[ex] = c; cnt[ex] = s; s += c;
            for (int t0 = 0; t0 < c; t0 += 32) g_tiles[1 + nt++] = (ex << 16) | t0;
        }
        g_tiles[0] = nt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int ex = int(tid); ex < E; ex += int(ntg)) {
        int w = cnt[ex];
        for (int i = 0; i < P; ++i) if (top_ids[i] == ex) g_pairs[w++] = i;
    }
}

// Gate+Up berkelompok: grid = ((N+7)/8, E). Baris sama dengan moe_swiglu_3d_impl (2 baris/simdgroup),
// token diproses per ubin 4: bobot & skala dibaca sekali per langkah K untuk 4 token.
kernel void moe_swiglu_g4(
    device const half* x [[buffer(0)]], device const int* g_cnt [[buffer(1)]], device const int* g_off [[buffer(2)]],
    device const int* g_pairs [[buffer(3)]],
    device const uint32_t* wg [[buffer(4)]], device const ushort* sg_a [[buffer(5)]], device const ushort* bg_a [[buffer(6)]],
    device const uint32_t* wu [[buffer(7)]], device const ushort* su_a [[buffer(8)]], device const ushort* bu_a [[buffer(9)]],
    device half* out [[buffer(10)]], constant MoEProjParams& p [[buffer(11)]],
    uint3 tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int row0 = (int(tg_id.x) * 4 + int(sg)) * 2;
    const int ei = int(tg_id.y);
    if (row0 >= p.N) return;
    const int c = g_cnt[ei];
    if (c == 0 || (p.small > 0 && c > p.small)) return;   // hibrida: expert ramai diurus ubin MMA
    const int base = g_off[ei];
    const int r0 = row0, r1 = min(row0 + 1, p.N - 1);
    const ulong e = ulong(ei);
    const int K = p.K, gsh = p.gs_shift;
    const ulong kg = ulong(K >> gsh);
    const ulong so0 = e * p.stride_s + ulong(r0) * kg, so1 = e * p.stride_s + ulong(r1) * kg;
    const ulong kw = ulong(K >> 3);
    const ulong wo0 = e * p.stride_w + ulong(r0) * kw, wo1 = e * p.stride_w + ulong(r1) * kw;

    for (int t0 = 0; t0 < c; t0 += 4) {
        int pr[4];
        const device half* xm[4];
        for (int t = 0; t < 4; ++t) {
            pr[t] = g_pairs[base + min(t0 + t, c - 1)];
            xm[t] = x + (pr[t] / p.top_k) * K;
        }
        float ag0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, ag1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float au0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, au1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k0 = 0; k0 < K; k0 += 512) {
            const int gk = k0 + int(lane) * 16;
            if (gk >= K) break;
            const int wi = gk >> 3, g = gk >> gsh;
            const half2 hsg0 = half2(load_sb_h(sg_a, so0+g)), hbg0 = half2(load_sb_h(bg_a, so0+g));
            const half2 hsg1 = half2(load_sb_h(sg_a, so1+g)), hbg1 = half2(load_sb_h(bg_a, so1+g));
            const half2 hsu0 = half2(load_sb_h(su_a, so0+g)), hbu0 = half2(load_sb_h(bu_a, so0+g));
            const half2 hsu1 = half2(load_sb_h(su_a, so1+g)), hbu1 = half2(load_sb_h(bu_a, so1+g));
            const uint32_t g0a = wg[wo0+wi], g0b = wg[wo0+wi+1], g1a = wg[wo1+wi], g1b = wg[wo1+wi+1];
            const uint32_t u0a = wu[wo0+wi], u0b = wu[wo0+wi+1], u1a = wu[wo1+wi], u1b = wu[wo1+wi+1];
            for (int t = 0; t < 4; ++t) {
                const device half4* xp = (const device half4*)(xm[t] + gk);
                ag0[t] += dot_4bit_word(g0a, hsg0, hbg0, xp) + dot_4bit_word(g0b, hsg0, hbg0, xp + 2);
                ag1[t] += dot_4bit_word(g1a, hsg1, hbg1, xp) + dot_4bit_word(g1b, hsg1, hbg1, xp + 2);
                au0[t] += dot_4bit_word(u0a, hsu0, hbu0, xp) + dot_4bit_word(u0b, hsu0, hbu0, xp + 2);
                au1[t] += dot_4bit_word(u1a, hsu1, hbu1, xp) + dot_4bit_word(u1b, hsu1, hbu1, xp + 2);
            }
        }
        for (int t = 0; t < 4; ++t) {
            if (t0 + t >= c) break;                     // seragam dalam simdgroup
            const float gv0 = simd_sum(ag0[t]), uv0 = simd_sum(au0[t]);
            const float gv1 = simd_sum(ag1[t]), uv1 = simd_sum(au1[t]);
            const int o_base = pr[t] * p.N;
            if (lane == 0) {
                out[o_base + r0] = half((gv0 / (1.0f + exp(-gv0))) * uv0);
                if (row0 + 1 < p.N) out[o_base + r1] = half((gv1 / (1.0f + exp(-gv1))) * uv1);
            }
        }
    }
}

// Down berkelompok: grid = ((N+15)/16, E). Baris sama dengan moe_down_3d_impl (4 baris/simdgroup), ubin 4 token.
kernel void moe_down_g4(
    device const half* moe_h [[buffer(0)]], device const int* g_cnt [[buffer(1)]], device const int* g_off [[buffer(2)]],
    device const int* g_pairs [[buffer(3)]],
    device const uint32_t* wd [[buffer(4)]], device const ushort* sd [[buffer(5)]], device const ushort* bd [[buffer(6)]],
    device half* moe_out [[buffer(7)]], constant MoEProjParams& p [[buffer(8)]],
    uint3 tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int row0 = (int(tg_id.x) * 4 + int(sg)) * 4;
    const int ei = int(tg_id.y);
    if (row0 >= p.N) return;
    const int c = g_cnt[ei];
    if (c == 0 || (p.small > 0 && c > p.small)) return;   // hibrida: expert ramai diurus ubin MMA
    const int base = g_off[ei];
    const int r0 = row0, r1 = min(row0 + 1, p.N - 1), r2 = min(row0 + 2, p.N - 1), r3 = min(row0 + 3, p.N - 1);
    const ulong e = ulong(ei);
    const int K = p.K, gsh = p.gs_shift;
    const ulong kg = ulong(K >> gsh);
    const ulong so0 = e * p.stride_s + ulong(r0) * kg, so1 = e * p.stride_s + ulong(r1) * kg;
    const ulong so2 = e * p.stride_s + ulong(r2) * kg, so3 = e * p.stride_s + ulong(r3) * kg;
    const ulong kw = ulong(K >> 3);
    const ulong wo0 = e * p.stride_w + ulong(r0) * kw, wo1 = e * p.stride_w + ulong(r1) * kw;
    const ulong wo2 = e * p.stride_w + ulong(r2) * kw, wo3 = e * p.stride_w + ulong(r3) * kw;

    for (int t0 = 0; t0 < c; t0 += 4) {
        int pr[4];
        const device half* hk[4];
        for (int t = 0; t < 4; ++t) {
            pr[t] = g_pairs[base + min(t0 + t, c - 1)];
            hk[t] = moe_h + pr[t] * K;
        }
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a2[4] = {0.0f, 0.0f, 0.0f, 0.0f}, a3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k0 = 0; k0 < K; k0 += 512) {
            const int gk = k0 + int(lane) * 16;
            if (gk >= K) break;
            const int wi = gk >> 3, g = gk >> gsh;
            const half2 hs0 = half2(load_sb_h(sd, so0+g)), hb0 = half2(load_sb_h(bd, so0+g));
            const half2 hs1 = half2(load_sb_h(sd, so1+g)), hb1 = half2(load_sb_h(bd, so1+g));
            const half2 hs2 = half2(load_sb_h(sd, so2+g)), hb2 = half2(load_sb_h(bd, so2+g));
            const half2 hs3 = half2(load_sb_h(sd, so3+g)), hb3 = half2(load_sb_h(bd, so3+g));
            const uint32_t w0a = wd[wo0+wi], w0b = wd[wo0+wi+1], w1a = wd[wo1+wi], w1b = wd[wo1+wi+1];
            const uint32_t w2a = wd[wo2+wi], w2b = wd[wo2+wi+1], w3a = wd[wo3+wi], w3b = wd[wo3+wi+1];
            for (int t = 0; t < 4; ++t) {
                const device half4* xp = (const device half4*)(hk[t] + gk);
                a0[t] += dot_4bit_word(w0a, hs0, hb0, xp) + dot_4bit_word(w0b, hs0, hb0, xp + 2);
                a1[t] += dot_4bit_word(w1a, hs1, hb1, xp) + dot_4bit_word(w1b, hs1, hb1, xp + 2);
                a2[t] += dot_4bit_word(w2a, hs2, hb2, xp) + dot_4bit_word(w2b, hs2, hb2, xp + 2);
                a3[t] += dot_4bit_word(w3a, hs3, hb3, xp) + dot_4bit_word(w3b, hs3, hb3, xp + 2);
            }
        }
        for (int t = 0; t < 4; ++t) {
            if (t0 + t >= c) break;
            const float v0 = simd_sum(a0[t]), v1 = simd_sum(a1[t]), v2 = simd_sum(a2[t]), v3 = simd_sum(a3[t]);
            const int o_base = pr[t] * p.N;
            if (lane == 0) {
                moe_out[o_base + r0] = half(v0);
                if (row0 + 1 < p.N) moe_out[o_base + r1] = half(v1);
                if (row0 + 2 < p.N) moe_out[o_base + r2] = half(v2);
                if (row0 + 3 < p.N) moe_out[o_base + r3] = half(v3);
            }
        }
    }
}




// ═════════════ 1.7.1.dev3: expert MoE MMA ubin 16 token × 32 fitur (pola gather_qmm MLX), kebijakan B ═════════════
// Grid (N/32, jumlah ubin maks); TG 64 thread = 2 simdgroup, tiap simdgroup 16 fitur × 16 token (4 akumulator 8×8).
// BK = 32: per langkah K, X (16×32, di-gather dari slot pasangan) dan W (32×32, didekuantisasi) masuk threadgroup memory.
[[max_total_threads_per_threadgroup(64)]]
kernel void moe_swiglu_t16(
    device const half* x [[buffer(0)]], device const int* g_cnt [[buffer(1)]], device const int* g_off [[buffer(2)]],
    device const int* g_pairs [[buffer(3)]], device const int* g_tiles [[buffer(4)]],
    device const uint32_t* wg [[buffer(5)]], device const ushort* sg_a [[buffer(6)]], device const ushort* bg_a [[buffer(7)]],
    device const uint32_t* wu [[buffer(8)]], device const ushort* su_a [[buffer(9)]], device const ushort* bu_a [[buffer(10)]],
    device half* out [[buffer(11)]], constant MoEProjParams& p [[buffer(12)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    constexpr int XS = 40, WS = 40;
    threadgroup half Xs[16 * XS], Wg[32 * WS], Wu[32 * WS];
    threadgroup float Cg[2 * 4 * 64], Cu[2 * 4 * 64];
    const int ti = int(tgp.y);
    if (ti >= g_tiles[0]) return;
    const int packed = g_tiles[1 + ti];
    const int ei = packed >> 16, t0 = packed & 0xFFFF;
    if (g_cnt[ei] <= p.small) return;   // hibrida: expert sepi diurus moe_*_g4 (serentak)
    const int Mt = min(16, g_cnt[ei] - t0);
    device const int* pairs = g_pairs + g_off[ei] + t0;
    const int K = p.K, N = p.N, gsh = p.gs_shift, KG = K >> gsh;
    const int row_base = int(tgp.x) * 32;
    if (row_base >= N) return;

    const int xr = int(tid) >> 2, xc = (int(tid) & 3) * 8;
    const bool xok = xr < Mt;
    const device half* xrow = x + (xok ? (pairs[xr] / p.top_k) : 0) * K;
    threadgroup half* xd = Xs + xr * XS + xc;

    const int wl = int(tid) >> 1, wc = (int(tid) & 1) * 16;
    const int wr = min(row_base + wl, N - 1);
    const ulong e = ulong(ei);
    device const uint32_t* wge = wg + e * p.stride_w + ulong(wr) * ulong(K >> 3);
    device const uint32_t* wue = wu + e * p.stride_w + ulong(wr) * ulong(K >> 3);
    device const ushort* sge = sg_a + e * p.stride_s + ulong(wr) * ulong(KG);
    device const ushort* bge = bg_a + e * p.stride_s + ulong(wr) * ulong(KG);
    device const ushort* sue = su_a + e * p.stride_s + ulong(wr) * ulong(KG);
    device const ushort* bue = bu_a + e * p.stride_s + ulong(wr) * ulong(KG);
    threadgroup half* wgd = Wg + wl * WS + wc;
    threadgroup half* wud = Wu + wl * WS + wc;

    simdgroup_float8x8 g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), g01 = g00, g10 = g00, g11 = g00;
    simdgroup_float8x8 u00 = g00, u01 = g00, u10 = g00, u11 = g00;
    const threadgroup half* bg0 = Wg + (int(sg) * 16) * WS;
    const threadgroup half* bg1 = Wg + (int(sg) * 16 + 8) * WS;
    const threadgroup half* bu0 = Wu + (int(sg) * 16) * WS;
    const threadgroup half* bu1 = Wu + (int(sg) * 16 + 8) * WS;

    for (int k0 = 0; k0 < K; k0 += 32) {
        *((threadgroup half4*)xd)       = xok ? *((const device half4*)(xrow + k0 + xc))     : half4(0.0h);
        *((threadgroup half4*)(xd + 4)) = xok ? *((const device half4*)(xrow + k0 + xc + 4)) : half4(0.0h);
        const int wi = (k0 + wc) >> 3, g = (k0 + wc) >> gsh;
        const half2 hsg = half2(load_sb_h(sge, ulong(g))), hbg = half2(load_sb_h(bge, ulong(g)));
        const half2 hsu = half2(load_sb_h(sue, ulong(g))), hbu = half2(load_sb_h(bue, ulong(g)));
        dequant_4bit_to_tg(wge[wi], hsg, hbg, wgd); dequant_4bit_to_tg(wge[wi + 1], hsg, hbg, wgd + 8);
        dequant_4bit_to_tg(wue[wi], hsu, hbu, wud); dequant_4bit_to_tg(wue[wi + 1], hsu, hbu, wud + 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, Xs + kk, XS);
            simdgroup_load(a1, Xs + 8 * XS + kk, XS);
            simdgroup_load(b0, bg0 + kk, WS, ulong2(0, 0), true);
            simdgroup_load(b1, bg1 + kk, WS, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(g00, a0, b0, g00); simdgroup_multiply_accumulate(g01, a0, b1, g01);
            simdgroup_multiply_accumulate(g10, a1, b0, g10); simdgroup_multiply_accumulate(g11, a1, b1, g11);
            simdgroup_load(b0, bu0 + kk, WS, ulong2(0, 0), true);
            simdgroup_load(b1, bu1 + kk, WS, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(u00, a0, b0, u00); simdgroup_multiply_accumulate(u01, a0, b1, u01);
            simdgroup_multiply_accumulate(u10, a1, b0, u10); simdgroup_multiply_accumulate(u11, a1, b1, u11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* gb = Cg + int(sg) * 256;
    threadgroup float* ub = Cu + int(sg) * 256;
    simdgroup_store(g00, gb, 8); simdgroup_store(g01, gb + 64, 8); simdgroup_store(g10, gb + 128, 8); simdgroup_store(g11, gb + 192, 8);
    simdgroup_store(u00, ub, 8); simdgroup_store(u01, ub + 64, 8); simdgroup_store(u10, ub + 128, 8); simdgroup_store(u11, ub + 192, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int q = 0; q < 8; ++q) {
        const int idx = int(lane) * 8 + q, tt = idx >> 6, e8 = idx & 63;
        const int mi = (tt >> 1) * 8 + (e8 >> 3);
        const int col = row_base + int(sg) * 16 + (tt & 1) * 8 + (e8 & 7);
        if (mi < Mt && col < N) {
            const float gv = gb[idx];
            out[pairs[mi] * N + col] = half((gv / (1.0f + exp(-gv))) * ub[idx]);
        }
    }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void moe_down_t16(
    device const half* moe_h [[buffer(0)]], device const int* g_cnt [[buffer(1)]], device const int* g_off [[buffer(2)]],
    device const int* g_pairs [[buffer(3)]], device const int* g_tiles [[buffer(4)]],
    device const uint32_t* wd [[buffer(5)]], device const ushort* sd [[buffer(6)]], device const ushort* bd [[buffer(7)]],
    device half* moe_out [[buffer(8)]], constant MoEProjParams& p [[buffer(9)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    constexpr int XS = 40, WS = 40;
    threadgroup half Xs[16 * XS], Wd[32 * WS];
    threadgroup float Cs[2 * 4 * 64];
    const int ti = int(tgp.y);
    if (ti >= g_tiles[0]) return;
    const int packed = g_tiles[1 + ti];
    const int ei = packed >> 16, t0 = packed & 0xFFFF;
    if (g_cnt[ei] <= p.small) return;   // hibrida: expert sepi diurus moe_*_g4 (serentak)
    const int Mt = min(16, g_cnt[ei] - t0);
    device const int* pairs = g_pairs + g_off[ei] + t0;
    const int K = p.K, N = p.N, gsh = p.gs_shift, KG = K >> gsh;
    const int row_base = int(tgp.x) * 32;
    if (row_base >= N) return;

    const int xr = int(tid) >> 2, xc = (int(tid) & 3) * 8;
    const bool xok = xr < Mt;
    const device half* xrow = moe_h + (xok ? pairs[xr] : 0) * K;
    threadgroup half* xd = Xs + xr * XS + xc;

    const int wl = int(tid) >> 1, wc = (int(tid) & 1) * 16;
    const int wr = min(row_base + wl, N - 1);
    const ulong e = ulong(ei);
    device const uint32_t* wde = wd + e * p.stride_w + ulong(wr) * ulong(K >> 3);
    device const ushort* sde = sd + e * p.stride_s + ulong(wr) * ulong(KG);
    device const ushort* bde = bd + e * p.stride_s + ulong(wr) * ulong(KG);
    threadgroup half* wdd = Wd + wl * WS + wc;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), c01 = c00, c10 = c00, c11 = c00;
    const threadgroup half* b0p = Wd + (int(sg) * 16) * WS;
    const threadgroup half* b1p = Wd + (int(sg) * 16 + 8) * WS;
    for (int k0 = 0; k0 < K; k0 += 32) {
        *((threadgroup half4*)xd)       = xok ? *((const device half4*)(xrow + k0 + xc))     : half4(0.0h);
        *((threadgroup half4*)(xd + 4)) = xok ? *((const device half4*)(xrow + k0 + xc + 4)) : half4(0.0h);
        const int wi = (k0 + wc) >> 3, g = (k0 + wc) >> gsh;
        const half2 hs = half2(load_sb_h(sde, ulong(g))), hb = half2(load_sb_h(bde, ulong(g)));
        dequant_4bit_to_tg(wde[wi], hs, hb, wdd); dequant_4bit_to_tg(wde[wi + 1], hs, hb, wdd + 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, Xs + kk, XS);
            simdgroup_load(a1, Xs + 8 * XS + kk, XS);
            simdgroup_load(b0, b0p + kk, WS, ulong2(0, 0), true);
            simdgroup_load(b1, b1p + kk, WS, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00); simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10); simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* cb = Cs + int(sg) * 256;
    simdgroup_store(c00, cb, 8); simdgroup_store(c01, cb + 64, 8); simdgroup_store(c10, cb + 128, 8); simdgroup_store(c11, cb + 192, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int q = 0; q < 8; ++q) {
        const int idx = int(lane) * 8 + q, tt = idx >> 6, e8 = idx & 63;
        const int mi = (tt >> 1) * 8 + (e8 >> 3);
        const int col = row_base + int(sg) * 16 + (tt & 1) * 8 + (e8 & 7);
        if (mi < Mt && col < N) moe_out[pairs[mi] * N + col] = half(cb[idx]);
    }
}

// ─── 1.8.2.dev20 (uji): ubin expert 32 token (moe_swiglu_t32 / moe_down_t32), BIHABA_MOE_T32=1.
// Chunk 2048 × top-8 / 256 expert ≈ 64 token per expert → t16 men-dequant bobot yang sama ±4× per chunk. t32: 4 sg
// (2 paruh token × 2 paruh baris, tiap sg 16 × 16 seperti t16), 128 thread, bobot di-dequant sekali per 32 token.
// Urutan akumulasi per elemen sama (k naik per 8) → identik bit dengan t16. Tabel ubin dari moe_group32.
[[max_total_threads_per_threadgroup(128)]]
kernel void moe_swiglu_t32(
    device const half* x [[buffer(0)]], device const int* g_cnt [[buffer(1)]], device const int* g_off [[buffer(2)]],
    device const int* g_pairs [[buffer(3)]], device const int* g_tiles [[buffer(4)]],
    device const uint32_t* wg [[buffer(5)]], device const ushort* sg_a [[buffer(6)]], device const ushort* bg_a [[buffer(7)]],
    device const uint32_t* wu [[buffer(8)]], device const ushort* su_a [[buffer(9)]], device const ushort* bu_a [[buffer(10)]],
    device half* out [[buffer(11)]], constant MoEProjParams& p [[buffer(12)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    constexpr int XS = 40, WS = 40;
    threadgroup half Xs[32 * XS], Wg[32 * WS], Wu[32 * WS];
    threadgroup float Cg[4 * 4 * 64], Cu[4 * 4 * 64];
    const int ti = int(tgp.y);
    if (ti >= g_tiles[0]) return;
    const int packed = g_tiles[1 + ti];
    const int ei = packed >> 16, t0 = packed & 0xFFFF;
    const int Mt = min(32, g_cnt[ei] - t0);
    device const int* pairs = g_pairs + g_off[ei] + t0;
    const int K = p.K, N = p.N, gsh = p.gs_shift, KG = K >> gsh;
    const int row_base = int(tgp.x) * 32;
    if (row_base >= N) return;

    const int xr = int(tid) >> 2, xc = (int(tid) & 3) * 8;
    const bool xok = xr < Mt;
    const device half* xrow = x + (xok ? (pairs[xr] / p.top_k) : 0) * K;
    threadgroup half* xd = Xs + xr * XS + xc;

    const int wl = int(tid) >> 2, wc = (int(tid) & 3) * 8;
    const int wr = min(row_base + wl, N - 1);
    const ulong e = ulong(ei);
    device const uint32_t* wge = wg + e * p.stride_w + ulong(wr) * ulong(K >> 3);
    device const uint32_t* wue = wu + e * p.stride_w + ulong(wr) * ulong(K >> 3);
    device const ushort* sge = sg_a + e * p.stride_s + ulong(wr) * ulong(KG);
    device const ushort* bge = bg_a + e * p.stride_s + ulong(wr) * ulong(KG);
    device const ushort* sue = su_a + e * p.stride_s + ulong(wr) * ulong(KG);
    device const ushort* bue = bu_a + e * p.stride_s + ulong(wr) * ulong(KG);
    threadgroup half* wgd = Wg + wl * WS + wc;
    threadgroup half* wud = Wu + wl * WS + wc;

    simdgroup_float8x8 g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), g01 = g00, g10 = g00, g11 = g00;
    simdgroup_float8x8 u00 = g00, u01 = g00, u10 = g00, u11 = g00;
    const int sm = int(sg) >> 1, sn = int(sg) & 1;     // 2 paruh token × 2 paruh baris (tiap sg 16 × 16, seperti t16)
    const threadgroup half* bg0 = Wg + (sn * 16) * WS;
    const threadgroup half* bg1 = Wg + (sn * 16 + 8) * WS;
    const threadgroup half* bu0 = Wu + (sn * 16) * WS;
    const threadgroup half* bu1 = Wu + (sn * 16 + 8) * WS;
    const threadgroup half* xa = Xs + (sm * 16) * XS;

    for (int k0 = 0; k0 < K; k0 += 32) {
        *((threadgroup half4*)xd)       = xok ? *((const device half4*)(xrow + k0 + xc))     : half4(0.0h);
        *((threadgroup half4*)(xd + 4)) = xok ? *((const device half4*)(xrow + k0 + xc + 4)) : half4(0.0h);
        const int wi = (k0 + wc) >> 3, g = (k0 + wc) >> gsh;
        const half2 hsg = half2(load_sb_h(sge, ulong(g))), hbg = half2(load_sb_h(bge, ulong(g)));
        const half2 hsu = half2(load_sb_h(sue, ulong(g))), hbu = half2(load_sb_h(bue, ulong(g)));
        dequant_4bit_to_tg(wge[wi], hsg, hbg, wgd);
        dequant_4bit_to_tg(wue[wi], hsu, hbu, wud);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, xa + kk, XS);
            simdgroup_load(a1, xa + 8 * XS + kk, XS);
            simdgroup_load(b0, bg0 + kk, WS, ulong2(0, 0), true);
            simdgroup_load(b1, bg1 + kk, WS, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(g00, a0, b0, g00); simdgroup_multiply_accumulate(g01, a0, b1, g01);
            simdgroup_multiply_accumulate(g10, a1, b0, g10); simdgroup_multiply_accumulate(g11, a1, b1, g11);
            simdgroup_load(b0, bu0 + kk, WS, ulong2(0, 0), true);
            simdgroup_load(b1, bu1 + kk, WS, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(u00, a0, b0, u00); simdgroup_multiply_accumulate(u01, a0, b1, u01);
            simdgroup_multiply_accumulate(u10, a1, b0, u10); simdgroup_multiply_accumulate(u11, a1, b1, u11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* gb = Cg + int(sg) * 256;
    threadgroup float* ub = Cu + int(sg) * 256;
    simdgroup_store(g00, gb, 8); simdgroup_store(g01, gb + 64, 8); simdgroup_store(g10, gb + 128, 8); simdgroup_store(g11, gb + 192, 8);
    simdgroup_store(u00, ub, 8); simdgroup_store(u01, ub + 64, 8); simdgroup_store(u10, ub + 128, 8); simdgroup_store(u11, ub + 192, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int q = 0; q < 8; ++q) {
        const int idx = int(lane) * 8 + q, tt = idx >> 6, e8 = idx & 63;
        const int mi = sm * 16 + (tt >> 1) * 8 + (e8 >> 3);
        const int col = row_base + sn * 16 + (tt & 1) * 8 + (e8 & 7);
        if (mi < Mt && col < N) {
            const float gv = gb[idx];
            out[pairs[mi] * N + col] = half((gv / (1.0f + exp(-gv))) * ub[idx]);
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void moe_down_t32(
    device const half* moe_h [[buffer(0)]], device const int* g_cnt [[buffer(1)]], device const int* g_off [[buffer(2)]],
    device const int* g_pairs [[buffer(3)]], device const int* g_tiles [[buffer(4)]],
    device const uint32_t* wd [[buffer(5)]], device const ushort* sd [[buffer(6)]], device const ushort* bd [[buffer(7)]],
    device half* moe_out [[buffer(8)]], constant MoEProjParams& p [[buffer(9)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    constexpr int XS = 40, WS = 40;
    threadgroup half Xs[32 * XS], Wd[32 * WS];
    threadgroup float Cs[4 * 4 * 64];
    const int ti = int(tgp.y);
    if (ti >= g_tiles[0]) return;
    const int packed = g_tiles[1 + ti];
    const int ei = packed >> 16, t0 = packed & 0xFFFF;
    const int Mt = min(32, g_cnt[ei] - t0);
    device const int* pairs = g_pairs + g_off[ei] + t0;
    const int K = p.K, N = p.N, gsh = p.gs_shift, KG = K >> gsh;
    const int row_base = int(tgp.x) * 32;
    if (row_base >= N) return;

    const int xr = int(tid) >> 2, xc = (int(tid) & 3) * 8;
    const bool xok = xr < Mt;
    const device half* xrow = moe_h + (xok ? pairs[xr] : 0) * K;
    threadgroup half* xd = Xs + xr * XS + xc;

    const int wl = int(tid) >> 2, wc = (int(tid) & 3) * 8;
    const int wr = min(row_base + wl, N - 1);
    const ulong e = ulong(ei);
    device const uint32_t* wde = wd + e * p.stride_w + ulong(wr) * ulong(K >> 3);
    device const ushort* sde = sd + e * p.stride_s + ulong(wr) * ulong(KG);
    device const ushort* bde = bd + e * p.stride_s + ulong(wr) * ulong(KG);
    threadgroup half* wdd = Wd + wl * WS + wc;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), c01 = c00, c10 = c00, c11 = c00;
    const int sm = int(sg) >> 1, sn = int(sg) & 1;     // 2 paruh token × 2 paruh baris (tiap sg 16 × 16, seperti t16)
    const threadgroup half* b0p = Wd + (sn * 16) * WS;
    const threadgroup half* b1p = Wd + (sn * 16 + 8) * WS;
    const threadgroup half* xa = Xs + (sm * 16) * XS;
    for (int k0 = 0; k0 < K; k0 += 32) {
        *((threadgroup half4*)xd)       = xok ? *((const device half4*)(xrow + k0 + xc))     : half4(0.0h);
        *((threadgroup half4*)(xd + 4)) = xok ? *((const device half4*)(xrow + k0 + xc + 4)) : half4(0.0h);
        const int wi = (k0 + wc) >> 3, g = (k0 + wc) >> gsh;
        const half2 hs = half2(load_sb_h(sde, ulong(g))), hb = half2(load_sb_h(bde, ulong(g)));
        dequant_4bit_to_tg(wde[wi], hs, hb, wdd);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, xa + kk, XS);
            simdgroup_load(a1, xa + 8 * XS + kk, XS);
            simdgroup_load(b0, b0p + kk, WS, ulong2(0, 0), true);
            simdgroup_load(b1, b1p + kk, WS, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00); simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10); simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* cb = Cs + int(sg) * 256;
    simdgroup_store(c00, cb, 8); simdgroup_store(c01, cb + 64, 8); simdgroup_store(c10, cb + 128, 8); simdgroup_store(c11, cb + 192, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int q = 0; q < 8; ++q) {
        const int idx = int(lane) * 8 + q, tt = idx >> 6, e8 = idx & 63;
        const int mi = sm * 16 + (tt >> 1) * 8 + (e8 >> 3);
        const int col = row_base + sn * 16 + (tt & 1) * 8 + (e8 & 7);
        if (mi < Mt && col < N) moe_out[pairs[mi] * N + col] = half(cb[idx]);
    }
}

// Fase 0: kernel kosong untuk mengukur biaya dispatch/barrier murni (dipakai hanya oleh bench_overhead)
kernel void null_kernel() {}

// ─── 1.8.1.dev2: attention PREFILL ber-ubin (flash kausal, MMA), head_dim 256, gate sigmoid seperti gqa_attention_256_gated.
// TG = 32 posisi query × 1 head; 8 simdgroup = 4 kelompok query (8 baris) × 2 paruh dimensi (128). Per blok 32 kunci:
//   K → threadgroup; tiap sg menghitung S parsial atas 128 dimensinya; S parsial ditukar lewat threadgroup dan dijumlah
//   (a + b == b + a → kedua paruh memegang S yang sama persis); V → buffer yang sama; softmax daring di register
//   (tata letak fragmen seperti vis_flash_r); O paruh dimensi sendiri = α·O + P·V. Blok di atas posisi terakhir dilewati,
//   kunci > posisi query dimasker; baris K/V di luar jangkauan diisi nol. Threadgroup 25 KB.
// Tidak bit-identik dengan gqa_attention_256_gated (urutan penjumlahan) → kebijakan B. Pilih: BIHABA_PF_FLASH=1.
constant constexpr int PF_LD = 264;   // 256 + 8 half
// 1.8.1.dev5: PRE = prefetch register — V blok ini dimuat selama MMA Q·Kᵀ, K blok berikutnya selama softmax + P·V
// (satu set 8 half4 per thread, bergantian K/V). Matematika sama → identik bit dengan PRE = false.
inline void pf_fetch(device const half* src, int k0, int kend, int tid, thread half4* r) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = tid + j * 256, rr = c >> 5, kc = (c & 31) << 3, t = k0 + rr;
        if (t < kend) { const device half4* s = (const device half4*)(src + ulong(t) * 256UL + ulong(kc)); r[2 * j] = s[0]; r[2 * j + 1] = s[1]; }
        else { r[2 * j] = half4(0.0h); r[2 * j + 1] = half4(0.0h); }
    }
}
inline void pf_put(threadgroup half* dst, int tid, thread const half4* r) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = tid + j * 256;
        threadgroup half4* d = (threadgroup half4*)(dst + (c >> 5) * PF_LD + ((c & 31) << 3));
        d[0] = r[2 * j]; d[1] = r[2 * j + 1];
    }
}

template <bool PRE>
[[kernel, max_total_threads_per_threadgroup(256)]]
void attn_pf_flash256_t(
    device const half* q_buf [[buffer(0)]], device const half* gate_buf [[buffer(1)]],
    device const half* k_cache [[buffer(2)]], device const half* v_cache [[buffer(3)]],
    device half* attn_out [[buffer(4)]], constant GQA256Params& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half KVs[32 * PF_LD];
    threadgroup float Sx[8 * 256];
    const int h = int(tgp.y), m0 = int(tgp.x) * 32;
    const int qg = int(sg) >> 1, dh = int(sg) & 1;
    const int kv_h = h / (p.n_heads / p.n_kv_heads);
    const int q_stride = p.n_heads * 256;
    const ulong kv_base = ulong(kv_h) * ulong(p.max_seq) * 256UL;
    const int mlast = min(m0 + 31, p.M - 1);
    const int kend = p.pos + mlast + 1;            // kunci 0 .. kend-1 relevan untuk TG ini
    const float scale_log2e = (1.0f / 16.0f) * LOG2E;
    const int qd = int(lane) / 4;
    const int fm = (qd & 4) + ((int(lane) / 2) % 4), fn = (qd & 2) * 2 + (int(lane) % 2) * 2;
    const int mrow = m0 + qg * 8 + fm;              // baris chunk milik lane (statistik softmax)
    const int qpos = p.pos + mrow;

    // Q paruh dimensi sendiri: 8 baris × 128 (16 fragmen). Baris ≥ M dibaca dari buffer MAX_P (hasil dibuang).
    simdgroup_half8x8 qf[16];
    simdgroup_float8x8 of[16];
    const device half* qsrc = q_buf + ulong(m0 + qg * 8) * ulong(q_stride) + ulong(h * 256 + dh * 128);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        simdgroup_load(qf[i], qsrc + i * 8, ulong(q_stride));
        of[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup float* smine = Sx + int(sg) * 256;
    threadgroup float* sother = Sx + (int(sg) ^ 1) * 256;
    float m_r = -1e30f, l_r = 0.0f;
    half4 rg[8];
    if (PRE) pf_fetch(k_cache + kv_base, 0, kend, int(tid), rg);
    for (int k0 = 0; k0 < kend; k0 += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);          // PV blok sebelumnya selesai membaca KVs
        if (PRE) pf_put(KVs, int(tid), rg);
        else for (int c = int(tid); c < 32 * 32; c += 256) {      // 32 baris × 32 potongan 8 half
            const int r = c >> 5, kc = (c & 31) << 3, t = k0 + r;
            threadgroup half4* d = (threadgroup half4*)(KVs + r * PF_LD + kc);
            if (t < kend) {
                const device half4* s = (const device half4*)(k_cache + kv_base + ulong(t) * 256UL + ulong(kc));
                d[0] = s[0]; d[1] = s[1];
            } else { d[0] = half4(0.0h); d[1] = half4(0.0h); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (PRE) pf_fetch(v_cache + kv_base, k0, kend, int(tid), rg);   // V blok ini: muatan berjalan selama MMA Q·Kᵀ
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), s1 = s0, s2 = s0, s3 = s0;
        const threadgroup half* kb = KVs + dh * 128;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            simdgroup_half8x8 kf;
            simdgroup_load(kf, kb + i * 8,              PF_LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s0, qf[i], kf, s0);
            simdgroup_load(kf, kb + 8 * PF_LD + i * 8,  PF_LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s1, qf[i], kf, s1);
            simdgroup_load(kf, kb + 16 * PF_LD + i * 8, PF_LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s2, qf[i], kf, s2);
            simdgroup_load(kf, kb + 24 * PF_LD + i * 8, PF_LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s3, qf[i], kf, s3);
        }
        simdgroup_store(s0, smine, 32); simdgroup_store(s1, smine + 8, 32);
        simdgroup_store(s2, smine + 16, 32); simdgroup_store(s3, smine + 24, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);          // S parsial terlihat; semua selesai membaca K
        if (PRE) {
            pf_put(KVs, int(tid), rg);
            if (k0 + 32 < kend) pf_fetch(k_cache + kv_base, k0 + 32, kend, int(tid), rg);   // K blok berikutnya
        }
        else for (int c = int(tid); c < 32 * 32; c += 256) {      // V ke buffer yang sama
            const int r = c >> 5, kc = (c & 31) << 3, t = k0 + r;
            threadgroup half4* d = (threadgroup half4*)(KVs + r * PF_LD + kc);
            if (t < kend) {
                const device half4* s = (const device half4*)(v_cache + kv_base + ulong(t) * 256UL + ulong(kc));
                d[0] = s[0]; d[1] = s[1];
            } else { d[0] = half4(0.0h); d[1] = half4(0.0h); }
        }
        // S penuh = parsial sendiri + parsial paruh lain (dibaca dengan tata letak fragmen yang sama)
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
        const threadgroup half* vb = KVs + dh * 128;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            of[i].thread_elements()[0] *= alpha;
            of[i].thread_elements()[1] *= alpha;
            simdgroup_half8x8 vf;
            simdgroup_load(vf, vb + i * 8,              PF_LD); simdgroup_multiply_accumulate(of[i], p0, vf, of[i]);
            simdgroup_load(vf, vb + 8 * PF_LD + i * 8,  PF_LD); simdgroup_multiply_accumulate(of[i], p1, vf, of[i]);
            simdgroup_load(vf, vb + 16 * PF_LD + i * 8, PF_LD); simdgroup_multiply_accumulate(of[i], p2, vf, of[i]);
            simdgroup_load(vf, vb + 24 * PF_LD + i * 8, PF_LD); simdgroup_multiply_accumulate(of[i], p3, vf, of[i]);
        }
    }
    if (mrow >= p.M) return;
    const float inv = 1.0f / max(l_r, 1e-12f);
    const ulong ob = ulong(mrow) * ulong(q_stride) + ulong(h * 256 + dh * 128 + fn);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            const ulong o = ob + ulong(i * 8 + q);
            const float g = float(gate_buf[o]);
            attn_out[o] = half((of[i].thread_elements()[q] * inv) / (1.0f + exp(-g)));
        }
    }
}
template [[host_name("attn_pf_flash256")]]    [[kernel]] decltype(attn_pf_flash256_t<false>) attn_pf_flash256_t<false>;
template [[host_name("attn_pf_flash256_pf")]] [[kernel]] decltype(attn_pf_flash256_t<true>)  attn_pf_flash256_t<true>;

// ─── 1.8.2.dev7 (uji): attn_pf_flash256_q4 — dimensi head dibagi EMPAT (4 × 64), bukan dua (2 × 128).
// Ukur (§33.2): kernel hd 128 transformer ±4.3 TF, attn_pf_flash256 (hd 256) ±1.3 TF — strukturnya sama, tetapi tiap
// simdgroup hd 256 memegang 16 fragmen Q + 16 akumulator O (register/okupansi). Di sini tiap simdgroup 8 + 8 (seperti
// hd 128). TG = 16 posisi × 1 head; 8 simdgroup = 2 kelompok query × 4 perempat dimensi. S parsial keempat perempat
// dijumlah dengan urutan TETAP ((p0 + p1) + (p2 + p3)) → identik di keempat sg. Prefetch register seperti _pf.
// Threadgroup: K/V 32 × 264 half (16.9 KB) + S parsial 8 KB. Pilih: BIHABA_PF_Q4=1.
[[max_total_threads_per_threadgroup(256)]]
kernel void attn_pf_flash256_q4(
    device const half* q_buf [[buffer(0)]], device const half* gate_buf [[buffer(1)]],
    device const half* k_cache [[buffer(2)]], device const half* v_cache [[buffer(3)]],
    device half* attn_out [[buffer(4)]], constant GQA256Params& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half KVs[32 * PF_LD];
    threadgroup float Sx[8 * 256];
    const int h = int(tgp.y), m0 = int(tgp.x) * 16;
    const int qg = int(sg) >> 2, dq = int(sg) & 3;
    const int kv_h = h / (p.n_heads / p.n_kv_heads);
    const int q_stride = p.n_heads * 256;
    const ulong kv_base = ulong(kv_h) * ulong(p.max_seq) * 256UL;
    const int mlast = min(m0 + 15, p.M - 1);
    const int kend = p.pos + mlast + 1;
    const float scale_log2e = (1.0f / 16.0f) * LOG2E;
    const int qd = int(lane) / 4;
    const int fm = (qd & 4) + ((int(lane) / 2) % 4), fn = (qd & 2) * 2 + (int(lane) % 2) * 2;
    const int mrow = m0 + qg * 8 + fm;
    const int qpos = p.pos + mrow;

    simdgroup_half8x8 qf[8];
    simdgroup_float8x8 of[8];
    const device half* qsrc = q_buf + ulong(m0 + qg * 8) * ulong(q_stride) + ulong(h * 256 + dq * 64);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        simdgroup_load(qf[i], qsrc + i * 8, ulong(q_stride));
        of[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup float* smine = Sx + int(sg) * 256;
    threadgroup float* sgrp = Sx + (qg * 4) * 256;               // 4 parsial kelompok query ini, urutan perempat 0..3
    float m_r = -1e30f, l_r = 0.0f;
    half4 rg[8];
    pf_fetch(k_cache + kv_base, 0, kend, int(tid), rg);
    for (int k0 = 0; k0 < kend; k0 += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pf_put(KVs, int(tid), rg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pf_fetch(v_cache + kv_base, k0, kend, int(tid), rg);
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), s1 = s0, s2 = s0, s3 = s0;
        const threadgroup half* kb = KVs + dq * 64;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            simdgroup_half8x8 kf;
            simdgroup_load(kf, kb + i * 8,              PF_LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s0, qf[i], kf, s0);
            simdgroup_load(kf, kb + 8 * PF_LD + i * 8,  PF_LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s1, qf[i], kf, s1);
            simdgroup_load(kf, kb + 16 * PF_LD + i * 8, PF_LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s2, qf[i], kf, s2);
            simdgroup_load(kf, kb + 24 * PF_LD + i * 8, PF_LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s3, qf[i], kf, s3);
        }
        simdgroup_store(s0, smine, 32); simdgroup_store(s1, smine + 8, 32);
        simdgroup_store(s2, smine + 16, 32); simdgroup_store(s3, smine + 24, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);          // S parsial terlihat; semua selesai membaca K
        pf_put(KVs, int(tid), rg);                                // V ke buffer yang sama
        if (k0 + 32 < kend) pf_fetch(k_cache + kv_base, k0 + 32, kend, int(tid), rg);
        float x[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {                             // ((p0 + p1) + (p2 + p3)), urutan sama di keempat sg
            simdgroup_float8x8 a, b, c, d;
            simdgroup_load(a, sgrp + j * 8, 32);       simdgroup_load(b, sgrp + 256 + j * 8, 32);
            simdgroup_load(c, sgrp + 512 + j * 8, 32); simdgroup_load(d, sgrp + 768 + j * 8, 32);
            x[2 * j]     = (a.thread_elements()[0] + b.thread_elements()[0]) + (c.thread_elements()[0] + d.thread_elements()[0]);
            x[2 * j + 1] = (a.thread_elements()[1] + b.thread_elements()[1]) + (c.thread_elements()[1] + d.thread_elements()[1]);
        }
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
        const threadgroup half* vb = KVs + dq * 64;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            of[i].thread_elements()[0] *= alpha;
            of[i].thread_elements()[1] *= alpha;
            simdgroup_half8x8 vf;
            simdgroup_load(vf, vb + i * 8,              PF_LD); simdgroup_multiply_accumulate(of[i], p0, vf, of[i]);
            simdgroup_load(vf, vb + 8 * PF_LD + i * 8,  PF_LD); simdgroup_multiply_accumulate(of[i], p1, vf, of[i]);
            simdgroup_load(vf, vb + 16 * PF_LD + i * 8, PF_LD); simdgroup_multiply_accumulate(of[i], p2, vf, of[i]);
            simdgroup_load(vf, vb + 24 * PF_LD + i * 8, PF_LD); simdgroup_multiply_accumulate(of[i], p3, vf, of[i]);
        }
    }
    if (mrow >= p.M) return;
    const float inv = 1.0f / max(l_r, 1e-12f);
    const ulong ob = ulong(mrow) * ulong(q_stride) + ulong(h * 256 + dq * 64 + fn);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            const ulong o = ob + ulong(i * 8 + q);
            const float g = float(gate_buf[o]);
            attn_out[o] = half((of[i].thread_elements()[q] * inv) / (1.0f + exp(-g)));
        }
    }
}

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
DECL_ATTN_SPLIT_G(attn_split_g2_256, 256, 2)

// ─── 1.8.2.dev14 (uji): attn_pf_flash256_w — 32 posisi query × 4 perempat dimensi, blok kunci 16, 16 simdgroup.
// Atribusi MoE chunk 2048 (§33.7): attention ±1.9 TF vs kernel hd 128 ±4.3 TF. q4 memakai tiap blok K/V (32 KB) untuk
// hanya 16 query (16 FLOP/B); 32 query × blok 32 butuh > 32 KB threadgroup. Di sini blok kunci 16: K/V 16 × 264 half
// (8.4 KB) + S parsial 16 sg × 8×16 float (8 KB) → 16.4 KB, 32 FLOP/B. Per sg: 8 fragmen Q + 8 akumulator O (seperti q4).
// S parsial 4 perempat dijumlah urutan tetap ((p0+p1)+(p2+p3)). Tanpa prefetch (1 potongan/thread/blok). BIHABA_PF_W=1.
// 1.8.2.dev15: templat PRE — prefetch register (V blok ini selama Q·Kᵀ, K blok berikutnya selama softmax + P·V);
// matematika sama → identik bit dengan PRE = false. Default: _w_pf.
template <bool PRE>
[[kernel, max_total_threads_per_threadgroup(512)]]
void attn_pf_flash256_w_t(
    device const half* q_buf [[buffer(0)]], device const half* gate_buf [[buffer(1)]],
    device const half* k_cache [[buffer(2)]], device const half* v_cache [[buffer(3)]],
    device half* attn_out [[buffer(4)]], constant GQA256Params& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half KVs[16 * PF_LD];
    threadgroup float Sx[16 * 128];
    const int h = int(tgp.y), m0 = int(tgp.x) * 32;
    const int qg = int(sg) >> 2, dq = int(sg) & 3;
    const int kv_h = h / (p.n_heads / p.n_kv_heads);
    const int q_stride = p.n_heads * 256;
    const ulong kv_base = ulong(kv_h) * ulong(p.max_seq) * 256UL;
    const int mlast = min(m0 + 31, p.M - 1);
    const int kend = p.pos + mlast + 1;
    const float scale_log2e = (1.0f / 16.0f) * LOG2E;
    const int qd = int(lane) / 4;
    const int fm = (qd & 4) + ((int(lane) / 2) % 4), fn = (qd & 2) * 2 + (int(lane) % 2) * 2;
    const int mrow = m0 + qg * 8 + fm;
    const int qpos = p.pos + mrow;

    simdgroup_half8x8 qf[8];
    simdgroup_float8x8 of[8];
    const device half* qsrc = q_buf + ulong(m0 + qg * 8) * ulong(q_stride) + ulong(h * 256 + dq * 64);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        simdgroup_load(qf[i], qsrc + i * 8, ulong(q_stride));
        of[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup float* smine = Sx + int(sg) * 128;
    threadgroup float* sgrp = Sx + (qg * 4) * 128;
    // satu potongan 8 half per thread: baris c/32, kolom (c%32)·8
    const int crow = int(tid) >> 5, ccol = (int(tid) & 31) << 3;
    threadgroup half4* cdst = (threadgroup half4*)(KVs + crow * PF_LD + ccol);
    float m_r = -1e30f, l_r = 0.0f;
    half4 r0 = half4(0.0h), r1 = half4(0.0h);
    if (PRE && crow < kend) {
        const device half4* s = (const device half4*)(k_cache + kv_base + ulong(crow) * 256UL + ulong(ccol)); r0 = s[0]; r1 = s[1];
    }
    for (int k0 = 0; k0 < kend; k0 += 16) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (PRE) { cdst[0] = r0; cdst[1] = r1; }
        else {
            const int t = k0 + crow;
            if (t < kend) { const device half4* s = (const device half4*)(k_cache + kv_base + ulong(t) * 256UL + ulong(ccol)); cdst[0] = s[0]; cdst[1] = s[1]; }
            else { cdst[0] = half4(0.0h); cdst[1] = half4(0.0h); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (PRE) {                                                // V blok ini: muatan berjalan selama MMA Q·Kᵀ
            const int t = k0 + crow;
            if (t < kend) { const device half4* s = (const device half4*)(v_cache + kv_base + ulong(t) * 256UL + ulong(ccol)); r0 = s[0]; r1 = s[1]; }
            else { r0 = half4(0.0h); r1 = half4(0.0h); }
        }
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), s1 = s0;
        const threadgroup half* kb = KVs + dq * 64;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            simdgroup_half8x8 kf;
            simdgroup_load(kf, kb + i * 8,             PF_LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s0, qf[i], kf, s0);
            simdgroup_load(kf, kb + 8 * PF_LD + i * 8, PF_LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s1, qf[i], kf, s1);
        }
        simdgroup_store(s0, smine, 16); simdgroup_store(s1, smine + 8, 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);          // S parsial terlihat; semua selesai membaca K
        if (PRE) {
            cdst[0] = r0; cdst[1] = r1;
            const int t = k0 + 16 + crow;                          // K blok berikutnya
            if (t < kend) { const device half4* s = (const device half4*)(k_cache + kv_base + ulong(t) * 256UL + ulong(ccol)); r0 = s[0]; r1 = s[1]; }
            else { r0 = half4(0.0h); r1 = half4(0.0h); }
        } else {
            const int t = k0 + crow;
            if (t < kend) { const device half4* s = (const device half4*)(v_cache + kv_base + ulong(t) * 256UL + ulong(ccol)); cdst[0] = s[0]; cdst[1] = s[1]; }
            else { cdst[0] = half4(0.0h); cdst[1] = half4(0.0h); }
        }
        float x[4];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            simdgroup_float8x8 a, b, c, d;
            simdgroup_load(a, sgrp + j * 8, 16);       simdgroup_load(b, sgrp + 128 + j * 8, 16);
            simdgroup_load(c, sgrp + 256 + j * 8, 16); simdgroup_load(d, sgrp + 384 + j * 8, 16);
            x[2 * j]     = (a.thread_elements()[0] + b.thread_elements()[0]) + (c.thread_elements()[0] + d.thread_elements()[0]);
            x[2 * j + 1] = (a.thread_elements()[1] + b.thread_elements()[1]) + (c.thread_elements()[1] + d.thread_elements()[1]);
        }
        float bm = -1e30f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int col = k0 + (e >> 1) * 8 + fn + (e & 1);
            x[e] = col <= qpos ? x[e] * scale_log2e : -1e30f;
            bm = max(bm, x[e]);
        }
        bm = max(bm, simd_shuffle_xor(bm, 1));
        bm = max(bm, simd_shuffle_xor(bm, 8));
        const float mn = max(m_r, bm), alpha = exp2(m_r - mn);
        float sum = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) { x[e] = exp2(x[e] - mn); sum += x[e]; }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 8);
        l_r = l_r * alpha + sum; m_r = mn;
        simdgroup_half8x8 p0, p1;
        p0.thread_elements()[0] = half(x[0]); p0.thread_elements()[1] = half(x[1]);
        p1.thread_elements()[0] = half(x[2]); p1.thread_elements()[1] = half(x[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);          // V terlihat
        const threadgroup half* vb = KVs + dq * 64;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            of[i].thread_elements()[0] *= alpha;
            of[i].thread_elements()[1] *= alpha;
            simdgroup_half8x8 vf;
            simdgroup_load(vf, vb + i * 8,             PF_LD); simdgroup_multiply_accumulate(of[i], p0, vf, of[i]);
            simdgroup_load(vf, vb + 8 * PF_LD + i * 8, PF_LD); simdgroup_multiply_accumulate(of[i], p1, vf, of[i]);
        }
    }
    if (mrow >= p.M) return;
    const float inv = 1.0f / max(l_r, 1e-12f);
    const ulong ob = ulong(mrow) * ulong(q_stride) + ulong(h * 256 + dq * 64 + fn);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            const ulong o = ob + ulong(i * 8 + q);
            const float g = float(gate_buf[o]);
            attn_out[o] = half((of[i].thread_elements()[q] * inv) / (1.0f + exp(-g)));
        }
    }
}
template [[host_name("attn_pf_flash256_w")]]    [[kernel]] decltype(attn_pf_flash256_w_t<false>) attn_pf_flash256_w_t<false>;
template [[host_name("attn_pf_flash256_w_pf")]] [[kernel]] decltype(attn_pf_flash256_w_t<true>)  attn_pf_flash256_w_t<true>;

// ═══════════════════════ 1.8.5.dev7: Qwen4 (qwen4_moe) — hyper-connection, PLE n-gram, router BF16 ═══════════════════════
// Rujukan: mlx-lm PR #2141 (qwen4_exp/layers.py). Aliran residual h = [M, hc·dim] f32 (hc = 4 aliran); tiap sub-layer
// diawali GatedResidual:  n = rms_per_grup(h)·w  →  d = W_down·n (lowrank + hc kolom)  →  mix = σ(W_up·silu(d[:lr]/hc))
//   masukan cabang x = mean_s(mix ⊙ n)  →  cabang  →  h[s] += y · 2σ(d[lr+s]/hc).
struct HCParams { int M, dim, hc, lowrank, dn, mode; float eps; };
// mode: bit0 injeksi (h += y·2σ(d[lr+s]/hc)), bit1 set (h = y, aliran = embedding diulang), bit2 tambah PLE (h += pl),
//       bit3 hn per aliran [hc][M][dim] (prefill split-K: tiap aliran = matriks M × dim bersebelahan)

inline float tg_sum256(float v, threadgroup float* red, uint tid) {
    v = simd_sum(v);
    if ((tid & 31u) == 0) red[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    for (uint i = 0; i < 8; ++i) t += red[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}

// Reduksi jumlah untuk TG sampai 1024 thread (32 simdgroup).
inline float tg_sum1024(float v, threadgroup float* red, uint tid, uint ntg) {
    v = simd_sum(v);
    if ((tid & 31u) == 0) red[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    for (uint i = 0; i < (ntg + 31u) / 32u; ++i) t += red[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}

// grid (hc, M), TG ≤ 1024: perbarui aliran s baris m, lalu RMSNorm grupnya (bobot sudah 1+w) → hn
kernel void q4_hc_in(device float* h [[buffer(0)]], device const half* y [[buffer(1)]], device const half* d [[buffer(2)]],
                     device const float* pl [[buffer(3)]], device const half* w [[buffer(4)]], device half* hn [[buffer(5)]],
                     constant HCParams& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint2 ntg2 [[threads_per_threadgroup]])
{
    const uint ntg = ntg2.x;   // Metal: atribut posisi vektor harus sama lebar dengan tg (uint2)
    threadgroup float red[32];
    const int s = int(tg.x), m = int(tg.y), D = p.dim;
    const ulong base = ulong(m) * ulong(p.hc * D) + ulong(s * D);
    float c = 0.0f;
    if (p.mode & 1) c = 2.0f / (1.0f + exp(-float(d[ulong(m) * ulong(p.dn) + ulong(p.lowrank + s)]) / float(p.hc)));
    float ss = 0.0f;
    for (int i = int(tid); i < D; i += int(ntg)) {
        float v = (p.mode & 2) ? float(y[ulong(m) * ulong(D) + ulong(i)]) : h[base + i];
        if (p.mode & 1) v = fma(float(y[ulong(m) * ulong(D) + ulong(i)]), c, v);
        if (p.mode & 4) v += pl[base + i];
        h[base + i] = v;
        ss = fma(v, v, ss);
    }
    const float inv = rsqrt(tg_sum1024(ss, red, tid, ntg) / float(D) + p.eps);
    const ulong ob = (p.mode & 8) ? (ulong(s) * ulong(p.M) + ulong(m)) * ulong(D) : base;
    for (int i = int(tid); i < D; i += int(ntg)) hn[ob + i] = half(h[base + i] * inv * float(w[s * D + i]));
}

// grid (lowrank, M): a = silu(d[:lr] / hc)
kernel void q4_hc_act(device const half* d [[buffer(0)]], device half* a [[buffer(1)]], constant HCParams& p [[buffer(2)]],
                      uint2 gid [[thread_position_in_grid]])
{
    if (int(gid.x) >= p.lowrank || int(gid.y) >= p.M) return;
    const float v = float(d[ulong(gid.y) * ulong(p.dn) + gid.x]) / float(p.hc);
    a[ulong(gid.y) * ulong(p.lowrank) + gid.x] = half(v / (1.0f + exp(-v)));
}

// grid (dim, M): x = mean_s σ(u_s) · hn_s  → xn (masukan cabang); x_out = 0 (cabang menambah ke sini = keluaran y)
kernel void q4_hc_mix(device const half* u [[buffer(0)]], device const half* hn [[buffer(1)]], device half* xn [[buffer(2)]],
                      device half* x_out [[buffer(3)]], constant HCParams& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]])
{
    const int i = int(gid.x), m = int(gid.y), D = p.dim;
    if (i >= D || m >= p.M) return;
    const ulong base = ulong(m) * ulong(p.hc * D) + ulong(i);
    float acc = 0.0f;
    for (int s = 0; s < p.hc; ++s) {
        const float g = 1.0f / (1.0f + exp(-float(u[base + ulong(s * D)])));
        const ulong hi = (p.mode & 8) ? (ulong(s) * ulong(p.M) + ulong(m)) * ulong(D) + ulong(i) : base + ulong(s * D);
        acc = fma(g, float(hn[hi]), acc);
    }
    xn[ulong(m) * ulong(D) + ulong(i)] = half(acc / float(p.hc));
    x_out[ulong(m) * ulong(D) + ulong(i)] = half(0.0f);
}

// ─── PLE (layer ple_layer_ids): gerbang per aliran dari kunci n-gram × query aliran, lalu conv depthwise berdilatasi ───
// grid (hc, M), TG 256. key = key_proj(emb) [M, hc·D], q = norm_query(h) [M, hc·D], v = value_proj(emb) [M, D].
//   g = <norm_key(key_s), q_s>/√D ; g = sign(g)·√max(|g|, 1e-6) ; gated_s = σ(g)·v  → pl (f32)
//   xc_s = norm_conv(gated_s) → masukan conv (dan state conv)
kernel void q4_ple_gate(device const half* key [[buffer(0)]], device const half* wk [[buffer(1)]], device const half* q [[buffer(2)]],
                        device const half* v [[buffer(3)]], device const half* wc [[buffer(4)]], device float* pl [[buffer(5)]],
                        device half* xc [[buffer(6)]], constant HCParams& p [[buffer(7)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float red[8];
    const int s = int(tg.x), m = int(tg.y), D = p.dim;
    const ulong base = ulong(m) * ulong(p.hc * D) + ulong(s * D), vb = ulong(m) * ulong(D);
    float sk = 0.0f, dkq = 0.0f, sv = 0.0f;
    for (int i = int(tid); i < D; i += 256) {
        const float kv = float(key[base + i]);
        sk = fma(kv, kv, sk);
        dkq = fma(kv * float(wk[s * D + i]), float(q[base + i]), dkq);
        const float vv = float(v[vb + i]);
        sv = fma(vv, vv, sv);
    }
    sk = tg_sum256(sk, red, tid); dkq = tg_sum256(dkq, red, tid); sv = tg_sum256(sv, red, tid);
    float g = dkq * rsqrt(sk / float(D) + p.eps) * rsqrt(float(D));
    g = sqrt(max(fabs(g), 1e-6f)) * sign(g);
    const float sg = 1.0f / (1.0f + exp(-g));
    const float inv_c = rsqrt(sg * sg * sv / float(D) + p.eps);
    for (int i = int(tid); i < D; i += 256) {
        const float gv = sg * float(v[vb + i]);
        pl[base + i] = gv;
        xc[base + i] = half(gv * inv_c * float(wc[s * D + i]));
    }
}

struct PLEConvParams { int M, C, K, dil; };
// grid (C, M): pl += silu(Σ_k w[c,k] · xc[t − (K−1−k)·dil]); baris sebelum chunk dari state [ (K−1)·dil, C ]
kernel void q4_ple_conv(device const half* xc [[buffer(0)]], device const half* st [[buffer(1)]], device const half* w [[buffer(2)]],
                        device float* pl [[buffer(3)]], constant PLEConvParams& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]])
{
    const int c = int(gid.x), m = int(gid.y), C = p.C, S = (p.K - 1) * p.dil;
    if (c >= C || m >= p.M) return;
    float acc = 0.0f;
    for (int k = 0; k < p.K; ++k) {
        const int r = m - S + k * p.dil;
        const float xv = (r >= 0) ? float(xc[ulong(r) * ulong(C) + ulong(c)]) : float(st[ulong(S + r) * ulong(C) + ulong(c)]);
        acc = fma(float(w[c * p.K + k]), xv, acc);
    }
    pl[ulong(m) * ulong(C) + ulong(c)] += acc / (1.0f + exp(-acc));
}

// grid (C): state ← S baris terakhir dari [state; xc] (naik berurutan → aman in-place)
kernel void q4_ple_state(device const half* xc [[buffer(0)]], device half* st [[buffer(1)]], constant PLEConvParams& p [[buffer(2)]],
                         uint gid [[thread_position_in_grid]])
{
    const int c = int(gid), C = p.C, S = (p.K - 1) * p.dil;
    if (c >= C) return;
    for (int i = 0; i < S; ++i) {
        const int j = i + p.M;
        st[ulong(i) * ulong(C) + ulong(c)] = (j < S) ? st[ulong(j) * ulong(C) + ulong(c)] : xc[ulong(j - S) * ulong(C) + ulong(c)];
    }
}

// Matvec padat BF16 → f32 (router MoE Qwen4 tidak dikuantisasi). grid (⌈N/8⌉, ⌈M/8⌉), TG 256: 1 simdgroup = 1 baris × 8 token.
kernel void q4_dmv_bf16(device const half* x [[buffer(0)]], device const ushort* w [[buffer(1)]], device float* out [[buffer(4)]],
                        constant QMVMultiParams& p [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int n = int(tg.x) * 8 + int(sg), m0 = int(tg.y) * 8, K = p.K;
    if (n >= p.N) return;
    const int mc = min(8, p.M - m0);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const device ushort4* wr = (const device ushort4*)(w + ulong(n) * ulong(K));
    for (int k4 = int(lane); k4 < (K >> 2); k4 += 32) {
        const ushort4 wb = wr[k4];
        const float4 wf = float4(as_type<float>(uint(wb.x) << 16), as_type<float>(uint(wb.y) << 16),
                                 as_type<float>(uint(wb.z) << 16), as_type<float>(uint(wb.w) << 16));
        for (int mm = 0; mm < mc; ++mm)
            acc[mm] += dot(float4(((const device half4*)(x + ulong(m0 + mm) * ulong(K)))[k4]), wf);
    }
    for (int mm = 0; mm < mc; ++mm) {
        const float t = simd_sum(acc[mm]);
        if (lane == 0) out[ulong(m0 + mm) * ulong(p.N) + ulong(n)] = t;   // logit router f32 (seperti MLX)
    }
}

// Qwen4: salinan moe_topk_and_shgate dengan logit router f32 (router BF16 padat; logit half menukar expert yang nyaris seri)
kernel void q4_moe_topk_f32(
    device const float* router_logits [[buffer(0)]], device const half* sh_gate_logit [[buffer(1)]],
    device int* top_ids [[buffer(2)]], device float* top_w [[buffer(3)]],
    device float* out_sh_g [[buffer(4)]], constant TopKParams& p [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    const int m = int(tg_x);
    if (m >= p.M) return;
    const device float* r_row = router_logits + m * p.E;
    float v[8];
    float local_mx = -1e30f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = int(lane) + i * 32;
        const float val = (e < p.E) ? float(r_row[e]) : -1e30f;
        v[i] = val; local_mx = max(local_mx, val);
    }
    const float mx = simd_max(local_mx);
    float local_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = int(lane) + i * 32;
        const float ev = (e < p.E) ? exp(v[i] - mx) : 0.0f;
        v[i] = ev; local_sum += ev;
    }
    const float inv = 1.0f / max(simd_sum(local_sum), 1e-12f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= inv;

    float w_sum = 0.0f;
    for (int k = 0; k < p.top_k; ++k) {
        float lv = v[0]; int lslot = 0;
        #pragma unroll
        for (int i = 1; i < 8; ++i) if (v[i] > lv) { lv = v[i]; lslot = i; }
        const float gv = simd_max(lv);
        const int win_lane = simd_min((lv == gv) ? int(lane) : 32);
        const int win_e = simd_broadcast(int(lane) + lslot * 32, ushort(win_lane));
        if (int(lane) == win_lane) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) if (i == lslot) v[i] = -2.0f;
        }
        if (lane == 0) { top_ids[m * p.top_k + k] = win_e; top_w[m * p.top_k + k] = gv; w_sum += gv; }
    }
    if (lane == 0) {
        out_sh_g[m] = 1.0f / (1.0f + exp(-float(sh_gate_logit[m])));
        const float w_inv = 1.0f / max(w_sum, 1e-12f);
        for (int k = 0; k < p.top_k; ++k) top_w[m * p.top_k + k] *= w_inv;
    }
}

// Qwen4 decode (M ≤ 8): silu(d/hc) → W_up (4-bit, grup 64, K = lowrank = 256) → mix, satu kernel (ganti act + up + mix).
// grid (⌈dim/4⌉), TG 128: simdgroup = satu kolom i, menghitung hc baris W_up (s·dim + i) → x_i = mean_s σ(u_s)·hn_s.
// Lane memegang 8 elemen K (32 lane × 8 = 256): satu uint32 bobot per baris per lane, terkoalesensi.
kernel void q4_hc_upmix(device const half* d [[buffer(0)]], device const uint32_t* w [[buffer(1)]],
                        device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]],
                        device const half* hn [[buffer(4)]], device half* xn [[buffer(5)]], device half* x_out [[buffer(6)]],
                        constant HCParams& p [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    // 1.8.5.dev7: baris M di dimensi grid y (dulu loop serial per simdgroup → verifikasi spekulatif M=8 8× lebih panjang)
    const int i = int(tg.x) * 4 + int(sg), D = p.dim;
    if (i >= D || int(tg.y) >= p.M) return;
    const int kw = p.lowrank >> 3, kg = p.lowrank >> 6, g = int(lane) >> 3;
    const float inv_hc = 1.0f / float(p.hc);
    {
        const int m = int(tg.y);
        float a[8];
        for (int j = 0; j < 8; ++j) {
            const float v = float(d[ulong(m) * ulong(p.dn) + ulong(int(lane) * 8 + j)]) * inv_hc;
            a[j] = float(half(v / (1.0f + exp(-v))));   // jalur lama menyimpan a dalam half
        }
        float acc = 0.0f;
        for (int s = 0; s < p.hc; ++s) {
            const ulong row = ulong(s * D + i);
            const uint32_t wv = w[row * ulong(kw) + lane];
            const float sc = load_sb_f(scales, row * ulong(kg) + ulong(g)), bi = load_sb_f(biases, row * ulong(kg) + ulong(g));
            float t = 0.0f;
            for (int j = 0; j < 8; ++j) t = fma(fma(float((wv >> (4 * j)) & 15u), sc, bi), a[j], t);
            const float u = simd_sum(t);
            acc = fma(1.0f / (1.0f + exp(-u)), float(hn[ulong(m) * ulong(p.hc * D) + row]), acc);
        }
        if (lane == 0) {
            xn[ulong(m) * ulong(D) + ulong(i)] = half(acc * inv_hc);
            x_out[ulong(m) * ulong(D) + ulong(i)] = half(0.0f);
        }
    }
}

// Qwen4 router BF16 prefill (M > 8): GEMM MMA 64×64 (porting dmm_bf16 engine transformer), keluaran logit f32.
inline float q4_bf2f(ushort u) { return as_type<float>(uint(u) << 16); }
struct Q4DmmParams { int M, N, K; };
constant constexpr int Q4_DM_LD = 24;
inline void q4_dm_fetch_a(const device half* src, int ld, int rows, int K, int k0, int r, int kc, thread half4& x0, thread half4& x1) {
    const int k = k0 + kc;
    if (r < rows && k + 8 <= K) { const device half4* s = (const device half4*)(src + long(r) * ld + k); x0 = s[0]; x1 = s[1]; }
    else {
        half t[8];
        for (int i = 0; i < 8; ++i) t[i] = (r < rows && k + i < K) ? src[long(r) * ld + k + i] : half(0.0h);
        x0 = half4(t[0], t[1], t[2], t[3]); x1 = half4(t[4], t[5], t[6], t[7]);
    }
}
inline void q4_dm_fetch_w(const device ushort* src, int ld, int rows, int K, int k0, int r, int kc, thread half4& x0, thread half4& x1) {
    const int k = k0 + kc;
    if (r < rows && k + 8 <= K) {
        const device ushort4* s = (const device ushort4*)(src + long(r) * ld + k);
        const ushort4 a = s[0], b = s[1];
        x0 = half4(q4_bf2f(a.x), q4_bf2f(a.y), q4_bf2f(a.z), q4_bf2f(a.w)); x1 = half4(q4_bf2f(b.x), q4_bf2f(b.y), q4_bf2f(b.z), q4_bf2f(b.w));
    } else {
        half t[8];
        for (int i = 0; i < 8; ++i) t[i] = (r < rows && k + i < K) ? half(q4_bf2f(src[long(r) * ld + k + i])) : half(0.0h);
        x0 = half4(t[0], t[1], t[2], t[3]); x1 = half4(t[4], t[5], t[6], t[7]);
    }
}
inline void q4_dm_store(simdgroup_float8x8 c, int r0, int c0, int M, int N, device float* C, int fm, int fn) {
    const int r = r0 + fm;
    if (r >= M) return;
    for (int e = 0; e < 2; ++e) {
        const int col = c0 + fn + e;
        if (col < N) C[long(r) * N + col] = c.thread_elements()[e];
    }
}
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_dmm_bf16(device const half* A [[buffer(0)]], device const ushort* W [[buffer(1)]], device float* C [[buffer(4)]],
              constant Q4DmmParams& p [[buffer(5)]],
              uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
              uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half As[64 * Q4_DM_LD], Ws[64 * Q4_DM_LD];
    const int n0 = int(tgp.x) * 64, m0 = int(tgp.y) * 64;
    const int rowsA = min(64, p.M - m0), rowsW = min(64, p.N - n0);
    const device half* Ab = A + long(m0) * p.K;
    const device ushort* Wb = W + long(n0) * p.K;
    const int sm = int(sg) >> 1, sn = int(sg) & 1;
    const threadgroup half* ap = As + (sm * 32) * Q4_DM_LD;
    const threadgroup half* bp = Ws + (sn * 32) * Q4_DM_LD;
    simdgroup_float8x8 c[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) c[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const bool act = sm * 32 < rowsA && sn * 32 < rowsW;
    const int lr = int(tid) >> 1, lk = (int(tid) & 1) * 8;
    threadgroup half4* da = (threadgroup half4*)(As + lr * Q4_DM_LD + lk);
    threadgroup half4* dw = (threadgroup half4*)(Ws + lr * Q4_DM_LD + lk);
    half4 a0, a1, w0, w1;
    q4_dm_fetch_a(Ab, p.K, rowsA, p.K, 0, lr, lk, a0, a1);
    q4_dm_fetch_w(Wb, p.K, rowsW, p.K, 0, lr, lk, w0, w1);
    for (int k0 = 0; k0 < p.K; k0 += 16) {
        da[0] = a0; da[1] = a1; dw[0] = w0; dw[1] = w1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + 16 < p.K) {
            q4_dm_fetch_a(Ab, p.K, rowsA, p.K, k0 + 16, lr, lk, a0, a1);
            q4_dm_fetch_w(Wb, p.K, rowsW, p.K, k0 + 16, lr, lk, w0, w1);
        }
        if (act) {
            #pragma unroll
            for (int kk = 0; kk < 16; kk += 8) {
                simdgroup_half8x8 x[4], y[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    simdgroup_load(x[i], ap + i * 8 * Q4_DM_LD + kk, Q4_DM_LD);
                    simdgroup_load(y[i], bp + i * 8 * Q4_DM_LD + kk, Q4_DM_LD, ulong2(0, 0), true);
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
        for (int j = 0; j < 4; ++j) q4_dm_store(c[i][j], mr + i * 8, nc + j * 8, p.M, p.N, C, fm, fn);
}

// Prefill split-K down: d = Σ_s d_s (parsial per aliran, [hc][M][dn]) → hd [M][dn] (half), a = silu(d[:lr]/hc).
kernel void q4_hc_sumact(device const half* d4 [[buffer(0)]], device half* d [[buffer(1)]], device half* a [[buffer(2)]],
                         constant HCParams& p [[buffer(3)]], uint2 gid [[thread_position_in_grid]])
{
    const int j = int(gid.x), m = int(gid.y);
    if (j >= p.dn || m >= p.M) return;
    float t = 0.0f;
    for (int s = 0; s < p.hc; ++s) t += float(d4[(ulong(s) * ulong(p.M) + ulong(m)) * ulong(p.dn) + ulong(j)]);
    const half th = half(t);
    d[ulong(m) * ulong(p.dn) + ulong(j)] = th;
    if (j < p.lowrank) {
        const float v = float(th) / float(p.hc);
        a[ulong(m) * ulong(p.lowrank) + ulong(j)] = half(v / (1.0f + exp(-v)));
    }
}

// Prefill split-K: baris inject (d[lr..lr+hc)) dihitung terpisah agar GEMM down cukup N = lowrank (ubin 64 penuh;
// N = 260 membuang ubin ke-5, terukur 802 → 544 µs). grid (M), TG 256: inj[m][r] = Σ_s Σ_i Winj[r][s·D+i] · hn[s][m][i].
kernel void q4_hc_inj(device const half* hn [[buffer(0)]], device const half* wi [[buffer(1)]], device float* inj [[buffer(2)]],
                      constant HCParams& p [[buffer(3)]], uint m [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float red[8];
    const int D = p.dim, C = p.hc * D;
    for (int r = 0; r < p.hc; ++r) {
        float acc = 0.0f;
        for (int s = 0; s < p.hc; ++s) {
            const device half* hp = hn + (ulong(s) * ulong(p.M) + ulong(m)) * ulong(D);
            const device half* wp = wi + ulong(r) * ulong(C) + ulong(s * D);
            for (int i = int(tid); i < D; i += 256) acc = fma(float(wp[i]), float(hp[i]), acc);
        }
        acc = tg_sum256(acc, red, tid);
        if (tid == 0) inj[ulong(m) * ulong(p.hc) + ulong(r)] = acc;
    }
}

// d4 [hc][M][lr] parsial lowrank + inj [M][hc] → d [M][dn] (half), a = silu(d[:lr]/hc).
kernel void q4_hc_sumact2(device const half* d4 [[buffer(0)]], device const float* inj [[buffer(1)]], device half* d [[buffer(2)]],
                          device half* a [[buffer(3)]], constant HCParams& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]])
{
    const int j = int(gid.x), m = int(gid.y);
    if (j >= p.dn || m >= p.M) return;
    if (j >= p.lowrank) { d[ulong(m) * ulong(p.dn) + ulong(j)] = half(inj[ulong(m) * ulong(p.hc) + ulong(j - p.lowrank)]); return; }
    float t = 0.0f;
    for (int s = 0; s < p.hc; ++s) t += float(d4[(ulong(s) * ulong(p.M) + ulong(m)) * ulong(p.lowrank) + ulong(j)]);
    const half th = half(t);
    d[ulong(m) * ulong(p.dn) + ulong(j)] = th;
    const float v = float(th) / float(p.hc);
    a[ulong(m) * ulong(p.lowrank) + ulong(j)] = half(v / (1.0f + exp(-v)));
}


// ═══════════════════════ Qwen4 QSA (indexer konteks panjang; aktif bila KV > indexer_budget) ═══════════════════════
// Rujukan: QSAIndexer (mlx-lm PR #2141). Cache indexer di slot "head" ekstra cache K (n_kv_heads): baris t = [kunci mentah 128 |
// kunci blok 128] — kunci blok blok yang berakhir di t (t ≡ r−1 mod r): mean 4 kunci mentah → RMSNorm(k_layernorm) → RoPE di
// posisi t − (r−1). Query indexer: RMSNorm(q_layernorm) per head → RoPE di posisinya. Skor blok b < (p+1)/r:
// Σ_h relu(q_h·k_b)/√hd; top-k (k = min(budget/r, ⌊kv/r⌋)) per query + blok parsial sendiri → bitmask → attention bermask.
struct IdxParams { int M, pos, n_heads, hd, rope_half, max_seq, r, kslot_base_div256, nb, k, words, act; float eps; int mrope, mr_hlim, mr_wlim; };
// mrope (gambar): posisi (t, h, w) per baris dari ip [(pos − 3 + baris) · 3], selector interleaved seperti qk_rope / MRoPE
// mlx-lm: query indexer di positions.tokens, kunci blok di posisi token pertama blok (positions.blocks).
inline int q4_idx_pos(device const int* ip, int row, int j, constant IdxParams& p, int fallback) {
    if (!p.mrope) return fallback;
    const int a = ((j % 3) == 1 && j < p.mr_hlim) ? 1 : (((j % 3) == 2 && j < p.mr_wlim) ? 2 : 0);
    return ip[row * 3 + a];
}
// act = seleksi QSA aktif di langkah ini (KV > budget): query indexer hanya dihitung bila perlu.

// grid (M), TG 128 (= hd): simpan kunci mentah ke cache; query ternormalisasi + RoPE → iq [M][nh][hd] f32
kernel void q4_idx_prep(device const half* iqk [[buffer(0)]], device half* kc [[buffer(1)]], device float* iq [[buffer(2)]],
                        device const half* qn_w [[buffer(3)]], device const half* cos_t [[buffer(4)]], device const half* sin_t [[buffer(5)]],
                        constant IdxParams& p [[buffer(6)]], device const int* ipos [[buffer(7)]],
                        uint m [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]])
{
    threadgroup float red[4];
    threadgroup float xs[128];
    const int t = p.pos + int(m), HD = p.hd, W = (p.n_heads + 1) * HD;
    const device half* row = iqk + ulong(m) * ulong(W);
    kc[ulong(p.kslot_base_div256) * 256UL + ulong(t) * 256UL + ulong(d)] = row[p.n_heads * HD + int(d)];
    if (!p.act) return;
    for (int h = 0; h < p.n_heads; ++h) {
        const float x = float(row[h * HD + int(d)]);
        float v = simd_sum(x * x);
        if ((d & 31u) == 0) red[d >> 5] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = rsqrt((red[0] + red[1] + red[2] + red[3]) / float(HD) + p.eps);
        xs[d] = float(half(x * inv * float(qn_w[d])));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float o = xs[d];
        const int R = p.rope_half;
        if (int(d) < 2 * R) {
            const int j = int(d) % R, tp = q4_idx_pos(ipos, int(m) + 3, j, p, t);
            const float c = float(cos_t[ulong(tp) * ulong(R) + ulong(j)]), sn = float(sin_t[ulong(tp) * ulong(R) + ulong(j)]);
            o = (int(d) < R) ? xs[d] * c - xs[d + R] * sn : xs[d] * c + xs[d - R] * sn;
        }
        iq[(ulong(m) * ulong(p.n_heads) + ulong(h)) * ulong(HD) + ulong(d)] = o;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// grid (M), TG 128: blok yang selesai di baris t = pos+m (t ≡ r−1): kunci blok ke kolom hd..2hd baris t
kernel void q4_idx_block(device half* kc [[buffer(0)]], device const half* kn_w [[buffer(1)]], device const half* cos_t [[buffer(2)]],
                         device const half* sin_t [[buffer(3)]], constant IdxParams& p [[buffer(4)]], device const int* ipos [[buffer(5)]],
                         uint m [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]])
{
    threadgroup float red[4];
    threadgroup float xs[128];
    const int t = p.pos + int(m), HD = p.hd, r = p.r;
    if ((t % r) != r - 1) return;
    device half* base = kc + ulong(p.kslot_base_div256) * 256UL;
    float acc = 0.0f;
    for (int i = 0; i < r; ++i) acc += float(base[ulong(t - i) * 256UL + ulong(d)]);
    const float x = float(half(acc / float(r)));
    float v = simd_sum(x * x);
    if ((d & 31u) == 0) red[d >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt((red[0] + red[1] + red[2] + red[3]) / float(HD) + p.eps);
    xs[d] = float(half(x * inv * float(kn_w[d])));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int R = p.rope_half, ps = t - (r - 1);
    float o = xs[d];
    if (int(d) < 2 * R) {
        const int j = int(d) % R, pp = q4_idx_pos(ipos, int(m), j, p, ps);   // token pertama blok = baris t − 3
        const float c = float(cos_t[ulong(pp) * ulong(R) + ulong(j)]), sn = float(sin_t[ulong(pp) * ulong(R) + ulong(j)]);
        o = (int(d) < R) ? xs[d] * c - xs[d + R] * sn : xs[d] * c + xs[d - R] * sn;
    }
    base[ulong(t) * 256UL + ulong(HD) + ulong(d)] = half(o);
}

// grid (⌈nb/32⌉, ⌈M/8⌉), TG 256: thread = (blok, query); ubin kunci blok & query di memori threadgroup.
// sc[m][b] = Σ_h relu(q_h·k_b)/√hd untuk b < (pos+m+1)/r, selain itu −1 (tidak valid).
kernel void q4_idx_score(device const half* kc [[buffer(0)]], device const float* iq [[buffer(1)]], device float* sc [[buffer(2)]],
                         constant IdxParams& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half kb[32 * 130];   // stride 130: baris beda bank
    threadgroup float qs[8 * 4 * 128];
    const int b0 = int(tg.x) * 32, m0 = int(tg.y) * 8, HD = p.hd, NH = p.n_heads, r = p.r;
    const device half* base = kc + ulong(p.kslot_base_div256) * 256UL;
    for (int c = int(tid); c < 32 * HD; c += 256) {
        const int bi = c / HD, dd = c % HD, b = b0 + bi;
        kb[bi * 130 + dd] = (b < p.nb) ? base[ulong(b * r + r - 1) * 256UL + ulong(HD + dd)] : half(0.0h);
    }
    for (int c = int(tid); c < 8 * NH * HD; c += 256) {
        const int mi = c / (NH * HD), m = m0 + mi;
        qs[c] = (m < p.M) ? iq[ulong(m) * ulong(NH * HD) + ulong(c % (NH * HD))] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int bi = int(tid) & 31, mi = int(tid) >> 5, b = b0 + bi, m = m0 + mi;
    if (b >= p.nb || m >= p.M) return;
    const int nc = (p.pos + m + 1) / r;
    float tot = -1.0f;
    if (b < nc) {
        tot = 0.0f;
        for (int h = 0; h < NH; ++h) {
            float dt = 0.0f;
            for (int dd = 0; dd < HD; ++dd) dt = fma(qs[(mi * NH + h) * HD + dd], float(kb[bi * 130 + dd]), dt);
            tot += max(dt, 0.0f);
        }
        tot *= rsqrt(float(HD));
    }
    sc[ulong(m) * ulong(p.nb) + ulong(b)] = tot;
}

// grid (M), TG 256: top-k per query (radix select 4 × 8 bit pada bit float ≥ 0; seri → indeks terkecil) + blok sendiri → bitmask
kernel void q4_idx_topk(device const float* sc [[buffer(0)]], device uint* mask [[buffer(1)]], constant IdxParams& p [[buffer(2)]],
                        uint m [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint hist[256];
    threadgroup uint sh[3];               // prefix, k_sisa
    threadgroup uint wcnt[1024];
    const int nc = (p.pos + int(m) + 1) / p.r;
    const device float* row = sc + ulong(m) * ulong(p.nb);
    device uint* mrow = mask + ulong(m) * ulong(p.words);
    const int nv = min(nc, p.nb);
    const bool all = nv <= p.k;
    uint prefix = 0, kr = uint(p.k);
    if (!all) {
        for (int pass = 0; pass < 4; ++pass) {
            const int sh_ = 24 - 8 * pass;
            for (int i = int(tid); i < 256; i += 256) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint hm = (pass == 0) ? 0u : (0xFFFFFFFFu << (32 - 8 * pass));
            for (int b = int(tid); b < nv; b += 256) {
                const uint u = as_type<uint>(row[b]);
                if ((u & hm) == (prefix & hm)) atomic_fetch_add_explicit(&hist[(u >> sh_) & 255u], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                uint cum = 0; int dsel = 0;
                for (int dg = 255; dg >= 0; --dg) {
                    const uint c = atomic_load_explicit(&hist[dg], memory_order_relaxed);
                    if (cum + c >= kr) { dsel = dg; break; }
                    cum += c;
                }
                sh[0] = prefix | (uint(dsel) << sh_);
                sh[1] = kr - cum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix = sh[0]; kr = sh[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    // kata bitmask: thread = kata (32 blok). Seri (u == prefix) diambil kr pertama menurut indeks (prefix-sum jumlah seri).
    const int nwords = p.words;
    uint gtw = 0, eqw = 0;
    // satu kata per thread per putaran; ≤ 1024 kata per baris (max_seq ≤ 131072)
    for (int w0 = 0; w0 < nwords; w0 += 256) {
        const int w = w0 + int(tid);
        gtw = 0; eqw = 0;
        if (w < nwords) {
            for (int j = 0; j < 32; ++j) {
                const int b = w * 32 + j;
                if (b >= nv) break;
                if (all) { gtw |= 1u << j; continue; }
                const uint u = as_type<uint>(row[b]);
                if (u > prefix) gtw |= 1u << j;
                else if (u == prefix) eqw |= 1u << j;
            }
            wcnt[w] = popcount(eqw);
            if (w == nc / 32) gtw |= 1u << (nc % 32);   // blok parsial sendiri (token ≤ posisi query; sisanya kausal)
            mrow[w] = gtw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!all && w < nwords && eqw != 0u) {
            uint before = 0;
            for (int i = 0; i < w; ++i) before += wcnt[i];
            if (before < kr) {
                uint take = kr - before, add = 0;
                for (int j = 0; j < 32 && take > 0; ++j) if ((eqw >> j) & 1u) { add |= 1u << j; --take; }
                mrow[w] = gtw | add;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// QSA decode (M ≤ 8): salinan gqa_attention_256_gated, posisi di luar blok terpilih dilewati.
kernel void q4_qsa_attn(
    device const half* q_buf [[buffer(0)]], device const half* gate_buf [[buffer(1)]],
    device const half* k_cache [[buffer(2)]], device const half* v_cache [[buffer(3)]],
    device half* attn_out [[buffer(4)]], constant GQA256Params& p [[buffer(5)]],
    device const uint* qmask [[buffer(6)]], constant int& qwords [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int h = int(tg_id.x), m = int(tg_id.y);
    if (h >= p.n_heads || m >= p.M) return;
    const int kv_h = h / (p.n_heads / p.n_kv_heads), seq_len = p.pos + m + 1;
    const float scale_log2e = (1.0f / 16.0f) * LOG2E;
    const int q_stride = p.n_heads * 256, q_base = m * q_stride + h * 256 + int(lane) * 8;
    const ulong kv_head_base = ulong(kv_h) * ulong(p.max_seq) * 256UL;

    const int blk = (seq_len + 7) >> 3, t0 = int(sg) * blk, t1 = min(t0 + blk, seq_len);
    const float4 q0 = float4(*((const device half4*)(q_buf + q_base)))     * scale_log2e;
    const float4 q1 = float4(*((const device half4*)(q_buf + q_base + 4))) * scale_log2e;
    float4 o0 = float4(0.0f), o1 = float4(0.0f); float ms = -1e30f, se = 0.0f;

    const device uint* mrow_bits = qmask + ulong(m) * ulong(qwords);
    for (int t = t0; t < t1; ++t) {
        if (((mrow_bits[t >> 7] >> ((t >> 2) & 31)) & 1u) == 0u) continue;   // blok QSA tidak terpilih
        const ulong ko = kv_head_base + ulong(t) * 256UL + ulong(lane * 8);
        const float s0 = simd_sum(dot(q0, float4(*((const device half4*)(k_cache + ko))))
                                + dot(q1, float4(*((const device half4*)(k_cache + ko + 4)))));
        const float nm = max(ms, s0), al = (se > 0.0f) ? exp2(ms - nm) : 0.0f, w0 = exp2(s0 - nm);
        se = se * al + w0;
        o0 = o0 * al + w0 * float4(*((const device half4*)(v_cache + ko)));
        o1 = o1 * al + w0 * float4(*((const device half4*)(v_cache + ko + 4)));
        ms = nm;
    }

    threadgroup float sm_max[8], sm_sum[8];
    threadgroup float4 sm_o0[8][32], sm_o1[8][32];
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
        const float4 g0 = float4(*((const device half4*)(gate_buf + q_base)));
        const float4 g1 = float4(*((const device half4*)(gate_buf + q_base + 4)));
        *((device half4*)(attn_out + q_base))     = half4((go0 * inv) / (1.0f + exp(-g0)));
        *((device half4*)(attn_out + q_base + 4)) = half4((go1 * inv) / (1.0f + exp(-g1)));
    }
}


// QSA prefill: salinan attn_pf_flash256 (tanpa prefetch), kolom di luar blok terpilih = −∞.
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_attn_pf_qsa(
    device const half* q_buf [[buffer(0)]], device const half* gate_buf [[buffer(1)]],
    device const half* k_cache [[buffer(2)]], device const half* v_cache [[buffer(3)]],
    device half* attn_out [[buffer(4)]], constant GQA256Params& p [[buffer(5)]],
    device const uint* qmask [[buffer(6)]], constant int& qwords [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half KVs[32 * PF_LD];
    threadgroup float Sx[8 * 256];
    const int h = int(tgp.y), m0 = int(tgp.x) * 32;
    const int qg = int(sg) >> 1, dh = int(sg) & 1;
    const int kv_h = h / (p.n_heads / p.n_kv_heads);
    const int q_stride = p.n_heads * 256;
    const ulong kv_base = ulong(kv_h) * ulong(p.max_seq) * 256UL;
    const int mlast = min(m0 + 31, p.M - 1);
    const int kend = p.pos + mlast + 1;            // kunci 0 .. kend-1 relevan untuk TG ini
    const float scale_log2e = (1.0f / 16.0f) * LOG2E;
    const int qd = int(lane) / 4;
    const int fm = (qd & 4) + ((int(lane) / 2) % 4), fn = (qd & 2) * 2 + (int(lane) % 2) * 2;
    const int mrow = m0 + qg * 8 + fm;              // baris chunk milik lane (statistik softmax)
    const int qpos = p.pos + mrow;
    const device uint* mbits = qmask + ulong(min(mrow, p.M - 1)) * ulong(qwords);

    // Q paruh dimensi sendiri: 8 baris × 128 (16 fragmen). Baris ≥ M dibaca dari buffer MAX_P (hasil dibuang).
    simdgroup_half8x8 qf[16];
    simdgroup_float8x8 of[16];
    const device half* qsrc = q_buf + ulong(m0 + qg * 8) * ulong(q_stride) + ulong(h * 256 + dh * 128);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        simdgroup_load(qf[i], qsrc + i * 8, ulong(q_stride));
        of[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup float* smine = Sx + int(sg) * 256;
    threadgroup float* sother = Sx + (int(sg) ^ 1) * 256;
    float m_r = -1e30f, l_r = 0.0f;
    for (int k0 = 0; k0 < kend; k0 += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);          // PV blok sebelumnya selesai membaca KVs
        for (int c = int(tid); c < 32 * 32; c += 256) {      // 32 baris × 32 potongan 8 half
            const int r = c >> 5, kc = (c & 31) << 3, t = k0 + r;
            threadgroup half4* d = (threadgroup half4*)(KVs + r * PF_LD + kc);
            if (t < kend) {
                const device half4* s = (const device half4*)(k_cache + kv_base + ulong(t) * 256UL + ulong(kc));
                d[0] = s[0]; d[1] = s[1];
            } else { d[0] = half4(0.0h); d[1] = half4(0.0h); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), s1 = s0, s2 = s0, s3 = s0;
        const threadgroup half* kb = KVs + dh * 128;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            simdgroup_half8x8 kf;
            simdgroup_load(kf, kb + i * 8,              PF_LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s0, qf[i], kf, s0);
            simdgroup_load(kf, kb + 8 * PF_LD + i * 8,  PF_LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s1, qf[i], kf, s1);
            simdgroup_load(kf, kb + 16 * PF_LD + i * 8, PF_LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s2, qf[i], kf, s2);
            simdgroup_load(kf, kb + 24 * PF_LD + i * 8, PF_LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s3, qf[i], kf, s3);
        }
        simdgroup_store(s0, smine, 32); simdgroup_store(s1, smine + 8, 32);
        simdgroup_store(s2, smine + 16, 32); simdgroup_store(s3, smine + 24, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);          // S parsial terlihat; semua selesai membaca K
        for (int c = int(tid); c < 32 * 32; c += 256) {      // V ke buffer yang sama
            const int r = c >> 5, kc = (c & 31) << 3, t = k0 + r;
            threadgroup half4* d = (threadgroup half4*)(KVs + r * PF_LD + kc);
            if (t < kend) {
                const device half4* s = (const device half4*)(v_cache + kv_base + ulong(t) * 256UL + ulong(kc));
                d[0] = s[0]; d[1] = s[1];
            } else { d[0] = half4(0.0h); d[1] = half4(0.0h); }
        }
        // S penuh = parsial sendiri + parsial paruh lain (dibaca dengan tata letak fragmen yang sama)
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
            const bool sel = ((mbits[col >> 7] >> ((col >> 2) & 31)) & 1u) != 0u;   // blok QSA terpilih
            x[e] = (col <= qpos && sel) ? x[e] * scale_log2e : -1e30f;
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
        const threadgroup half* vb = KVs + dh * 128;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            of[i].thread_elements()[0] *= alpha;
            of[i].thread_elements()[1] *= alpha;
            simdgroup_half8x8 vf;
            simdgroup_load(vf, vb + i * 8,              PF_LD); simdgroup_multiply_accumulate(of[i], p0, vf, of[i]);
            simdgroup_load(vf, vb + 8 * PF_LD + i * 8,  PF_LD); simdgroup_multiply_accumulate(of[i], p1, vf, of[i]);
            simdgroup_load(vf, vb + 16 * PF_LD + i * 8, PF_LD); simdgroup_multiply_accumulate(of[i], p2, vf, of[i]);
            simdgroup_load(vf, vb + 24 * PF_LD + i * 8, PF_LD); simdgroup_multiply_accumulate(of[i], p3, vf, of[i]);
        }
    }
    if (mrow >= p.M) return;
    const float inv = 1.0f / max(l_r, 1e-12f);
    const ulong ob = ulong(mrow) * ulong(q_stride) + ulong(h * 256 + dh * 128 + fn);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            const ulong o = ob + ulong(i * 8 + q);
            const float g = float(gate_buf[o]);
            attn_out[o] = half((of[i].thread_elements()[q] * inv) / (1.0f + exp(-g)));
        }
    }
}

// Decode (M = 1): prep + kunci blok dalam satu kernel (baris t sendiri dari register, t−1..t−r+1 dari cache).
// Dijalankan serentak dengan qk_rope (slot cache berbeda) → tanpa barrier tambahan saat seleksi belum aktif.
kernel void q4_idx_dec(device const half* iqk [[buffer(0)]], device half* kc [[buffer(1)]], device float* iq [[buffer(2)]],
                       device const half* qn_w [[buffer(3)]], device const half* kn_w [[buffer(4)]],
                       device const half* cos_t [[buffer(5)]], device const half* sin_t [[buffer(6)]],
                       constant IdxParams& p [[buffer(7)]], device const int* ipos [[buffer(8)]], uint d [[thread_index_in_threadgroup]])
{
    threadgroup float red[4];
    threadgroup float xs[128];
    const int t = p.pos, HD = p.hd, R = p.rope_half, r = p.r;
    device half* base = kc + ulong(p.kslot_base_div256) * 256UL;
    const half raw = iqk[p.n_heads * HD + int(d)];
    base[ulong(t) * 256UL + ulong(d)] = raw;
    if (p.act) {
        for (int h = 0; h < p.n_heads; ++h) {
            const float x = float(iqk[h * HD + int(d)]);
            float v = simd_sum(x * x);
            if ((d & 31u) == 0) red[d >> 5] = v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv = rsqrt((red[0] + red[1] + red[2] + red[3]) / float(HD) + p.eps);
            xs[d] = float(half(x * inv * float(qn_w[d])));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float o = xs[d];
            if (int(d) < 2 * R) {
                const int j = int(d) % R, tp = q4_idx_pos(ipos, 3, j, p, t);
                const float c = float(cos_t[ulong(tp) * ulong(R) + ulong(j)]), sn = float(sin_t[ulong(tp) * ulong(R) + ulong(j)]);
                o = (int(d) < R) ? xs[d] * c - xs[d + R] * sn : xs[d] * c + xs[d - R] * sn;
            }
            iq[ulong(h) * ulong(HD) + ulong(d)] = o;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if ((t % r) != r - 1) return;
    float acc = float(raw);
    for (int i = 1; i < r; ++i) acc += float(base[ulong(t - i) * 256UL + ulong(d)]);
    const float x = float(half(acc / float(r)));
    float v = simd_sum(x * x);
    if ((d & 31u) == 0) red[d >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt((red[0] + red[1] + red[2] + red[3]) / float(HD) + p.eps);
    xs[d] = float(half(x * inv * float(kn_w[d])));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int ps = t - (r - 1);
    float o = xs[d];
    if (int(d) < 2 * R) {
        const int j = int(d) % R, pp = q4_idx_pos(ipos, 0, j, p, ps);
        const float c = float(cos_t[ulong(pp) * ulong(R) + ulong(j)]), sn = float(sin_t[ulong(pp) * ulong(R) + ulong(j)]);
        o = (int(d) < R) ? xs[d] * c - xs[d + R] * sn : xs[d] * c + xs[d - R] * sn;
    }
    base[ulong(t) * 256UL + ulong(HD) + ulong(d)] = half(o);
}

// QSA prefill: salinan attn_pf_flash256_w_pf (prefetch) + bitmask per elemen. Lompatan ubin dibuang (1.8.5.dev7: terukur
// gabungan pilihan 32 query bertetangga = 100% ubin di 8k; kernel tanpa prefetch 99 ms vs padat 76 ms per layer).
[[max_total_threads_per_threadgroup(512)]]
kernel void q4_attn_pf_qsa_w(
    device const half* q_buf [[buffer(0)]], device const half* gate_buf [[buffer(1)]],
    device const half* k_cache [[buffer(2)]], device const half* v_cache [[buffer(3)]],
    device half* attn_out [[buffer(4)]], constant GQA256Params& p [[buffer(5)]],
    device const uint* qmask [[buffer(6)]], constant int& qwords [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    constexpr bool PRE = true;    // prefetch register seperti produksi (lompatan ubin dibuang: gabungan 32 query = 100% ubin)
    threadgroup half KVs[16 * PF_LD];
    threadgroup float Sx[16 * 128];
    const int h = int(tgp.y), m0 = int(tgp.x) * 32;
    const int qg = int(sg) >> 2, dq = int(sg) & 3;
    const int kv_h = h / (p.n_heads / p.n_kv_heads);
    const int q_stride = p.n_heads * 256;
    const ulong kv_base = ulong(kv_h) * ulong(p.max_seq) * 256UL;
    const int mlast = min(m0 + 31, p.M - 1);
    const int kend = p.pos + mlast + 1;
    const float scale_log2e = (1.0f / 16.0f) * LOG2E;
    const int qd = int(lane) / 4;
    const int fm = (qd & 4) + ((int(lane) / 2) % 4), fn = (qd & 2) * 2 + (int(lane) % 2) * 2;
    const int mrow = m0 + qg * 8 + fm;
    const int qpos = p.pos + mrow;
    const device uint* mbits = qmask + ulong(min(mrow, p.M - 1)) * ulong(qwords);

    simdgroup_half8x8 qf[8];
    simdgroup_float8x8 of[8];
    const device half* qsrc = q_buf + ulong(m0 + qg * 8) * ulong(q_stride) + ulong(h * 256 + dq * 64);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        simdgroup_load(qf[i], qsrc + i * 8, ulong(q_stride));
        of[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup float* smine = Sx + int(sg) * 128;
    threadgroup float* sgrp = Sx + (qg * 4) * 128;
    // satu potongan 8 half per thread: baris c/32, kolom (c%32)·8
    const int crow = int(tid) >> 5, ccol = (int(tid) & 31) << 3;
    threadgroup half4* cdst = (threadgroup half4*)(KVs + crow * PF_LD + ccol);
    float m_r = -1e30f, l_r = 0.0f;
    half4 r0 = half4(0.0h), r1 = half4(0.0h);
    if (PRE && crow < kend) {
        const device half4* s = (const device half4*)(k_cache + kv_base + ulong(crow) * 256UL + ulong(ccol)); r0 = s[0]; r1 = s[1];
    }
    for (int k0 = 0; k0 < kend; k0 += 16) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (PRE) { cdst[0] = r0; cdst[1] = r1; }
        else {
            const int t = k0 + crow;
            if (t < kend) { const device half4* s = (const device half4*)(k_cache + kv_base + ulong(t) * 256UL + ulong(ccol)); cdst[0] = s[0]; cdst[1] = s[1]; }
            else { cdst[0] = half4(0.0h); cdst[1] = half4(0.0h); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (PRE) {                                                // V blok ini: muatan berjalan selama MMA Q·Kᵀ
            const int t = k0 + crow;
            if (t < kend) { const device half4* s = (const device half4*)(v_cache + kv_base + ulong(t) * 256UL + ulong(ccol)); r0 = s[0]; r1 = s[1]; }
            else { r0 = half4(0.0h); r1 = half4(0.0h); }
        }
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), s1 = s0;
        const threadgroup half* kb = KVs + dq * 64;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            simdgroup_half8x8 kf;
            simdgroup_load(kf, kb + i * 8,             PF_LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s0, qf[i], kf, s0);
            simdgroup_load(kf, kb + 8 * PF_LD + i * 8, PF_LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s1, qf[i], kf, s1);
        }
        simdgroup_store(s0, smine, 16); simdgroup_store(s1, smine + 8, 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);          // S parsial terlihat; semua selesai membaca K
        if (PRE) {
            cdst[0] = r0; cdst[1] = r1;
            const int t = k0 + 16 + crow;                          // K blok berikutnya
            if (t < kend) { const device half4* s = (const device half4*)(k_cache + kv_base + ulong(t) * 256UL + ulong(ccol)); r0 = s[0]; r1 = s[1]; }
            else { r0 = half4(0.0h); r1 = half4(0.0h); }
        } else {
            const int t = k0 + crow;
            if (t < kend) { const device half4* s = (const device half4*)(v_cache + kv_base + ulong(t) * 256UL + ulong(ccol)); cdst[0] = s[0]; cdst[1] = s[1]; }
            else { cdst[0] = half4(0.0h); cdst[1] = half4(0.0h); }
        }
        float x[4];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            simdgroup_float8x8 a, b, c, d;
            simdgroup_load(a, sgrp + j * 8, 16);       simdgroup_load(b, sgrp + 128 + j * 8, 16);
            simdgroup_load(c, sgrp + 256 + j * 8, 16); simdgroup_load(d, sgrp + 384 + j * 8, 16);
            x[2 * j]     = (a.thread_elements()[0] + b.thread_elements()[0]) + (c.thread_elements()[0] + d.thread_elements()[0]);
            x[2 * j + 1] = (a.thread_elements()[1] + b.thread_elements()[1]) + (c.thread_elements()[1] + d.thread_elements()[1]);
        }
        float bm = -1e30f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int col = k0 + (e >> 1) * 8 + fn + (e & 1);
            const bool sel = ((mbits[col >> 7] >> ((col >> 2) & 31)) & 1u) != 0u;
            x[e] = (col <= qpos && sel) ? x[e] * scale_log2e : -1e30f;
            bm = max(bm, x[e]);
        }
        bm = max(bm, simd_shuffle_xor(bm, 1));
        bm = max(bm, simd_shuffle_xor(bm, 8));
        const float mn = max(m_r, bm), alpha = exp2(m_r - mn);
        float sum = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) { x[e] = exp2(x[e] - mn); sum += x[e]; }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 8);
        l_r = l_r * alpha + sum; m_r = mn;
        simdgroup_half8x8 p0, p1;
        p0.thread_elements()[0] = half(x[0]); p0.thread_elements()[1] = half(x[1]);
        p1.thread_elements()[0] = half(x[2]); p1.thread_elements()[1] = half(x[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);          // V terlihat
        const threadgroup half* vb = KVs + dq * 64;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            of[i].thread_elements()[0] *= alpha;
            of[i].thread_elements()[1] *= alpha;
            simdgroup_half8x8 vf;
            simdgroup_load(vf, vb + i * 8,             PF_LD); simdgroup_multiply_accumulate(of[i], p0, vf, of[i]);
            simdgroup_load(vf, vb + 8 * PF_LD + i * 8, PF_LD); simdgroup_multiply_accumulate(of[i], p1, vf, of[i]);
        }
    }
    if (mrow >= p.M) return;
    const float inv = 1.0f / max(l_r, 1e-12f);
    const ulong ob = ulong(mrow) * ulong(q_stride) + ulong(h * 256 + dq * 64 + fn);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            const ulong o = ob + ulong(i * 8 + q);
            const float g = float(gate_buf[o]);
            attn_out[o] = half((of[i].thread_elements()[q] * inv) / (1.0f + exp(-g)));
        }
    }
}

// QSA decode: bitmask → daftar blok terpilih per query (urut naik). grid (M), TG 256. lst [M][lcap], cnt [M].
kernel void q4_idx_list(device const uint* mask [[buffer(0)]], device int* lst [[buffer(1)]], device int* cnt [[buffer(2)]],
                        constant IdxParams& p [[buffer(3)]], constant int& lcap [[buffer(4)]],
                        uint m [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint wc[1024];
    const device uint* mr = mask + ulong(m) * ulong(p.words);
    const int nw = min(p.words, ((p.pos + int(m) + 1) / p.r) / 32 + 1);   // sampai kata blok parsial sendiri
    for (int w = int(tid); w < nw; w += 256) wc[w] = popcount(mr[w]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device int* out = lst + ulong(m) * ulong(lcap);
    for (int w = int(tid); w < nw; w += 256) {
        uint before = 0;
        for (int i = 0; i < w; ++i) before += wc[i];
        uint bits = mr[w];
        while (bits != 0u && int(before) < lcap) {
            const int j = ctz(bits);
            out[before++] = w * 32 + j;
            bits &= bits - 1u;
        }
    }
    if (tid == 0) {
        uint tot = 0;
        for (int i = 0; i < nw; ++i) tot += wc[i];
        cnt[m] = int(min(tot, uint(lcap)));
    }
}

// QSA decode: attention dipecah atas daftar blok (n_blk TG per head), keluaran parsial berformat attn_split_256
// → digabung attn_merge_256_gated. grid (n_heads, n_blk, M), TG 256.
kernel void q4_qsa_split(device const half* q_buf [[buffer(0)]], device const half* k_cache [[buffer(1)]], device const half* v_cache [[buffer(2)]],
                         device float* part_ml [[buffer(3)]], device float* part_o [[buffer(4)]], constant AttnSplitParams& p [[buffer(5)]],
                         device const int* lst [[buffer(6)]], device const int* cnt [[buffer(7)]], constant int& lcap [[buffer(8)]],
                         uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    constexpr int HD = 256, E = 8;
    threadgroup float sm_m[8], sm_s[8], sm_o[8 * HD];
    const int h = int(tg.x), b = int(tg.y), m = int(tg.z);
    if (h >= p.n_heads || b >= p.n_blk || m >= p.M) return;
    const int kv_h = h / (p.n_heads / p.n_kv_heads), seq_len = p.pos + m + 1;
    const int n = cnt[m];
    const device int* L = lst + ulong(m) * ulong(lcap);
    const int bl = (n + p.n_blk - 1) / p.n_blk, j0 = min(b * bl, n), j1 = min(j0 + bl, n);
    const float scale = rsqrt(float(HD)) * LOG2E;
    const int qb = (m * p.n_heads + h) * HD + int(lane) * E;
    float q[E], o[E];
    for (int e = 0; e < E; ++e) { q[e] = float(q_buf[qb + e]) * scale; o[e] = 0.0f; }
    float ms = -1e30f, se = 0.0f;
    const ulong base = ulong(kv_h) * ulong(p.max_seq) * ulong(HD) + ulong(lane) * ulong(E);
    for (int j = j0 + int(sg); j < j1; j += 8) {
        const int t0 = L[j] * 4;
        for (int u = 0; u < 4; ++u) {
            const int t = t0 + u;
            if (t >= seq_len) break;
            const ulong ko = base + ulong(t) * ulong(HD);
            float d = 0.0f;
            for (int e = 0; e < E; ++e) d += q[e] * float(k_cache[ko + e]);
            const float sc = simd_sum(d);
            const float nm = max(ms, sc), al = (se > 0.0f) ? exp2(ms - nm) : 0.0f, wv = exp2(sc - nm);
            se = se * al + wv;
            for (int e = 0; e < E; ++e) o[e] = o[e] * al + wv * float(v_cache[ko + e]);
            ms = nm;
        }
    }
    if (lane == 0) { sm_m[sg] = ms; sm_s[sg] = se; }
    for (int e = 0; e < E; ++e) sm_o[int(sg) * HD + int(lane) * E + e] = o[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float gm = -1e30f;
        for (int s2 = 0; s2 < 8; ++s2) if (sm_s[s2] > 0.0f) gm = max(gm, sm_m[s2]);
        float gs = 0.0f, acc[E];
        for (int e = 0; e < E; ++e) acc[e] = 0.0f;
        for (int s2 = 0; s2 < 8; ++s2) if (sm_s[s2] > 0.0f) {
            const float ws = exp2(sm_m[s2] - gm);
            gs += sm_s[s2] * ws;
            for (int e = 0; e < E; ++e) acc[e] += sm_o[s2 * HD + int(lane) * E + e] * ws;
        }
        const int pi = (m * p.n_heads + h) * p.n_blk + b;
        if (lane == 0) { part_ml[pi * 2] = gm; part_ml[pi * 2 + 1] = gs; }
        for (int e = 0; e < E; ++e) part_o[ulong(pi) * HD + int(lane) * E + e] = acc[e];
    }
}

// ═════════════ 1.8.5.dev7: moe_group paralel (hasil IDENTIK dengan moe_group / moe_group32) ═════════════
// moe_group memindai semua P = M·top_k pasangan per expert secara serial di 1 TG (M=2048: ±3.1 ms/layer). Di sini 3 kernel:
//   count  (TG per potongan 256 pasangan; loop serial per thread pendek, TG banyak): jumlah per expert per potongan → cc[c][e]
//   scan   (1 TG): total, g_off/g_cnt (prefix urut expert), tabel ubin, cc[c][e] → offset awal (potongan, expert)
//   scatter(TG per potongan): pasangan ditulis berurutan naik id → g_pairs sama persis (deterministik).
kernel void moe_grp_count(device const int* top_ids [[buffer(0)]], device int* cc [[buffer(1)]], constant TopKParams& p [[buffer(2)]],
                          uint c [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                          uint ntg [[threads_per_threadgroup]])
{
    threadgroup int ids[256];
    const int P = p.M * p.top_k, i0 = int(c) * 256, n = min(256, P - i0);
    for (int j = int(tid); j < n; j += int(ntg)) ids[j] = top_ids[i0 + j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int ex = int(tid); ex < p.E; ex += int(ntg)) {
        int k = 0;
        for (int j = 0; j < n; ++j) k += (ids[j] == ex) ? 1 : 0;
        cc[int(c) * p.E + ex] = k;
    }
}
kernel void moe_grp_scan(device int* cc [[buffer(0)]], device int* g_cnt [[buffer(1)]], device int* g_off [[buffer(2)]],
                         device int* g_tiles [[buffer(3)]], constant TopKParams& p [[buffer(4)]], constant int& tsz [[buffer(5)]],
                         uint tid [[thread_position_in_threadgroup]], uint ntg [[threads_per_threadgroup]])
{
    threadgroup int tot[512];
    const int P = p.M * p.top_k, nch = (P + 255) / 256, E = p.E;
    for (int ex = int(tid); ex < E; ex += int(ntg)) {
        int t = 0;
        for (int c = 0; c < nch; ++c) t += cc[c * E + ex];
        tot[ex] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int s = 0, nt = 0;
        for (int ex = 0; ex < E; ++ex) {
            const int k = tot[ex]; g_off[ex] = s; g_cnt[ex] = k; tot[ex] = s; s += k;
            for (int t0 = 0; t0 < k; t0 += tsz) g_tiles[1 + nt++] = (ex << 16) | t0;
        }
        g_tiles[0] = nt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int ex = int(tid); ex < E; ex += int(ntg)) {
        int b = tot[ex];
        for (int c = 0; c < nch; ++c) { const int v = cc[c * E + ex]; cc[c * E + ex] = b; b += v; }
    }
}
kernel void moe_grp_scatter(device const int* top_ids [[buffer(0)]], device const int* cc [[buffer(1)]], device int* g_pairs [[buffer(2)]],
                            constant TopKParams& p [[buffer(3)]], uint c [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]], uint ntg [[threads_per_threadgroup]])
{
    threadgroup int ids[256];
    const int P = p.M * p.top_k, i0 = int(c) * 256, n = min(256, P - i0);
    for (int j = int(tid); j < n; j += int(ntg)) ids[j] = top_ids[i0 + j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int ex = int(tid); ex < p.E; ex += int(ntg)) {
        int w = cc[int(c) * p.E + ex];
        for (int j = 0; j < n; ++j) if (ids[j] == ex) g_pairs[w++] = i0 + j;
    }
}

// QSA skor indexer dengan MMA (ganti q4_idx_score skalar, ±0.3 TFLOPS). grid (⌈nb/64⌉, ⌈M/32⌉), TG 256 (8 sg).
// Ubin 32 query × 64 blok; per head: S_h = Q_h·K_bᵀ (half MMA, akumulasi f32), total += relu(S_h); ×1/√hd; tak valid → −1.
// sg: qi = sg & 3 (8 baris query), bj = sg >> 2 (32 kolom blok = 4 ubin 8×8).
kernel void q4_idx_score_mma(device const half* kc [[buffer(0)]], device const float* iq [[buffer(1)]], device float* sc [[buffer(2)]],
                             constant IdxParams& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]])
{
    constexpr int LD = 136;
    threadgroup half Ks[64 * LD];
    threadgroup half Qs[32 * LD];
    const int b0 = int(tg.x) * 64, m0 = int(tg.y) * 32, HD = p.hd, NH = p.n_heads, r = p.r;
    const device half* base = kc + ulong(p.kslot_base_div256) * 256UL;
    for (int c = int(tid); c < 64 * 128; c += 256) {
        const int bi = c >> 7, dd = c & 127, b = b0 + bi;
        Ks[bi * LD + dd] = (b < p.nb) ? base[ulong(b * r + r - 1) * 256UL + ulong(HD + dd)] : half(0.0h);
    }
    const int qi = int(sg) & 3, bj = int(sg) >> 2;
    simdgroup_float8x8 tot[4];
    for (int j = 0; j < 4; ++j) tot[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int h = 0; h < NH; ++h) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = int(tid); c < 32 * 128; c += 256) {
            const int mi = c >> 7, dd = c & 127, m = m0 + mi;
            Qs[mi * LD + dd] = (m < p.M) ? half(iq[(ulong(m) * ulong(NH) + ulong(h)) * ulong(HD) + ulong(dd)]) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 sacc[4];
        for (int j = 0; j < 4; ++j) sacc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int k8 = 0; k8 < 16; ++k8) {
            simdgroup_half8x8 qf;
            simdgroup_load(qf, Qs + (qi * 8) * LD + k8 * 8, LD);
            for (int j = 0; j < 4; ++j) {
                simdgroup_half8x8 kf;
                simdgroup_load(kf, Ks + (bj * 32 + j * 8) * LD + k8 * 8, LD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(sacc[j], qf, kf, sacc[j]);
            }
        }
        for (int j = 0; j < 4; ++j)
            for (int e = 0; e < 2; ++e) tot[j].thread_elements()[e] += max(sacc[j].thread_elements()[e], 0.0f);
    }
    const int qd = int(lane) / 4;
    const int fm = (qd & 4) + ((int(lane) / 2) % 4), fn = (qd & 2) * 2 + (int(lane) % 2) * 2;
    const int m = m0 + qi * 8 + fm;
    if (m >= p.M) return;
    const int nc = (p.pos + m + 1) / r;
    const float isc = rsqrt(float(HD));
    for (int j = 0; j < 4; ++j)
        for (int e = 0; e < 2; ++e) {
            const int b = b0 + bj * 32 + j * 8 + fn + e;
            if (b < p.nb) sc[ulong(m) * ulong(p.nb) + ulong(b)] = (b < nc) ? tot[j].thread_elements()[e] * isc : -1.0f;
        }
}

// QSA prefill: attention gather per query (seperti indexed attention mlx-lm) — biaya konstan per token (±2052 kunci terpilih),
// tidak tumbuh dengan panjang konteks. TG = 1 token × 1 head KV: 8 head query (GQA) berbagi kunci terpilih → Q 8×256 = ubin MMA.
// 8 sg = 2 kelompok kunci (kg) × 4 perempat dimensi (dq). Per putaran 16 kunci (kg0: 0–7, kg1: 8–15) dari daftar blok.
// S parsial 4 perempat dijumlah urutan tetap ((p0+p1)+(p2+p3)); softmax online per kg; gabung kg di akhir. grid (M, n_kv), TG 256.
kernel void q4_qsa_gather(device const half* q_buf [[buffer(0)]], device const half* gate_buf [[buffer(1)]],
                          device const half* k_cache [[buffer(2)]], device const half* v_cache [[buffer(3)]],
                          device half* attn_out [[buffer(4)]], constant GQA256Params& p [[buffer(5)]],
                          device const int* lst [[buffer(6)]], device const int* cnt [[buffer(7)]], constant int& lcap [[buffer(8)]],
                          uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half KVs[16 * PF_LD];
    threadgroup float Sx[8 * 64];
    threadgroup float Mx[8], Lx[8];
    threadgroup float Ox[4 * 8 * 64];
    const int m = int(tgp.x), g = int(tgp.y);
    if (m >= p.M) return;
    const int dq = int(sg) & 3, kg = int(sg) >> 2;
    const int qpos = p.pos + m, q_stride = p.n_heads * 256;
    const int n = cnt[m], ntok = n * 4;
    const device int* L = lst + ulong(m) * ulong(lcap);
    const ulong kv_base = ulong(g) * ulong(p.max_seq) * 256UL;
    const float scale_log2e = (1.0f / 16.0f) * LOG2E;
    const int qd = int(lane) / 4;
    const int fm = (qd & 4) + ((int(lane) / 2) % 4), fn = (qd & 2) * 2 + (int(lane) % 2) * 2;

    simdgroup_half8x8 qf[8];
    simdgroup_float8x8 of[8];
    const device half* qsrc = q_buf + ulong(m) * ulong(q_stride) + ulong((g * 8) * 256 + dq * 64);
    for (int i = 0; i < 8; ++i) {
        simdgroup_load(qf[i], qsrc + i * 8, 256);
        of[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    const int crow = int(tid) >> 4, ccol = (int(tid) & 15) << 4;   // 16 baris × 16 potongan 16 half
    threadgroup half4* cdst = (threadgroup half4*)(KVs + crow * PF_LD + ccol);
    float m_r = -1e30f, l_r = 0.0f;
    for (int k0 = 0; k0 < ntok; k0 += 16) {
        const int j = k0 + crow;
        const int t = (j < ntok) ? L[j >> 2] * 4 + (j & 3) : 0;
        const bool tv = j < ntok && t <= qpos;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tv) {
            const device half4* s4 = (const device half4*)(k_cache + kv_base + ulong(t) * 256UL + ulong(ccol));
            cdst[0] = s4[0]; cdst[1] = s4[1]; cdst[2] = s4[2]; cdst[3] = s4[3];
        } else { cdst[0] = half4(0.0h); cdst[1] = half4(0.0h); cdst[2] = half4(0.0h); cdst[3] = half4(0.0h); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 sp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const threadgroup half* kb = KVs + (kg * 8) * PF_LD + dq * 64;
        for (int i = 0; i < 8; ++i) {
            simdgroup_half8x8 kf;
            simdgroup_load(kf, kb + i * 8, PF_LD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(sp, qf[i], kf, sp);
        }
        simdgroup_store(sp, Sx + int(sg) * 64, 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);   // S parsial terlihat; K selesai dibaca
        if (tv) {
            const device half4* s4 = (const device half4*)(v_cache + kv_base + ulong(t) * 256UL + ulong(ccol));
            cdst[0] = s4[0]; cdst[1] = s4[1]; cdst[2] = s4[2]; cdst[3] = s4[3];
        } else { cdst[0] = half4(0.0h); cdst[1] = half4(0.0h); cdst[2] = half4(0.0h); cdst[3] = half4(0.0h); }
        simdgroup_float8x8 a, b, c, d;
        simdgroup_load(a, Sx + (kg * 4 + 0) * 64, 8); simdgroup_load(b, Sx + (kg * 4 + 1) * 64, 8);
        simdgroup_load(c, Sx + (kg * 4 + 2) * 64, 8); simdgroup_load(d, Sx + (kg * 4 + 3) * 64, 8);
        float x[2];
        float bm = -1e30f;
        for (int e = 0; e < 2; ++e) {
            x[e] = (a.thread_elements()[e] + b.thread_elements()[e]) + (c.thread_elements()[e] + d.thread_elements()[e]);
            const int jj = k0 + kg * 8 + fn + e;
            const int tt = (jj < ntok) ? L[jj >> 2] * 4 + (jj & 3) : 0;
            x[e] = (jj < ntok && tt <= qpos) ? x[e] * scale_log2e : -1e30f;
            bm = max(bm, x[e]);
        }
        bm = max(bm, simd_shuffle_xor(bm, 1));
        bm = max(bm, simd_shuffle_xor(bm, 8));
        const float mn = max(m_r, bm), alpha = exp2(m_r - mn);
        float sum = 0.0f;
        for (int e = 0; e < 2; ++e) { x[e] = exp2(x[e] - mn); sum += x[e]; }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 8);
        l_r = l_r * alpha + sum; m_r = mn;
        simdgroup_half8x8 pf;
        pf.thread_elements()[0] = half(x[0]); pf.thread_elements()[1] = half(x[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);   // V terlihat
        const threadgroup half* vb = KVs + (kg * 8) * PF_LD + dq * 64;
        for (int i = 0; i < 8; ++i) {
            of[i].thread_elements()[0] *= alpha;
            of[i].thread_elements()[1] *= alpha;
            simdgroup_half8x8 vf;
            simdgroup_load(vf, vb + i * 8, PF_LD);
            simdgroup_multiply_accumulate(of[i], pf, vf, of[i]);
        }
    }
    // gabung kelompok kunci: kg1 → threadgroup, kg0 menggabung dan menulis keluaran bergerbang
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kg == 1) {
        if (dq == 0) { Mx[fm] = m_r; Lx[fm] = l_r; }
        for (int i = 0; i < 8; ++i)
            for (int e = 0; e < 2; ++e) Ox[(dq * 8 + fm) * 64 + i * 8 + fn + e] = of[i].thread_elements()[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kg != 0) return;
    const float m1 = Mx[fm], l1 = Lx[fm], gm = max(m_r, m1);
    const float w0 = exp2(m_r - gm), w1 = exp2(m1 - gm);
    const float inv = 1.0f / max(l_r * w0 + l1 * w1, 1e-12f);
    const ulong ob = ulong(m) * ulong(q_stride) + ulong((g * 8 + fm) * 256 + dq * 64 + fn);
    for (int i = 0; i < 8; ++i)
        for (int e = 0; e < 2; ++e) {
            const ulong o = ob + ulong(i * 8 + e);
            const float v = (of[i].thread_elements()[e] * w0 + Ox[(dq * 8 + fm) * 64 + i * 8 + fn + e] * w1) * inv;
            const float gt = float(gate_buf[o]);
            attn_out[o] = half(v / (1.0f + exp(-gt)));
        }
}

// ─── 1.8.5.dev7: ubin expert 32 token × 64 fitur (256 thread, 8 sg = 2 paruh token × 4 perempat fitur, tiap sg 16 × 16).
// X di-gather sekali per 64 fitur (t32: per 32). Urutan akumulasi per elemen sama (k naik per 8) → identik bit dengan t32.
// Terukur M=2048 (Qwen4): down 3.35 → 3.63 TFLOPS (default untuk down); gate+up 3.28 → 3.12 (N=512: TG terlalu sedikit,
// tetap t32). Langkah K = 64 (ubin 32×32) diuji dan dibuang: gate+up 2.44, down 2.84 TFLOPS. BIHABA_MOE_SW / BIHABA_MOE_DN.
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_swiglu_t32n64(
    device const half* x [[buffer(0)]], device const int* g_cnt [[buffer(1)]], device const int* g_off [[buffer(2)]],
    device const int* g_pairs [[buffer(3)]], device const int* g_tiles [[buffer(4)]],
    device const uint32_t* wg [[buffer(5)]], device const ushort* sg_a [[buffer(6)]], device const ushort* bg_a [[buffer(7)]],
    device const uint32_t* wu [[buffer(8)]], device const ushort* su_a [[buffer(9)]], device const ushort* bu_a [[buffer(10)]],
    device half* out [[buffer(11)]], constant MoEProjParams& p [[buffer(12)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    constexpr int XS = 40, WS = 40;
    threadgroup half Xs[32 * XS], Wg[64 * WS], Wu[64 * WS];
    threadgroup float Cg[8 * 4 * 64], Cu[8 * 4 * 64];
    const int ti = int(tgp.y);
    if (ti >= g_tiles[0]) return;
    const int packed = g_tiles[1 + ti];
    const int ei = packed >> 16, t0 = packed & 0xFFFF;
    const int Mt = min(32, g_cnt[ei] - t0);
    device const int* pairs = g_pairs + g_off[ei] + t0;
    const int K = p.K, N = p.N, gsh = p.gs_shift, KG = K >> gsh;
    const int row_base = int(tgp.x) * 64;
    if (row_base >= N) return;

    const int xr = int(tid) >> 3, xc = (int(tid) & 7) * 4;   // 32 baris × 8 potongan half4
    const bool xok = xr < Mt;
    const device half* xrow = x + (xok ? (pairs[xr] / p.top_k) : 0) * K;
    threadgroup half* xd = Xs + xr * XS + xc;

    const int wl = int(tid) >> 2, wc = (int(tid) & 3) * 8;
    const int wr = min(row_base + wl, N - 1);
    const ulong e = ulong(ei);
    device const uint32_t* wge = wg + e * p.stride_w + ulong(wr) * ulong(K >> 3);
    device const uint32_t* wue = wu + e * p.stride_w + ulong(wr) * ulong(K >> 3);
    device const ushort* sge = sg_a + e * p.stride_s + ulong(wr) * ulong(KG);
    device const ushort* bge = bg_a + e * p.stride_s + ulong(wr) * ulong(KG);
    device const ushort* sue = su_a + e * p.stride_s + ulong(wr) * ulong(KG);
    device const ushort* bue = bu_a + e * p.stride_s + ulong(wr) * ulong(KG);
    threadgroup half* wgd = Wg + wl * WS + wc;
    threadgroup half* wud = Wu + wl * WS + wc;

    simdgroup_float8x8 g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), g01 = g00, g10 = g00, g11 = g00;
    simdgroup_float8x8 u00 = g00, u01 = g00, u10 = g00, u11 = g00;
    const int sm = int(sg) >> 2, sn = int(sg) & 3;     // 2 paruh token × 4 perempat baris (tiap sg 16 × 16)
    const threadgroup half* bg0 = Wg + (sn * 16) * WS;
    const threadgroup half* bg1 = Wg + (sn * 16 + 8) * WS;
    const threadgroup half* bu0 = Wu + (sn * 16) * WS;
    const threadgroup half* bu1 = Wu + (sn * 16 + 8) * WS;
    const threadgroup half* xa = Xs + (sm * 16) * XS;

    for (int k0 = 0; k0 < K; k0 += 32) {
        *((threadgroup half4*)xd)       = xok ? *((const device half4*)(xrow + k0 + xc))     : half4(0.0h);
        const int wi = (k0 + wc) >> 3, g = (k0 + wc) >> gsh;
        const half2 hsg = half2(load_sb_h(sge, ulong(g))), hbg = half2(load_sb_h(bge, ulong(g)));
        const half2 hsu = half2(load_sb_h(sue, ulong(g))), hbu = half2(load_sb_h(bue, ulong(g)));
        dequant_4bit_to_tg(wge[wi], hsg, hbg, wgd);
        dequant_4bit_to_tg(wue[wi], hsu, hbu, wud);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, xa + kk, XS);
            simdgroup_load(a1, xa + 8 * XS + kk, XS);
            simdgroup_load(b0, bg0 + kk, WS, ulong2(0, 0), true);
            simdgroup_load(b1, bg1 + kk, WS, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(g00, a0, b0, g00); simdgroup_multiply_accumulate(g01, a0, b1, g01);
            simdgroup_multiply_accumulate(g10, a1, b0, g10); simdgroup_multiply_accumulate(g11, a1, b1, g11);
            simdgroup_load(b0, bu0 + kk, WS, ulong2(0, 0), true);
            simdgroup_load(b1, bu1 + kk, WS, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(u00, a0, b0, u00); simdgroup_multiply_accumulate(u01, a0, b1, u01);
            simdgroup_multiply_accumulate(u10, a1, b0, u10); simdgroup_multiply_accumulate(u11, a1, b1, u11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* gb = Cg + int(sg) * 256;
    threadgroup float* ub = Cu + int(sg) * 256;
    simdgroup_store(g00, gb, 8); simdgroup_store(g01, gb + 64, 8); simdgroup_store(g10, gb + 128, 8); simdgroup_store(g11, gb + 192, 8);
    simdgroup_store(u00, ub, 8); simdgroup_store(u01, ub + 64, 8); simdgroup_store(u10, ub + 128, 8); simdgroup_store(u11, ub + 192, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int q = 0; q < 8; ++q) {
        const int idx = int(lane) * 8 + q, tt = idx >> 6, e8 = idx & 63;
        const int mi = sm * 16 + (tt >> 1) * 8 + (e8 >> 3);
        const int col = row_base + sn * 16 + (tt & 1) * 8 + (e8 & 7);
        if (mi < Mt && col < N) {
            const float gv = gb[idx];
            out[pairs[mi] * N + col] = half((gv / (1.0f + exp(-gv))) * ub[idx]);
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_down_t32n64(
    device const half* moe_h [[buffer(0)]], device const int* g_cnt [[buffer(1)]], device const int* g_off [[buffer(2)]],
    device const int* g_pairs [[buffer(3)]], device const int* g_tiles [[buffer(4)]],
    device const uint32_t* wd [[buffer(5)]], device const ushort* sd [[buffer(6)]], device const ushort* bd [[buffer(7)]],
    device half* moe_out [[buffer(8)]], constant MoEProjParams& p [[buffer(9)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    constexpr int XS = 40, WS = 40;
    threadgroup half Xs[32 * XS], Wd[64 * WS];
    threadgroup float Cs[8 * 4 * 64];
    const int ti = int(tgp.y);
    if (ti >= g_tiles[0]) return;
    const int packed = g_tiles[1 + ti];
    const int ei = packed >> 16, t0 = packed & 0xFFFF;
    const int Mt = min(32, g_cnt[ei] - t0);
    device const int* pairs = g_pairs + g_off[ei] + t0;
    const int K = p.K, N = p.N, gsh = p.gs_shift, KG = K >> gsh;
    const int row_base = int(tgp.x) * 64;
    if (row_base >= N) return;

    const int xr = int(tid) >> 3, xc = (int(tid) & 7) * 4;   // 32 baris × 8 potongan half4
    const bool xok = xr < Mt;
    const device half* xrow = moe_h + (xok ? pairs[xr] : 0) * K;
    threadgroup half* xd = Xs + xr * XS + xc;

    const int wl = int(tid) >> 2, wc = (int(tid) & 3) * 8;
    const int wr = min(row_base + wl, N - 1);
    const ulong e = ulong(ei);
    device const uint32_t* wde = wd + e * p.stride_w + ulong(wr) * ulong(K >> 3);
    device const ushort* sde = sd + e * p.stride_s + ulong(wr) * ulong(KG);
    device const ushort* bde = bd + e * p.stride_s + ulong(wr) * ulong(KG);
    threadgroup half* wdd = Wd + wl * WS + wc;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), c01 = c00, c10 = c00, c11 = c00;
    const int sm = int(sg) >> 2, sn = int(sg) & 3;     // 2 paruh token × 4 perempat baris (tiap sg 16 × 16)
    const threadgroup half* b0p = Wd + (sn * 16) * WS;
    const threadgroup half* b1p = Wd + (sn * 16 + 8) * WS;
    const threadgroup half* xa = Xs + (sm * 16) * XS;
    for (int k0 = 0; k0 < K; k0 += 32) {
        *((threadgroup half4*)xd)       = xok ? *((const device half4*)(xrow + k0 + xc))     : half4(0.0h);
        const int wi = (k0 + wc) >> 3, g = (k0 + wc) >> gsh;
        const half2 hs = half2(load_sb_h(sde, ulong(g))), hb = half2(load_sb_h(bde, ulong(g)));
        dequant_4bit_to_tg(wde[wi], hs, hb, wdd);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, xa + kk, XS);
            simdgroup_load(a1, xa + 8 * XS + kk, XS);
            simdgroup_load(b0, b0p + kk, WS, ulong2(0, 0), true);
            simdgroup_load(b1, b1p + kk, WS, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00); simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10); simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* cb = Cs + int(sg) * 256;
    simdgroup_store(c00, cb, 8); simdgroup_store(c01, cb + 64, 8); simdgroup_store(c10, cb + 128, 8); simdgroup_store(c11, cb + 192, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int q = 0; q < 8; ++q) {
        const int idx = int(lane) * 8 + q, tt = idx >> 6, e8 = idx & 63;
        const int mi = sm * 16 + (tt >> 1) * 8 + (e8 >> 3);
        const int col = row_base + sn * 16 + (tt & 1) * 8 + (e8 & 7);
        if (mi < Mt && col < N) moe_out[pairs[mi] * N + col] = half(cb[idx]);
    }
}

// ════════════════════════════════════════════════════════════════════════════════════════════════════════
// Bihaba engine: dense BF16 weights from KISI files (no quantisation), half output like the quantised kernels.
// Weights are read as bf16 (upper 16 bits of f32) and widened in registers; accumulation in f32.
struct KisiDenseParams { int M, K, N, add_res; };

// Matvec, M ≤ 8 rows (decode, speculative verify). grid (⌈N/8⌉, ⌈M/8⌉), TG 256: 1 simdgroup = 1 output row × 8 tokens.
kernel void kisi_dmv_bf16_h(device const half* x [[buffer(0)]], device const ushort* w [[buffer(1)]], device half* out [[buffer(4)]],
                            constant KisiDenseParams& p [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int n = int(tg.x) * 8 + int(sg), m0 = int(tg.y) * 8, K = p.K;
    if (n >= p.N) return;
    const int mc = min(8, p.M - m0);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const device ushort4* wr = (const device ushort4*)(w + ulong(n) * ulong(K));
    for (int k4 = int(lane); k4 < (K >> 2); k4 += 32) {
        const ushort4 wb = wr[k4];
        const float4 wf = float4(as_type<float>(uint(wb.x) << 16), as_type<float>(uint(wb.y) << 16),
                                 as_type<float>(uint(wb.z) << 16), as_type<float>(uint(wb.w) << 16));
        for (int mm = 0; mm < mc; ++mm)
            acc[mm] += dot(float4(((const device half4*)(x + ulong(m0 + mm) * ulong(K)))[k4]), wf);
    }
    for (int mm = 0; mm < mc; ++mm) {
        const float t = simd_sum(acc[mm]);
        if (lane == 0) {
            device half* o = out + ulong(m0 + mm) * ulong(p.N) + ulong(n);
            *o = half(p.add_res ? float(*o) + t : t);
        }
    }
}

inline void kisi_dm_store(simdgroup_float8x8 c, int r0, int c0, int M, int N, device half* C, int fm, int fn, int add) {
    const int r = r0 + fm;
    if (r >= M) return;
    for (int e = 0; e < 2; ++e) {
        const int col = c0 + fn + e;
        if (col < N) {
            const float v = c.thread_elements()[e];
            device half* o = C + long(r) * N + col;
            *o = half(add ? float(*o) + v : v);
        }
    }
}
// GEMM, M > 8 rows (prefill): MMA 64×64 tiles, same structure as q4_dmm_bf16 (bf16 → half in threadgroup memory).
[[max_total_threads_per_threadgroup(128)]]
kernel void kisi_dmm_bf16_h(device const half* A [[buffer(0)]], device const ushort* W [[buffer(1)]], device half* C [[buffer(4)]],
                            constant KisiDenseParams& p [[buffer(5)]],
                            uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half As[64 * Q4_DM_LD], Ws[64 * Q4_DM_LD];
    const int n0 = int(tgp.x) * 64, m0 = int(tgp.y) * 64;
    const int rowsA = min(64, p.M - m0), rowsW = min(64, p.N - n0);
    const device half* Ab = A + long(m0) * p.K;
    const device ushort* Wb = W + long(n0) * p.K;
    const int sm = int(sg) >> 1, sn = int(sg) & 1;
    const threadgroup half* ap = As + (sm * 32) * Q4_DM_LD;
    const threadgroup half* bp = Ws + (sn * 32) * Q4_DM_LD;
    simdgroup_float8x8 c[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) c[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const bool act = sm * 32 < rowsA && sn * 32 < rowsW;
    const int lr = int(tid) >> 1, lk = (int(tid) & 1) * 8;
    threadgroup half4* da = (threadgroup half4*)(As + lr * Q4_DM_LD + lk);
    threadgroup half4* dw = (threadgroup half4*)(Ws + lr * Q4_DM_LD + lk);
    half4 a0, a1, w0, w1;
    q4_dm_fetch_a(Ab, p.K, rowsA, p.K, 0, lr, lk, a0, a1);
    q4_dm_fetch_w(Wb, p.K, rowsW, p.K, 0, lr, lk, w0, w1);
    for (int k0 = 0; k0 < p.K; k0 += 16) {
        da[0] = a0; da[1] = a1; dw[0] = w0; dw[1] = w1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + 16 < p.K) {
            q4_dm_fetch_a(Ab, p.K, rowsA, p.K, k0 + 16, lr, lk, a0, a1);
            q4_dm_fetch_w(Wb, p.K, rowsW, p.K, k0 + 16, lr, lk, w0, w1);
        }
        if (act) {
            #pragma unroll
            for (int kk = 0; kk < 16; kk += 8) {
                simdgroup_half8x8 x[4], y[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    simdgroup_load(x[i], ap + i * 8 * Q4_DM_LD + kk, Q4_DM_LD);
                    simdgroup_load(y[i], bp + i * 8 * Q4_DM_LD + kk, Q4_DM_LD, ulong2(0, 0), true);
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
        for (int j = 0; j < 4; ++j) kisi_dm_store(c[i][j], mr + i * 8, nc + j * 8, p.M, p.N, C, fm, fn, p.add_res);
}

// Embedding lookup from a dense BF16 table [vocab, D] → half rows. grid (D, M).
kernel void kisi_embed_bf16(device const int* tok_ids [[buffer(0)]], device const ushort* w [[buffer(1)]], device half* out [[buffer(4)]],
                            constant int& D [[buffer(5)]], uint2 gid [[thread_position_in_grid]])
{
    const int d = int(gid.x), m = int(gid.y);
    if (d >= D) return;
    out[ulong(m) * ulong(D) + ulong(d)] = half(as_type<float>(uint(w[ulong(tok_ids[m]) * ulong(D) + ulong(d)]) << 16));
}

// SwiGLU for dense FFN weights: out = silu(g) · u, element-wise over [M, N] (half in, half out, f32 math).
kernel void kisi_silu_mul(device const half* g [[buffer(0)]], device const half* u [[buffer(1)]], device half* out [[buffer(2)]],
                          constant int& n [[buffer(3)]], uint gid [[thread_position_in_grid]])
{
    if (int(gid) >= n) return;
    const float a = float(g[gid]);
    out[gid] = half(a / (1.0f + exp(-a)) * float(u[gid]));
}

// ─── Bihaba Fase 1: RMSNorm difusi ke SwiGLU FFN (decode M = 1, 4-bit w16) — menghapus satu barrier per lapis ───
// Setiap threadgroup (128 thread) menghitung ulang 1/rms dari baris residual x dengan URUTAN PENJUMLAHAN yang sama
// persis dengan rms_norm (256 thread: thread v menjumlah half4 v, v+256, …; simd_sum per simdgroup; simd_sum 8 parsial).
// Thread t memerankan thread virtual t dan t+128, dengan lane yang sama → parsial, 1/rms dan nilai ternormalisasi
// half(x·inv·w) identik bit dengan jalur rms_norm → b_xn. Lalu perkalian bobot sama dengan dense_swiglu_4b_m1w,
// tetapi x dibaca dari memori threadgroup (nilai sama). Memori threadgroup dipesan host = dim × 2 byte (≤ 16 KiB).
// Percobaan 1 (16 KiB tetap, 4 baris/threadgroup): identik bit, tetapi decode 342,5 → 278,8 tok/s (okupansi rendah).
inline float dot_4bit_word_tg(const uint32_t wv, const half2 hs, const half2 hb, const threadgroup half4* xp) {
    const half2 c1024 = half2(1024.0h);
    const half4 lo = xp[0], hi = xp[1];
    half2 acc = half2(lo.x, hi.x) * fma(hs, as_type<half2>(( wv        & 0x000F000Fu) | 0x64006400u) - c1024, hb);
    acc = fma(half2(lo.y, hi.y),    fma(hs, as_type<half2>(((wv >> 4)  & 0x000F000Fu) | 0x64006400u) - c1024, hb), acc);
    acc = fma(half2(lo.z, hi.z),    fma(hs, as_type<half2>(((wv >> 8)  & 0x000F000Fu) | 0x64006400u) - c1024, hb), acc);
    acc = fma(half2(lo.w, hi.w),    fma(hs, as_type<half2>(((wv >> 12) & 0x000F000Fu) | 0x64006400u) - c1024, hb), acc);
    return float(acc.x) + float(acc.y);
}

kernel void dense_swiglu_4b_m1w_norm(device const half* x [[buffer(0)]],
    device const uint32_t* wg [[buffer(1)]], device const ushort* sg_a [[buffer(2)]], device const ushort* bg_a [[buffer(3)]],
    device const uint32_t* wu [[buffer(4)]], device const ushort* su_a [[buffer(5)]], device const ushort* bu_a [[buffer(6)]],
    device half* out [[buffer(7)]], constant QMVMultiParams& p [[buffer(8)]],
    device const half* nw [[buffer(9)]], constant NormParams& np [[buffer(10)]],
    threadgroup half4* xs4 [[threadgroup(0)]],          // dim × 2 byte (dipesan host sesuai dim: okupansi tetap tinggi)
    uint tg_x [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float partial[8];
    const int tid = int(sg) * 32 + int(lane);
    const int d4 = np.dim >> 2;
    const device half4* xm = (const device half4*)x;
    float s0 = 0.0f, s1 = 0.0f;
    for (int i = tid; i < d4; i += 256) { float4 v = float4(xm[i]); s0 += dot(v, v); }
    for (int i = tid + 128; i < d4; i += 256) { float4 v = float4(xm[i]); s1 += dot(v, v); }
    s0 = simd_sum(s0); s1 = simd_sum(s1);
    if (lane == 0) { partial[sg] = s0; partial[sg + 4] = s1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float total = simd_sum((lane < 8) ? partial[lane] : 0.0f);
        if (lane == 0) partial[0] = rsqrt(total / float(np.dim) + np.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = partial[0];
    const device half4* wm = (const device half4*)nw;
    for (int i = tid; i < d4; i += 128) xs4[i] = half4(float4(xm[i]) * inv * float4(wm[i]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 16 baris per threadgroup (4 per simdgroup): pembuka norm dibagi ke lebih banyak baris. Hitungan per baris sama
    // persis dengan dense_swiglu_4b_m1w (identik bit).
    const int K = p.K, N = p.N, gsh = p.gs_shift;
    const ulong kw = ulong(K >> 3), kg = ulong(K >> gsh);
    for (int r = 0; r < 4; ++r) {
        const int row = int(tg_x) * 16 + int(sg) * 4 + r;
        if (row >= N) break;
        const ulong wo = ulong(row) * kw, so = ulong(row) * kg;
        float ag0 = 0.0f, au0 = 0.0f;
        for (int k0 = 0; k0 < K; k0 += 1024) {
            const int gk = k0 + int(lane) * 32;
            if (gk >= K) break;
            const int wi = gk >> 3, g = gk >> gsh;
            const uint4 gv = *((const device uint4*)(wg + wo + wi));
            const uint4 uv = *((const device uint4*)(wu + wo + wi));
            const half2 hsg = half2(load_sb_h(sg_a, so + g)), hbg = half2(load_sb_h(bg_a, so + g));
            const half2 hsu = half2(load_sb_h(su_a, so + g)), hbu = half2(load_sb_h(bu_a, so + g));
            const threadgroup half4* xp = xs4 + (gk >> 2);
            ag0 += dot_4bit_word_tg(gv.x, hsg, hbg, xp) + dot_4bit_word_tg(gv.y, hsg, hbg, xp + 2)
                 + dot_4bit_word_tg(gv.z, hsg, hbg, xp + 4) + dot_4bit_word_tg(gv.w, hsg, hbg, xp + 6);
            au0 += dot_4bit_word_tg(uv.x, hsu, hbu, xp) + dot_4bit_word_tg(uv.y, hsu, hbu, xp + 2)
                 + dot_4bit_word_tg(uv.z, hsu, hbu, xp + 4) + dot_4bit_word_tg(uv.w, hsu, hbu, xp + 6);
        }
        const float gsum = simd_sum(ag0), usum = simd_sum(au0);
        if (lane == 0) out[row] = half((gsum / (1.0f + exp(-gsum))) * usum);
    }
}
