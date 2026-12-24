// ============================================================================
// DBagah: draft model untuk bihaba-qwen35 (bobot DFlash 2, Inco AI, Apache-2.0)
// Created by Boy Barley from Bihaba (Team Pasai Aceh)
//
// Hanya kernel yang belum dimiliki engine: proyeksi 4-bit, SwiGLU, lm_head dan top-k memakai kernel qwen35 apa adanya.
// Aliran residual draft model disimpan fp32; masukan proyeksi (sudah dinormalkan) fp16.
// ============================================================================
#include <metal_stdlib>
using namespace metal;

struct DbTapP   { int M, dim, slot0, ring, n_tap, j; };
struct DbNormP  { int M, dim; float eps; };
struct DbDenseP { int M, K, N; };
struct DbConvP  { int M, dim, G, side; };
struct DbRopeP  { int M, nh, pos, slot0, ring, mode; float eps; };   // mode 0: Q  1: K (norm + rope)  2: V (salin)
struct DbAttnP  { int M, nh, nkv, lo, end, ring, window; };

// Residual target sesudah layer tertentu -> ring [slot][n_tap][dim] x 1/16. fc tidak punya bias dan diikuti RMSNorm, jadi
// skala tetap ini hilang lagi; gunanya ruang untuk aktivasi besar di fp16.
kernel void db_tap(device const half* x [[buffer(0)]], device half* tap [[buffer(1)]], constant DbTapP& p [[buffer(2)]],
                   uint2 gid [[thread_position_in_grid]])
{
    const int m = int(gid.y), d4 = int(gid.x), s = (p.slot0 + m) % p.ring;
    ((device half4*)(tap + (ulong(s) * ulong(p.n_tap) + ulong(p.j)) * ulong(p.dim)))[d4] =
        ((device const half4*)(x + ulong(m) * ulong(p.dim)))[d4] * 0.0625h;
}

kernel void db_res_init(device const half* x [[buffer(0)]], device float* r [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    ((device float4*)r)[i] = float4(((device const half4*)x)[i]);
}

// RMSNorm: masukan fp32, keluaran fp16. grid (M), 256 thread.
kernel void db_norm(device const float* x [[buffer(0)]], device const half* w [[buffer(1)]], device half* out [[buffer(2)]],
                    constant DbNormP& p [[buffer(3)]], uint tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[8];
    const int d4 = p.dim >> 2;
    device const float4* xm = (device const float4*)(x + ulong(tg) * ulong(p.dim));
    float ss = 0.0f;
    for (int i = int(tid); i < d4; i += 256) ss += dot(xm[i], xm[i]);
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float r = rsqrt(tot / float(p.dim) + p.eps);
    device half4* om = (device half4*)(out + ulong(tg) * ulong(p.dim));
    for (int i = int(tid); i < d4; i += 256) om[i] = half4(xm[i] * r * float4(((device const half4*)w)[i]));
}

// Proyeksi padat fp16 -> fp32 untuk M <= 8 baris (koefisien konvolusi, proyeksi selector). Satu simdgroup per baris W.
kernel void db_dense(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]], device float* out [[buffer(2)]],
                     constant DbDenseP& p [[buffer(3)]], uint tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int n = int(tg) * 8 + int(sg);
    if (n >= p.N) return;
    const int k4 = p.K >> 2;
    device const half4* wr = (device const half4*)(w + ulong(n) * ulong(p.K));
    device const half4* xr = (device const half4*)x;
    float a[8];
    for (int m = 0; m < 8; ++m) a[m] = 0.0f;
    for (int i = int(lane); i < k4; i += 32) {
        const float4 v = float4(wr[i]);
        for (int m = 0; m < p.M; ++m) a[m] += dot(v, float4(xr[m * k4 + i]));
    }
    for (int m = 0; m < p.M; ++m) {
        const float s = simd_sum(a[m]);
        if (lane == 0) out[ulong(m) * ulong(p.N) + ulong(n)] = s;
    }
}

// Konvolusi dinamis dua ketuk antarposisi di dalam blok. Koefisien = basis per kanal + koreksi per grup 16 kanal.
// Baris 0 (token jangkar) tidak punya pendahulu. db_conv_in: masukan sub-layer; db_conv_out: keluarannya, langsung
// dijumlahkan ke residual fp32.
inline float4 db_conv(device const half* x, device const half* base, device const float* co, DbConvP p, int m, int d4) {
    const int g = d4 >> 2;
    device const half4* b = (device const half4*)(base + ulong(p.side * 2) * ulong(p.dim));
    device const float* c = co + ulong(m) * ulong(4 * p.G) + ulong(p.side * 2 * p.G);
    device const half4* xr = (device const half4*)x;
    const int q = p.dim >> 2;
    float4 v = (float4(b[d4]) + c[g]) * float4(xr[m * q + d4]);
    if (m > 0) v += (float4(b[q + d4]) + c[p.G + g]) * float4(xr[(m - 1) * q + d4]);
    return v;
}
kernel void db_conv_in(device const half* x [[buffer(0)]], device const half* base [[buffer(1)]], device const float* co [[buffer(2)]],
                       device half* out [[buffer(3)]], constant DbConvP& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]])
{
    const int d4 = int(gid.x), m = int(gid.y);
    ((device half4*)out)[m * (p.dim >> 2) + d4] = half4(db_conv(x, base, co, p, m, d4));
}
kernel void db_conv_out(device const half* x [[buffer(0)]], device const half* base [[buffer(1)]], device const float* co [[buffer(2)]],
                        device float* res [[buffer(3)]], constant DbConvP& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]])
{
    const int d4 = int(gid.x), m = int(gid.y);
    ((device float4*)res)[m * (p.dim >> 2) + d4] += db_conv(x, base, co, p, m, d4);
}

// Q: [M][nh*128] -> norm per head + RoPE -> [M][nh][128].  K dan V -> [kv][slot][128] (ring konteks atau blok).
// grid (nh, M), 32 thread: lane i memegang dimensi 4i..4i+3; pasangan RoPE (d, d + 64) ada di lane i ^ 16.
kernel void db_head(device const half* in [[buffer(0)]], device const half* wn [[buffer(1)]], device half* out [[buffer(2)]],
                    device const float* inv [[buffer(3)]], constant DbRopeP& p [[buffer(4)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    const int h = int(tg.x), m = int(tg.y);
    float4 v = float4(((device const half4*)in)[(m * p.nh + h) * 32 + int(lane)]);
    if (p.mode != 2) {
        const float ss = simd_sum(dot(v, v));
        v = v * rsqrt(ss / 128.0f + p.eps) * float4(((device const half4*)wn)[lane]);
        const float4 o = simd_shuffle(v, ushort(lane ^ 16u));
        const float4 a = float(p.pos + m) * ((device const float4*)inv)[lane & 15u];
        const float4 c = precise::cos(a), s = precise::sin(a);
        v = lane < 16u ? v * c - o * s : v * c + o * s;
    }
    const ulong at = p.mode == 0 ? ulong(m * p.nh + h) : ulong(h) * ulong(p.ring) + ulong((p.slot0 + m) % p.ring);
    ((device half4*)out)[at * 32 + lane] = half4(v);
}

// Attention blok (dua arah) atas konteks berjendela + blok itu sendiri. grid (head, baris), 256 thread: tiap simdgroup
// mengambil satu dari delapan kunci berurutan, softmax berjalan per simdgroup, lalu delapan hasil digabung.
kernel void db_attn(device const half* q [[buffer(0)]], device const half* kc [[buffer(1)]], device const half* vc [[buffer(2)]],
                    device const half* kb [[buffer(3)]], device const half* vb [[buffer(4)]], device half* out [[buffer(5)]],
                    constant DbAttnP& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 t_o[8 * 32];
    threadgroup float t_mx[8], t_sm[8];
    const int h = int(tg.x), m = int(tg.y), kv = h / (p.nh / p.nkv);
    const float4 qv = float4(((device const half4*)q)[(m * p.nh + h) * 32 + int(lane)]) * 0.08838834764831845f;
    const int lo = max(p.lo, p.end + m - (p.window - 1)), nc = max(0, p.end - lo), tot = nc + p.M, s0 = lo % p.ring;
    device const half4* kcr = (device const half4*)(kc + ulong(kv) * ulong(p.ring) * 128);
    device const half4* vcr = (device const half4*)(vc + ulong(kv) * ulong(p.ring) * 128);
    device const half4* kbr = (device const half4*)(kb + ulong(kv) * ulong(p.M) * 128);
    device const half4* vbr = (device const half4*)(vb + ulong(kv) * ulong(p.M) * 128);
    float4 o = float4(0.0f);
    float mx = -1e30f, sm = 0.0f;
    for (int i = int(sg); i < tot; i += 8) {
        int s = s0 + i;
        if (s >= p.ring) s -= p.ring;
        const bool ctx = i < nc;
        const int at = (ctx ? s : i - nc) * 32 + int(lane);
        const float4 k = float4(ctx ? kcr[at] : kbr[at]), v = float4(ctx ? vcr[at] : vbr[at]);
        const float sc = simd_sum(dot(qv, k)), nm = max(mx, sc);
        const float f = exp(max(mx - nm, -80.0f)), e = exp(max(sc - nm, -80.0f));
        o = o * f + v * e;
        sm = sm * f + e;
        mx = nm;
    }
    t_o[sg * 32 + lane] = o;
    if (lane == 0) { t_mx[sg] = mx; t_sm[sg] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    float top = t_mx[0];
    for (int i = 1; i < 8; ++i) top = max(top, t_mx[i]);
    float4 r = float4(0.0f);
    float z = 0.0f;
    for (int i = 0; i < 8; ++i) {
        const float f = exp(max(t_mx[i] - top, -80.0f));
        r += t_o[i * 32 + int(lane)] * f;
        z += t_sm[i] * f;
    }
    ((device half4*)out)[(m * p.nh + h) * 32 + int(lane)] = half4(r / z);
}
