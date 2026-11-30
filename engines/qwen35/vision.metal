// bihaba-serve — kernel vision tower Qwen3.5 (ViT Qwen3-VL), tahap V2 (Created by Boy Barley, Bihaba — Team Pasai Aceh)
// Terpisah dari kernels.metal: jalur teks tidak tersentuh. Bobot fp16 (dikonversi dari bf16 saat muat), akumulasi float,
// aliran residual float32. Urutan perhitungan mengikuti mlx-vlm qwen3_vl/vision.py.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant int EPI [[function_constant(0)]];
// EPI 0: Cf = acc + bias           (float)
// EPI 1: Ch = gelu_tanh(acc + bias) (half)   — MLP blok ViT
// EPI 2: Ch = gelu_erf(acc + bias)  (half)   — merger (nn.GELU eksak)
// EPI 3: Cf += acc + bias          (float)  — residual
// EPI 4: Cf = acc * alpha          (float)  — skor atensi
// EPI 5: Ch = acc + bias           (half)

struct VisGemmP {
    int M, N, K, lda, ldw, ldc;
    long sA, sW, sC;      // langkah per batch (grid z), dalam elemen
    float alpha;
    int has_bias;
};

inline float vis_erf(float x) {   // Abramowitz–Stegun 7.1.26, galat maks 1.5e-7
    const float s = x < 0.0f ? -1.0f : 1.0f;
    x = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * x);
    const float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-x * x);
    return s * y;
}
inline float vis_gelu_tanh(float x) { return 0.5f * x * (1.0f + precise::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x))); }
inline float vis_gelu_erf(float x)  { return 0.5f * x * (1.0f + vis_erf(x * 0.7071067811865476f)); }

// C[M,N] = A[M,K] · W[N,K]^T ; ubin 32×64, BK 32, 4 simdgroup (16×32 masing-masing), batas M/N/K diisi nol.
constant constexpr int VG_LD = 40;
[[max_total_threads_per_threadgroup(128)]]
kernel void vis_gemm(device const half* A [[buffer(0)]], device const half* W [[buffer(1)]],
                     device const half* bias [[buffer(2)]], device float* Cf [[buffer(3)]], device half* Ch [[buffer(4)]],
                     constant VisGemmP& p [[buffer(5)]],
                     uint3 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half As[32 * VG_LD], Ws[64 * VG_LD];
    threadgroup float Cs[4 * 64];
    const int n0 = int(tgp.x) * 64, m0 = int(tgp.y) * 32, z = int(tgp.z);
    const device half* Ab = A + long(z) * p.sA;
    const device half* Wb = W + long(z) * p.sW;
    const int sm = int(sg) >> 1, sn = int(sg) & 1;
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), c01 = c00, c02 = c00, c03 = c00;
    simdgroup_float8x8 c10 = c00, c11 = c00, c12 = c00, c13 = c00;
    const int ar = int(tid) >> 2, ak = (int(tid) & 3) * 8;      // A: 32 baris × 32 k, 8 per thread
    const int wr = int(tid) >> 1, wk = (int(tid) & 1) * 16;     // W: 64 baris × 32 k, 16 per thread
    for (int k0 = 0; k0 < p.K; k0 += 32) {
        {
            const int m = m0 + ar;
            for (int i = 0; i < 8; ++i) {
                const int k = k0 + ak + i;
                As[ar * VG_LD + ak + i] = (m < p.M && k < p.K) ? Ab[long(m) * p.lda + k] : half(0.0h);
            }
            const int n = n0 + wr;
            for (int i = 0; i < 16; ++i) {
                const int k = k0 + wk + i;
                Ws[wr * VG_LD + wk + i] = (n < p.N && k < p.K) ? Wb[long(n) * p.ldw + k] : half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const threadgroup half* ap = As + (sm * 16) * VG_LD;
        const threadgroup half* bp = Ws + (sn * 32) * VG_LD;
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, ap + kk, VG_LD);
            simdgroup_load(a1, ap + 8 * VG_LD + kk, VG_LD);
            simdgroup_load(b0, bp + kk, VG_LD, ulong2(0, 0), true);
            simdgroup_load(b1, bp + 8 * VG_LD + kk, VG_LD, ulong2(0, 0), true);
            simdgroup_load(b2, bp + 16 * VG_LD + kk, VG_LD, ulong2(0, 0), true);
            simdgroup_load(b3, bp + 24 * VG_LD + kk, VG_LD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00); simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c02, a0, b2, c02); simdgroup_multiply_accumulate(c03, a0, b3, c03);
            simdgroup_multiply_accumulate(c10, a1, b0, c10); simdgroup_multiply_accumulate(c11, a1, b1, c11);
            simdgroup_multiply_accumulate(c12, a1, b2, c12); simdgroup_multiply_accumulate(c13, a1, b3, c13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* cb = Cs + int(sg) * 64;
    device float* Cfb = Cf + long(z) * p.sC;
    device half* Chb = Ch + long(z) * p.sC;
    for (int blk = 0; blk < 8; ++blk) {
        const int bi = blk >> 2, bj = blk & 3;
        switch (blk) {
            case 0: simdgroup_store(c00, cb, 8); break; case 1: simdgroup_store(c01, cb, 8); break;
            case 2: simdgroup_store(c02, cb, 8); break; case 3: simdgroup_store(c03, cb, 8); break;
            case 4: simdgroup_store(c10, cb, 8); break; case 5: simdgroup_store(c11, cb, 8); break;
            case 6: simdgroup_store(c12, cb, 8); break; default: simdgroup_store(c13, cb, 8); break;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int q = 0; q < 2; ++q) {
            const int e = int(lane) * 2 + q;
            const int m = m0 + sm * 16 + bi * 8 + (e >> 3);
            const int n = n0 + sn * 32 + bj * 8 + (e & 7);
            if (m < p.M && n < p.N) {
                const float acc = cb[e];
                const float b = p.has_bias ? float(bias[n]) : 0.0f;
                const long o = long(m) * p.ldc + n;
                if (EPI == 0)      Cfb[o] = acc + b;
                else if (EPI == 1) Chb[o] = half(vis_gelu_tanh(acc + b));
                else if (EPI == 2) Chb[o] = half(vis_gelu_erf(acc + b));
                else if (EPI == 3) Cfb[o] += acc + b;
                else if (EPI == 4) Cfb[o] = acc * p.alpha;
                else               Chb[o] = half(acc + b);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// LayerNorm per baris (float masuk → half keluar), eps 1e-6, dua lintasan (rerata lalu varians).
kernel void vis_layernorm(device const float* x [[buffer(0)]], device const half* w [[buffer(1)]], device const half* b [[buffer(2)]],
                          device half* y [[buffer(3)]], constant int& D [[buffer(4)]],
                          uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                          uint ntg [[threads_per_threadgroup]])
{
    threadgroup float red[32];
    const device float* xr = x + long(row) * D;
    float s = 0.0f;
    for (int i = int(tid); i < D; i += int(ntg)) s += xr[i];
    s = simd_sum(s);
    if (lane == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int nsg = int(ntg) / 32;
    float tot = 0.0f;
    for (int i = 0; i < nsg; ++i) tot += red[i];
    const float mean = tot / float(D);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v = 0.0f;
    for (int i = int(tid); i < D; i += int(ntg)) { const float d = xr[i] - mean; v += d * d; }
    v = simd_sum(v);
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float vt = 0.0f;
    for (int i = 0; i < nsg; ++i) vt += red[i];
    const float inv = rsqrt(vt / float(D) + 1e-6f);
    device half* yr = y + long(row) * D;
    for (int i = int(tid); i < D; i += int(ntg)) yr[i] = half((xr[i] - mean) * inv * float(w[i]) + float(b[i]));
}

// qkv float [N, 3, H, hd] → Q,K half [H, N, hd] dengan RoPE 2D (rotate_half, pasangan d ↔ d + hd/2), V^T half [H, hd, N].
kernel void vis_rope_split(device const float* qkv [[buffer(0)]], device const float* cosb [[buffer(1)]], device const float* sinb [[buffer(2)]],
                           device half* Q [[buffer(3)]], device half* K [[buffer(4)]], device half* Vt [[buffer(5)]],
                           constant int4& p [[buffer(6)]],           // N, H, hd, (hd/2)
                           uint gid [[thread_position_in_grid]])
{
    const int N = p.x, H = p.y, hd = p.z, half_d = p.w;
    const int total = N * H * half_d;
    if (int(gid) >= total) return;
    const int d = int(gid) % half_d, nh = int(gid) / half_d, h = nh % H, n = nh / H;
    const long row = long(n) * 3 * H * hd;
    const float c = cosb[n * half_d + d], s = sinb[n * half_d + d];
    const long qo = row + long(0 * H + h) * hd, ko = row + long(1 * H + h) * hd, vo = row + long(2 * H + h) * hd;
    const float q1 = qkv[qo + d], q2 = qkv[qo + d + half_d];
    const float k1 = qkv[ko + d], k2 = qkv[ko + d + half_d];
    const long o = (long(h) * N + n) * hd;
    Q[o + d] = half(q1 * c - q2 * s);  Q[o + d + half_d] = half(q2 * c + q1 * s);
    K[o + d] = half(k1 * c - k2 * s);  K[o + d + half_d] = half(k2 * c + k1 * s);
    Vt[(long(h) * hd + d) * N + n] = half(qkv[vo + d]);
    Vt[(long(h) * hd + d + half_d) * N + n] = half(qkv[vo + d + half_d]);
}

// softmax per baris: S float [R, L] → P half [R, L]
kernel void vis_softmax(device const float* S [[buffer(0)]], device half* P [[buffer(1)]], constant int& L [[buffer(2)]],
                        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint ntg [[threads_per_threadgroup]])
{
    threadgroup float red[32];
    const device float* sr = S + long(row) * L;
    float mx = -INFINITY;
    for (int i = int(tid); i < L; i += int(ntg)) mx = max(mx, sr[i]);
    mx = simd_max(mx);
    if (lane == 0) red[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int nsg = int(ntg) / 32;
    float m = -INFINITY;
    for (int i = 0; i < nsg; ++i) m = max(m, red[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.0f;
    for (int i = int(tid); i < L; i += int(ntg)) s += exp(sr[i] - m);
    s = simd_sum(s);
    if (lane == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < nsg; ++i) tot += red[i];
    const float inv = 1.0f / tot;
    device half* pr = P + long(row) * L;
    for (int i = int(tid); i < L; i += int(ntg)) pr[i] = half(exp(sr[i] - m) * inv);
}
