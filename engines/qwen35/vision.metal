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
    float mx = -1e30f;
    for (int i = int(tid); i < L; i += int(ntg)) mx = max(mx, sr[i]);
    mx = simd_max(mx);
    if (lane == 0) red[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int nsg = int(ntg) / 32;
    float m = -1e30f;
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

// ─── 1.7.6.dev15: jalur cepat ViT (default; BIHABA_VIS_FAST=0 → jalur V2 di atas) ───
// vis_gemm64: ubin 64×64, BK 64, 4 simdgroup 2×2 masing-masing 32×32 (16 akumulator) — pola qmm_4b_gemm64 untuk bobot fp16.
// Muat 8 half per potongan (2× half4) bila lda/ldw kelipatan 4; potongan di luar M/N/K diisi nol (K = 4304 punya ekor 16).
constant constexpr int V64_LD = 72;   // 64 + 8 half (144 byte per baris)

inline void v64_load(const device half* src, int ld, int rows, int K, int k0, threadgroup half* dst, int tid, int vec) {
    for (int c = tid; c < 512; c += 128) {
        const int r = c >> 3, kc = (c & 7) << 3, k = k0 + kc;
        threadgroup half* d = dst + r * V64_LD + kc;
        if (vec && r < rows && k + 8 <= K) {
            const device half4* s = (const device half4*)(src + long(r) * ld + k);
            ((threadgroup half4*)d)[0] = s[0];
            ((threadgroup half4*)d)[1] = s[1];
        } else {
            for (int i = 0; i < 8; ++i) d[i] = (r < rows && k + i < K) ? src[long(r) * ld + k + i] : half(0.0h);
        }
    }
}

inline void v64_store(simdgroup_float8x8 c, threadgroup float* cb, int mr, int nc, constant VisGemmP& p,
                      device const half* bias, device float* Cf, device half* Ch, uint lane) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(c, cb, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int q = 0; q < 2; ++q) {
        const int e = int(lane) * 2 + q, m = mr + (e >> 3), n = nc + (e & 7);
        if (m < p.M && n < p.N) {
            const float acc = cb[e];
            const float b = p.has_bias ? float(bias[n]) : 0.0f;
            const long o = long(m) * p.ldc + n;
            if (EPI == 0)      Cf[o] = acc + b;
            else if (EPI == 1) Ch[o] = half(vis_gelu_tanh(acc + b));
            else if (EPI == 2) Ch[o] = half(vis_gelu_erf(acc + b));
            else if (EPI == 3) Cf[o] += acc + b;
            else if (EPI == 4) Cf[o] = acc * p.alpha;
            else               Ch[o] = half(acc + b);
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void vis_gemm64(device const half* A [[buffer(0)]], device const half* W [[buffer(1)]],
                       device const half* bias [[buffer(2)]], device float* Cf [[buffer(3)]], device half* Ch [[buffer(4)]],
                       constant VisGemmP& p [[buffer(5)]], constant int& vec [[buffer(6)]],
                       uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half As[64 * V64_LD], Ws[64 * V64_LD];
    threadgroup float Cs[4 * 64];
    const int n0 = int(tgp.x) * 64, m0 = int(tgp.y) * 64;
    const int rowsA = min(64, p.M - m0), rowsW = min(64, p.N - n0);
    const device half* Ab = A + long(m0) * p.lda;
    const device half* Wb = W + long(n0) * p.ldw;
    const int sm = int(sg) >> 1, sn = int(sg) & 1;
    const threadgroup half* ap = As + (sm * 32) * V64_LD;
    const threadgroup half* bp = Ws + (sn * 32) * V64_LD;
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00;
    simdgroup_float8x8 c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
    const bool act = sm * 32 < rowsA && sn * 32 < rowsW;
    for (int k0 = 0; k0 < p.K; k0 += 64) {
        v64_load(Ab, p.lda, rowsA, p.K, k0, As, int(tid), vec);
        v64_load(Wb, p.ldw, rowsW, p.K, k0, Ws, int(tid), vec);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (act) {
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3;
                simdgroup_load(a0, ap + kk, V64_LD);
                simdgroup_load(a1, ap + 8 * V64_LD + kk, V64_LD);
                simdgroup_load(a2, ap + 16 * V64_LD + kk, V64_LD);
                simdgroup_load(a3, ap + 24 * V64_LD + kk, V64_LD);
                simdgroup_load(b0, bp + kk, V64_LD, ulong2(0, 0), true);
                simdgroup_load(b1, bp + 8 * V64_LD + kk, V64_LD, ulong2(0, 0), true);
                simdgroup_load(b2, bp + 16 * V64_LD + kk, V64_LD, ulong2(0, 0), true);
                simdgroup_load(b3, bp + 24 * V64_LD + kk, V64_LD, ulong2(0, 0), true);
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
    if (!act) return;
    threadgroup float* cb = Cs + int(sg) * 64;
    const int mr = m0 + sm * 32, nc = n0 + sn * 32;
    v64_store(c00, cb, mr,      nc, p, bias, Cf, Ch, lane); v64_store(c01, cb, mr,      nc + 8, p, bias, Cf, Ch, lane);
    v64_store(c02, cb, mr,      nc + 16, p, bias, Cf, Ch, lane); v64_store(c03, cb, mr,      nc + 24, p, bias, Cf, Ch, lane);
    v64_store(c10, cb, mr + 8,  nc, p, bias, Cf, Ch, lane); v64_store(c11, cb, mr + 8,  nc + 8, p, bias, Cf, Ch, lane);
    v64_store(c12, cb, mr + 8,  nc + 16, p, bias, Cf, Ch, lane); v64_store(c13, cb, mr + 8,  nc + 24, p, bias, Cf, Ch, lane);
    v64_store(c20, cb, mr + 16, nc, p, bias, Cf, Ch, lane); v64_store(c21, cb, mr + 16, nc + 8, p, bias, Cf, Ch, lane);
    v64_store(c22, cb, mr + 16, nc + 16, p, bias, Cf, Ch, lane); v64_store(c23, cb, mr + 16, nc + 24, p, bias, Cf, Ch, lane);
    v64_store(c30, cb, mr + 24, nc, p, bias, Cf, Ch, lane); v64_store(c31, cb, mr + 24, nc + 8, p, bias, Cf, Ch, lane);
    v64_store(c32, cb, mr + 24, nc + 16, p, bias, Cf, Ch, lane); v64_store(c33, cb, mr + 24, nc + 24, p, bias, Cf, Ch, lane);
}

// qkv float [N, 3, H, hd] → Q, K, V half [H, Np, hd] (Np = N dibulatkan ke 32; baris bantalan tetap nol dari host)
// dengan RoPE 2D seperti vis_rope_split. V TIDAK ditranspos (dibaca per blok kunci oleh vis_flash).
kernel void vis_rope_split_f(device const float* qkv [[buffer(0)]], device const float* cosb [[buffer(1)]], device const float* sinb [[buffer(2)]],
                             device half* Q [[buffer(3)]], device half* K [[buffer(4)]], device half* V [[buffer(5)]],
                             constant int4& p [[buffer(6)]], constant int& Np [[buffer(7)]],
                             uint gid [[thread_position_in_grid]])
{
    const int N = p.x, H = p.y, hd = p.z, half_d = p.w;
    if (int(gid) >= N * H * half_d) return;
    const int d = int(gid) % half_d, nh = int(gid) / half_d, h = nh % H, n = nh / H;
    const long row = long(n) * 3 * H * hd;
    const float c = cosb[n * half_d + d], s = sinb[n * half_d + d];
    const long qo = row + long(h) * hd, ko = row + long(H + h) * hd, vo = row + long(2 * H + h) * hd;
    const float q1 = qkv[qo + d], q2 = qkv[qo + d + half_d];
    const float k1 = qkv[ko + d], k2 = qkv[ko + d + half_d];
    const long o = (long(h) * Np + n) * hd;
    Q[o + d] = half(q1 * c - q2 * s);  Q[o + d + half_d] = half(q2 * c + q1 * s);
    K[o + d] = half(k1 * c - k2 * s);  K[o + d + half_d] = half(k2 * c + k1 * s);
    V[o + d] = half(qkv[vo + d]);      V[o + d + half_d] = half(qkv[vo + d + half_d]);
}

// Atensi gabungan (flash) non-kausal: semua patch satu gambar saling melihat. Tanpa matriks skor penuh N×N
// (jalur V2 butuh N² float: 37 MB di 3072 patch, puluhan GB di gambar maksimum).
// TG = 32 query (4 simdgroup × 8 baris) untuk satu kepala; blok kunci 32 dimuat ke threadgroup.
// Per blok: S = Q·Kᵀ (float) → softmax daring per baris (basis 2, skala·log2e) → P half → O = diag(α)·O + P·V.
// Baris kunci ≥ N dimasker (−1e30); baris bantalan Q/K/V bernilai nol sehingga aman dibaca.
struct VisAttnP { int N, Np, ldo; float scale_log2; };

template <int HD>
[[kernel, max_total_threads_per_threadgroup(128)]]
void vis_flash(device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]], device const half* V [[buffer(2)]],
                      device half* O [[buffer(3)]], constant VisAttnP& p [[buffer(4)]],
                      uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    constexpr int HT = HD / 8, LD = HD + 8;
    threadgroup half Ks[32 * LD], Vs[32 * LD];
    threadgroup float Ss[4 * 256];
    threadgroup half Ps[4 * 256];
    threadgroup float Ds[4 * 64];
    const int h = int(tgp.y), q0 = int(tgp.x) * 32 + int(sg) * 8;
    const long hoff = long(h) * p.Np * HD;
    threadgroup float* ss = Ss + int(sg) * 256;
    threadgroup half* ps = Ps + int(sg) * 256;
    threadgroup float* ds = Ds + int(sg) * 64;
    simdgroup_half8x8 qf[HT];
    simdgroup_float8x8 of[HT];
    #pragma unroll
    for (int i = 0; i < HT; ++i) {
        simdgroup_load(qf[i], Q + hoff + long(q0) * HD + i * 8, HD);
        of[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (int i = int(lane); i < 64; i += 32) ds[i] = 0.0f;
    const int r = int(lane) >> 2, c = (int(lane) & 3) * 8;
    float m_r = -1e30f, l_r = 0.0f;
    for (int k0 = 0; k0 < p.N; k0 += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int t = int(tid); t < 32 * HT; t += 128) {
            const int kr = t / HT, kc = (t % HT) * 8;
            const long src = hoff + long(k0 + kr) * HD + kc;
            threadgroup half4* dk = (threadgroup half4*)(Ks + kr * LD + kc);
            threadgroup half4* dv = (threadgroup half4*)(Vs + kr * LD + kc);
            const device half4* sk = (const device half4*)(K + src);
            const device half4* sv = (const device half4*)(V + src);
            dk[0] = sk[0]; dk[1] = sk[1];
            dv[0] = sv[0]; dv[1] = sv[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), s1 = s0, s2 = s0, s3 = s0;
        #pragma unroll
        for (int i = 0; i < HT; ++i) {
            simdgroup_half8x8 k0f, k1f, k2f, k3f;
            simdgroup_load(k0f, Ks + i * 8,           LD, ulong2(0, 0), true);
            simdgroup_load(k1f, Ks + 8 * LD + i * 8,  LD, ulong2(0, 0), true);
            simdgroup_load(k2f, Ks + 16 * LD + i * 8, LD, ulong2(0, 0), true);
            simdgroup_load(k3f, Ks + 24 * LD + i * 8, LD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, qf[i], k0f, s0); simdgroup_multiply_accumulate(s1, qf[i], k1f, s1);
            simdgroup_multiply_accumulate(s2, qf[i], k2f, s2); simdgroup_multiply_accumulate(s3, qf[i], k3f, s3);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(s0, ss, 32); simdgroup_store(s1, ss + 8, 32);
        simdgroup_store(s2, ss + 16, 32); simdgroup_store(s3, ss + 24, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float v[8], bm = -1e30f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float x = (k0 + c + e < p.N) ? ss[r * 32 + c + e] * p.scale_log2 : -1e30f;
            v[e] = x; bm = max(bm, x);
        }
        bm = max(bm, simd_shuffle_xor(bm, 1));
        bm = max(bm, simd_shuffle_xor(bm, 2));
        const float mn = max(m_r, bm), alpha = exp2(m_r - mn);
        float sum = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) { const float pe = exp2(v[e] - mn); sum += pe; ps[r * 32 + c + e] = half(pe); }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        l_r = l_r * alpha + sum; m_r = mn;
        if ((lane & 3) == 0) ds[r * 9] = alpha;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 dm;
        simdgroup_load(dm, ds, 8);
        simdgroup_half8x8 p0, p1, p2, p3;
        simdgroup_load(p0, ps, 32); simdgroup_load(p1, ps + 8, 32);
        simdgroup_load(p2, ps + 16, 32); simdgroup_load(p3, ps + 24, 32);
        #pragma unroll
        for (int i = 0; i < HT; ++i) {
            simdgroup_float8x8 t;
            simdgroup_multiply(t, dm, of[i]);
            simdgroup_half8x8 v0, v1, v2, v3;
            simdgroup_load(v0, Vs + i * 8,           LD);
            simdgroup_load(v1, Vs + 8 * LD + i * 8,  LD);
            simdgroup_load(v2, Vs + 16 * LD + i * 8, LD);
            simdgroup_load(v3, Vs + 24 * LD + i * 8, LD);
            simdgroup_multiply_accumulate(t, p0, v0, t); simdgroup_multiply_accumulate(t, p1, v1, t);
            simdgroup_multiply_accumulate(t, p2, v2, t); simdgroup_multiply_accumulate(t, p3, v3, t);
            of[i] = t;
        }
    }
    // tulis O / l: tiap lane memegang baris r (sama dengan baris statistik softmax-nya), 8 kolom berurutan
    const float inv = 1.0f / l_r;
    const int qr = q0 + r;
    #pragma unroll
    for (int g = 0; g < HT; g += 4) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int j = 0; j < 4; ++j) if (g + j < HT) simdgroup_store(of[g + j], ss + j * 8, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const int ncol = min(4, HT - g) * 8;
        if (c < ncol && qr < p.N) {
            device half* dst = O + long(qr) * p.ldo + long(h) * HD + g * 8 + c;
            #pragma unroll
            for (int e = 0; e < 8; ++e) dst[e] = half(ss[r * 32 + c + e] * inv);
        }
    }
}
template [[host_name("vis_flash_64")]] [[kernel]] decltype(vis_flash<64>) vis_flash<64>;
template [[host_name("vis_flash_72")]] [[kernel]] decltype(vis_flash<72>) vis_flash<72>;
template [[host_name("vis_flash_80")]] [[kernel]] decltype(vis_flash<80>) vis_flash<80>;

// ─── 1.7.6.dev17 (uji): vis_flash16 — 16 baris query per simdgroup (TG = 64 query). Tiap fragmen Kᵀ/V yang dimuat
// dari threadgroup dipakai untuk DUA kelompok 8 baris → load threadgroup per MMA separuh dari vis_flash.
// Softmax: 2 lane per baris (16 kolom per lane), reduksi shuffle xor 1. Pilih: BIHABA_VIS_FQ=16.
template <int HD>
[[kernel, max_total_threads_per_threadgroup(128)]]
void vis_flash16(device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]], device const half* V [[buffer(2)]],
                 device half* O [[buffer(3)]], constant VisAttnP& p [[buffer(4)]],
                 uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    constexpr int HT = HD / 8, LD = HD + 8;
    threadgroup half Ks[32 * LD], Vs[32 * LD];
    threadgroup float Ss[4 * 512];
    threadgroup half Ps[4 * 512];
    threadgroup float Ds[4 * 128];
    const int h = int(tgp.y), q0 = int(tgp.x) * 64 + int(sg) * 16;
    const long hoff = long(h) * p.Np * HD;
    threadgroup float* ss = Ss + int(sg) * 512;
    threadgroup half* ps = Ps + int(sg) * 512;
    threadgroup float* ds = Ds + int(sg) * 128;
    simdgroup_half8x8 qa[HT], qb[HT];
    simdgroup_float8x8 oa[HT], ob[HT];
    #pragma unroll
    for (int i = 0; i < HT; ++i) {
        simdgroup_load(qa[i], Q + hoff + long(q0) * HD + i * 8, HD);
        simdgroup_load(qb[i], Q + hoff + long(q0 + 8) * HD + i * 8, HD);
        oa[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        ob[i] = oa[i];
    }
    for (int i = int(lane); i < 128; i += 32) ds[i] = 0.0f;
    const int r = int(lane) >> 1, c = (int(lane) & 1) * 16;          // baris 0..15, 16 kolom
    const int dpos = (r < 8) ? r * 9 : 64 + (r - 8) * 9;              // diagonal di matriks α kelompok a / b
    float m_r = -1e30f, l_r = 0.0f;
    for (int k0 = 0; k0 < p.N; k0 += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int t = int(tid); t < 32 * HT; t += 128) {
            const int kr = t / HT, kc = (t % HT) * 8;
            const long src = hoff + long(k0 + kr) * HD + kc;
            threadgroup half4* dk = (threadgroup half4*)(Ks + kr * LD + kc);
            threadgroup half4* dv = (threadgroup half4*)(Vs + kr * LD + kc);
            const device half4* sk = (const device half4*)(K + src);
            const device half4* sv = (const device half4*)(V + src);
            dk[0] = sk[0]; dk[1] = sk[1];
            dv[0] = sv[0]; dv[1] = sv[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 a0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a1 = a0, a2 = a0, a3 = a0;
        simdgroup_float8x8 b0 = a0, b1 = a0, b2 = a0, b3 = a0;
        #pragma unroll
        for (int i = 0; i < HT; ++i) {
            simdgroup_half8x8 k0f, k1f, k2f, k3f;
            simdgroup_load(k0f, Ks + i * 8,           LD, ulong2(0, 0), true);
            simdgroup_load(k1f, Ks + 8 * LD + i * 8,  LD, ulong2(0, 0), true);
            simdgroup_load(k2f, Ks + 16 * LD + i * 8, LD, ulong2(0, 0), true);
            simdgroup_load(k3f, Ks + 24 * LD + i * 8, LD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(a0, qa[i], k0f, a0); simdgroup_multiply_accumulate(a1, qa[i], k1f, a1);
            simdgroup_multiply_accumulate(a2, qa[i], k2f, a2); simdgroup_multiply_accumulate(a3, qa[i], k3f, a3);
            simdgroup_multiply_accumulate(b0, qb[i], k0f, b0); simdgroup_multiply_accumulate(b1, qb[i], k1f, b1);
            simdgroup_multiply_accumulate(b2, qb[i], k2f, b2); simdgroup_multiply_accumulate(b3, qb[i], k3f, b3);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(a0, ss, 32); simdgroup_store(a1, ss + 8, 32);
        simdgroup_store(a2, ss + 16, 32); simdgroup_store(a3, ss + 24, 32);
        simdgroup_store(b0, ss + 256, 32); simdgroup_store(b1, ss + 256 + 8, 32);
        simdgroup_store(b2, ss + 256 + 16, 32); simdgroup_store(b3, ss + 256 + 24, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float v[16], bm = -1e30f;
        #pragma unroll
        for (int e = 0; e < 16; ++e) {
            const float x = (k0 + c + e < p.N) ? ss[r * 32 + c + e] * p.scale_log2 : -1e30f;
            v[e] = x; bm = max(bm, x);
        }
        bm = max(bm, simd_shuffle_xor(bm, 1));
        const float mn = max(m_r, bm), alpha = exp2(m_r - mn);
        float sum = 0.0f;
        #pragma unroll
        for (int e = 0; e < 16; ++e) { const float pe = exp2(v[e] - mn); sum += pe; ps[r * 32 + c + e] = half(pe); }
        sum += simd_shuffle_xor(sum, 1);
        l_r = l_r * alpha + sum; m_r = mn;
        if ((lane & 1) == 0) ds[dpos] = alpha;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 da, db;
        simdgroup_load(da, ds, 8);
        simdgroup_load(db, ds + 64, 8);
        simdgroup_half8x8 pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3;
        simdgroup_load(pa0, ps, 32); simdgroup_load(pa1, ps + 8, 32);
        simdgroup_load(pa2, ps + 16, 32); simdgroup_load(pa3, ps + 24, 32);
        simdgroup_load(pb0, ps + 256, 32); simdgroup_load(pb1, ps + 256 + 8, 32);
        simdgroup_load(pb2, ps + 256 + 16, 32); simdgroup_load(pb3, ps + 256 + 24, 32);
        #pragma unroll
        for (int i = 0; i < HT; ++i) {
            simdgroup_half8x8 v0, v1, v2, v3;
            simdgroup_load(v0, Vs + i * 8,           LD);
            simdgroup_load(v1, Vs + 8 * LD + i * 8,  LD);
            simdgroup_load(v2, Vs + 16 * LD + i * 8, LD);
            simdgroup_load(v3, Vs + 24 * LD + i * 8, LD);
            simdgroup_float8x8 ta, tb;
            simdgroup_multiply(ta, da, oa[i]);
            simdgroup_multiply(tb, db, ob[i]);
            simdgroup_multiply_accumulate(ta, pa0, v0, ta); simdgroup_multiply_accumulate(ta, pa1, v1, ta);
            simdgroup_multiply_accumulate(ta, pa2, v2, ta); simdgroup_multiply_accumulate(ta, pa3, v3, ta);
            simdgroup_multiply_accumulate(tb, pb0, v0, tb); simdgroup_multiply_accumulate(tb, pb1, v1, tb);
            simdgroup_multiply_accumulate(tb, pb2, v2, tb); simdgroup_multiply_accumulate(tb, pb3, v3, tb);
            oa[i] = ta; ob[i] = tb;
        }
    }
    const float inv = 1.0f / l_r;
    const int qr = q0 + r;
    #pragma unroll
    for (int g = 0; g < HT; g += 4) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int j = 0; j < 4; ++j) if (g + j < HT) {
            simdgroup_store(oa[g + j], ss + j * 8, 32);
            simdgroup_store(ob[g + j], ss + 256 + j * 8, 32);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const int ncol = min(4, HT - g) * 8;
        if (qr < p.N) {
            device half* dst = O + long(qr) * p.ldo + long(h) * HD + g * 8;
            #pragma unroll
            for (int e = 0; e < 16; ++e) if (c + e < ncol) dst[c + e] = half(ss[r * 32 + c + e] * inv);
        }
    }
}
template [[host_name("vis_flash16_64")]] [[kernel]] decltype(vis_flash16<64>) vis_flash16<64>;
template [[host_name("vis_flash16_72")]] [[kernel]] decltype(vis_flash16<72>) vis_flash16<72>;
template [[host_name("vis_flash16_80")]] [[kernel]] decltype(vis_flash16<80>) vis_flash16<80>;
