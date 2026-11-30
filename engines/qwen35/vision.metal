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
constant int GPF [[function_constant(1)]];   // 1: prefetch ubin K berikutnya ke register selama MMA (BIHABA_VIS_GPF)

inline void v64_fetch(const device half* src, int ld, int rows, int K, int k0, int tid, int vec, thread half4* reg) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = tid + j * 128, r = c >> 3, kc = (c & 7) << 3, k = k0 + kc;
        if (vec && r < rows && k + 8 <= K) {
            const device half4* s = (const device half4*)(src + long(r) * ld + k);
            reg[2 * j] = s[0]; reg[2 * j + 1] = s[1];
        } else {
            half t[8];
            for (int i = 0; i < 8; ++i) t[i] = (r < rows && k + i < K) ? src[long(r) * ld + k + i] : half(0.0h);
            reg[2 * j] = half4(t[0], t[1], t[2], t[3]); reg[2 * j + 1] = half4(t[4], t[5], t[6], t[7]);
        }
    }
}
inline void v64_put(threadgroup half* dst, int tid, thread const half4* reg) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = tid + j * 128, r = c >> 3, kc = (c & 7) << 3;
        threadgroup half4* d = (threadgroup half4*)(dst + r * V64_LD + kc);
        d[0] = reg[2 * j]; d[1] = reg[2 * j + 1];
    }
}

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

// Epilog langsung dari register (1.7.6.dev19): lane memegang baris fm, kolom fn dan fn + 1 dari fragmen 8×8
// (tata letak sama dengan vis_flash_r). Tanpa simpan ke threadgroup + simdgroup_barrier per ubin 8×8.
inline void v64_store_r(simdgroup_float8x8 c, int mr, int nc, constant VisGemmP& p,
                        device const half* bias, device float* Cf, device half* Ch, int fm, int fn) {
    const int m = mr + fm;
    if (m >= p.M) return;
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int n = nc + fn + q;
        if (n < p.N) {
            const float acc = c.thread_elements()[q];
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
    half4 ra[8], rw[8];
    if (GPF) { v64_fetch(Ab, p.lda, rowsA, p.K, 0, int(tid), vec, ra); v64_fetch(Wb, p.ldw, rowsW, p.K, 0, int(tid), vec, rw); }
    for (int k0 = 0; k0 < p.K; k0 += 64) {
        if (GPF) {
            v64_put(As, int(tid), ra); v64_put(Ws, int(tid), rw);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (k0 + 64 < p.K) {   // muatan device ubin berikutnya berjalan selama MMA ubin ini
                v64_fetch(Ab, p.lda, rowsA, p.K, k0 + 64, int(tid), vec, ra);
                v64_fetch(Wb, p.ldw, rowsW, p.K, k0 + 64, int(tid), vec, rw);
            }
        } else {
            v64_load(Ab, p.lda, rowsA, p.K, k0, As, int(tid), vec);
            v64_load(Wb, p.ldw, rowsW, p.K, k0, Ws, int(tid), vec);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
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
    const int qd = int(lane) / 4;
    const int fm = (qd & 4) + ((int(lane) / 2) % 4), fn = (qd & 2) * 2 + (int(lane) % 2) * 2;
    const int mr = m0 + sm * 32, nc = n0 + sn * 32;
    v64_store_r(c00, mr,      nc, p, bias, Cf, Ch, fm, fn); v64_store_r(c01, mr,      nc + 8, p, bias, Cf, Ch, fm, fn);
    v64_store_r(c02, mr,      nc + 16, p, bias, Cf, Ch, fm, fn); v64_store_r(c03, mr,      nc + 24, p, bias, Cf, Ch, fm, fn);
    v64_store_r(c10, mr + 8,  nc, p, bias, Cf, Ch, fm, fn); v64_store_r(c11, mr + 8,  nc + 8, p, bias, Cf, Ch, fm, fn);
    v64_store_r(c12, mr + 8,  nc + 16, p, bias, Cf, Ch, fm, fn); v64_store_r(c13, mr + 8,  nc + 24, p, bias, Cf, Ch, fm, fn);
    v64_store_r(c20, mr + 16, nc, p, bias, Cf, Ch, fm, fn); v64_store_r(c21, mr + 16, nc + 8, p, bias, Cf, Ch, fm, fn);
    v64_store_r(c22, mr + 16, nc + 16, p, bias, Cf, Ch, fm, fn); v64_store_r(c23, mr + 16, nc + 24, p, bias, Cf, Ch, fm, fn);
    v64_store_r(c30, mr + 24, nc, p, bias, Cf, Ch, fm, fn); v64_store_r(c31, mr + 24, nc + 8, p, bias, Cf, Ch, fm, fn);
    v64_store_r(c32, mr + 24, nc + 16, p, bias, Cf, Ch, fm, fn); v64_store_r(c33, mr + 24, nc + 24, p, bias, Cf, Ch, fm, fn);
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

// ─── 1.7.6.dev18: vis_flash_r — softmax di register (BIHABA_VIS_FREG=0 → vis_flash) ───
// Tata letak fragmen simdgroup 8×8 (dipakai juga oleh kernel atensi MLX, steel/attn/mma.h):
//   lane l memegang baris fm = (q & 4) + ((l / 2) % 4) dan kolom fn, fn + 1 dengan fn = (q & 2)·2 + (l % 2)·2, q = l / 4.
// Lane sebaris berbeda di bit 0 dan bit 3 → reduksi baris = shuffle xor 1 dan 8. Fragmen S dan O sebuah lane berada
// di baris yang SAMA, jadi α (rescale) dan 1/l diterapkan langsung ke elemen register: tanpa simpan S/P ke threadgroup,
// tanpa MMA diagonal, tanpa simdgroup_barrier per blok.
template <int HD>
[[kernel, max_total_threads_per_threadgroup(128)]]
void vis_flash_r(device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]], device const half* V [[buffer(2)]],
                 device half* O [[buffer(3)]], constant VisAttnP& p [[buffer(4)]],
                 uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    constexpr int HT = HD / 8, LD = HD + 8;
    threadgroup half Ks[32 * LD], Vs[32 * LD];
    const int h = int(tgp.y), q0 = int(tgp.x) * 32 + int(sg) * 8;
    const long hoff = long(h) * p.Np * HD;
    const int qd = int(lane) / 4;
    const int fm = (qd & 4) + ((int(lane) / 2) % 4), fn = (qd & 2) * 2 + (int(lane) % 2) * 2;
    simdgroup_half8x8 qf[HT];
    simdgroup_float8x8 of[HT];
    #pragma unroll
    for (int i = 0; i < HT; ++i) {
        simdgroup_load(qf[i], Q + hoff + long(q0) * HD + i * 8, HD);
        of[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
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
        float x[8];
        x[0] = s0.thread_elements()[0]; x[1] = s0.thread_elements()[1];
        x[2] = s1.thread_elements()[0]; x[3] = s1.thread_elements()[1];
        x[4] = s2.thread_elements()[0]; x[5] = s2.thread_elements()[1];
        x[6] = s3.thread_elements()[0]; x[7] = s3.thread_elements()[1];
        float bm = -1e30f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int col = k0 + (e >> 1) * 8 + fn + (e & 1);
            x[e] = col < p.N ? x[e] * p.scale_log2 : -1e30f;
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
        #pragma unroll
        for (int i = 0; i < HT; ++i) {
            of[i].thread_elements()[0] *= alpha;
            of[i].thread_elements()[1] *= alpha;
            simdgroup_half8x8 v0, v1, v2, v3;
            simdgroup_load(v0, Vs + i * 8,           LD);
            simdgroup_load(v1, Vs + 8 * LD + i * 8,  LD);
            simdgroup_load(v2, Vs + 16 * LD + i * 8, LD);
            simdgroup_load(v3, Vs + 24 * LD + i * 8, LD);
            simdgroup_multiply_accumulate(of[i], p0, v0, of[i]); simdgroup_multiply_accumulate(of[i], p1, v1, of[i]);
            simdgroup_multiply_accumulate(of[i], p2, v2, of[i]); simdgroup_multiply_accumulate(of[i], p3, v3, of[i]);
        }
    }
    const float inv = 1.0f / l_r;
    const int qr = q0 + fm;
    if (qr < p.N) {
        device half* dst = O + long(qr) * p.ldo + long(h) * HD + fn;
        #pragma unroll
        for (int i = 0; i < HT; ++i) {
            dst[i * 8]     = half(of[i].thread_elements()[0] * inv);
            dst[i * 8 + 1] = half(of[i].thread_elements()[1] * inv);
        }
    }
}
template [[host_name("vis_flash_r_64")]] [[kernel]] decltype(vis_flash_r<64>) vis_flash_r<64>;
template [[host_name("vis_flash_r_72")]] [[kernel]] decltype(vis_flash_r<72>) vis_flash_r<72>;
template [[host_name("vis_flash_r_80")]] [[kernel]] decltype(vis_flash_r<80>) vis_flash_r<80>;

// ─── 1.7.6.dev20 (uji): vis_gemm128 — ubin 128 token × 64 fitur, BK 32, 8 simdgroup 4×2 (tiap 32×32, 16 akumulator),
// 256 thread. Tiap ubin bobot dipakai 128 token (vis_gemm64: 64) → separuh muatan bobot per FLOP, separuh jumlah TG.
// Prefetch register + epilog register seperti vis_gemm64. Default sejak dev21 (BIHABA_VIS_G128=0 → vis_gemm64).
// (dev21: varian 128×128 / 16 simdgroup diuji, lebih lambat — 861 vs 815 ms — dibuang; templat BN tetap.)
constant constexpr int V128_LD = 40;   // 32 + 8 half (80 byte per baris)

inline void v128_fetch(const device half* src, int ld, int rows, int K, int k0, int c, int vec, thread half4& r0, thread half4& r1) {
    const int r = c >> 2, kc = (c & 3) << 3, k = k0 + kc;
    if (vec && r < rows && k + 8 <= K) {
        const device half4* s = (const device half4*)(src + long(r) * ld + k);
        r0 = s[0]; r1 = s[1];
    } else {
        half t[8];
        for (int i = 0; i < 8; ++i) t[i] = (r < rows && k + i < K) ? src[long(r) * ld + k + i] : half(0.0h);
        r0 = half4(t[0], t[1], t[2], t[3]); r1 = half4(t[4], t[5], t[6], t[7]);
    }
}
inline void v128_put(threadgroup half* dst, int c, half4 r0, half4 r1) {
    threadgroup half4* d = (threadgroup half4*)(dst + (c >> 2) * V128_LD + ((c & 3) << 3));
    d[0] = r0; d[1] = r1;
}

template <int BN>
[[kernel, max_total_threads_per_threadgroup(BN * 4)]]
void vis_gemm128_t(device const half* A [[buffer(0)]], device const half* W [[buffer(1)]],
                   device const half* bias [[buffer(2)]], device float* Cf [[buffer(3)]], device half* Ch [[buffer(4)]],
                   constant VisGemmP& p [[buffer(5)]], constant int& vec [[buffer(6)]],
                   uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    // BN 64: 8 simdgroup 4×2, 256 thread (A 2 potongan, W 1 per thread). BN 128: 16 simdgroup 4×4, 512 thread (1 + 1).
    constexpr int NT = BN * 4, SNW = BN / 32;
    threadgroup half As[128 * V128_LD], Ws[BN * V128_LD];
    const int n0 = int(tgp.x) * BN, m0 = int(tgp.y) * 128;
    const int rowsA = min(128, p.M - m0), rowsW = min(BN, p.N - n0);
    const device half* Ab = A + long(m0) * p.lda;
    const device half* Wb = W + long(n0) * p.ldw;
    const int sm = int(sg) / SNW, sn = int(sg) % SNW;
    const threadgroup half* ap = As + (sm * 32) * V128_LD;
    const threadgroup half* bp = Ws + (sn * 32) * V128_LD;
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00;
    simdgroup_float8x8 c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
    const bool act = sm * 32 < rowsA && sn * 32 < rowsW;
    const bool two_a = NT < 512;                                       // A: 512 potongan (128 baris × 4)
    const int ca0 = int(tid), ca1 = int(tid) + NT, cw = int(tid);     // W: BN × 4 = NT potongan
    half4 a0, a1, a2 = half4(0.0h), a3 = half4(0.0h), w0, w1;
    v128_fetch(Ab, p.lda, rowsA, p.K, 0, ca0, vec, a0, a1);
    if (two_a) v128_fetch(Ab, p.lda, rowsA, p.K, 0, ca1, vec, a2, a3);
    v128_fetch(Wb, p.ldw, rowsW, p.K, 0, cw, vec, w0, w1);
    for (int k0 = 0; k0 < p.K; k0 += 32) {
        v128_put(As, ca0, a0, a1); if (two_a) v128_put(As, ca1, a2, a3); v128_put(Ws, cw, w0, w1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + 32 < p.K) {
            v128_fetch(Ab, p.lda, rowsA, p.K, k0 + 32, ca0, vec, a0, a1);
            if (two_a) v128_fetch(Ab, p.lda, rowsA, p.K, k0 + 32, ca1, vec, a2, a3);
            v128_fetch(Wb, p.ldw, rowsW, p.K, k0 + 32, cw, vec, w0, w1);
        }
        if (act) {
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 x0, x1, x2, x3, y0, y1, y2, y3;
                simdgroup_load(x0, ap + kk, V128_LD);
                simdgroup_load(x1, ap + 8 * V128_LD + kk, V128_LD);
                simdgroup_load(x2, ap + 16 * V128_LD + kk, V128_LD);
                simdgroup_load(x3, ap + 24 * V128_LD + kk, V128_LD);
                simdgroup_load(y0, bp + kk, V128_LD, ulong2(0, 0), true);
                simdgroup_load(y1, bp + 8 * V128_LD + kk, V128_LD, ulong2(0, 0), true);
                simdgroup_load(y2, bp + 16 * V128_LD + kk, V128_LD, ulong2(0, 0), true);
                simdgroup_load(y3, bp + 24 * V128_LD + kk, V128_LD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, x0, y0, c00); simdgroup_multiply_accumulate(c01, x0, y1, c01);
                simdgroup_multiply_accumulate(c02, x0, y2, c02); simdgroup_multiply_accumulate(c03, x0, y3, c03);
                simdgroup_multiply_accumulate(c10, x1, y0, c10); simdgroup_multiply_accumulate(c11, x1, y1, c11);
                simdgroup_multiply_accumulate(c12, x1, y2, c12); simdgroup_multiply_accumulate(c13, x1, y3, c13);
                simdgroup_multiply_accumulate(c20, x2, y0, c20); simdgroup_multiply_accumulate(c21, x2, y1, c21);
                simdgroup_multiply_accumulate(c22, x2, y2, c22); simdgroup_multiply_accumulate(c23, x2, y3, c23);
                simdgroup_multiply_accumulate(c30, x3, y0, c30); simdgroup_multiply_accumulate(c31, x3, y1, c31);
                simdgroup_multiply_accumulate(c32, x3, y2, c32); simdgroup_multiply_accumulate(c33, x3, y3, c33);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!act) return;
    const int qd = int(lane) / 4;
    const int fm = (qd & 4) + ((int(lane) / 2) % 4), fn = (qd & 2) * 2 + (int(lane) % 2) * 2;
    const int mr = m0 + sm * 32, nc = n0 + sn * 32;
    v64_store_r(c00, mr,      nc, p, bias, Cf, Ch, fm, fn); v64_store_r(c01, mr,      nc + 8, p, bias, Cf, Ch, fm, fn);
    v64_store_r(c02, mr,      nc + 16, p, bias, Cf, Ch, fm, fn); v64_store_r(c03, mr,      nc + 24, p, bias, Cf, Ch, fm, fn);
    v64_store_r(c10, mr + 8,  nc, p, bias, Cf, Ch, fm, fn); v64_store_r(c11, mr + 8,  nc + 8, p, bias, Cf, Ch, fm, fn);
    v64_store_r(c12, mr + 8,  nc + 16, p, bias, Cf, Ch, fm, fn); v64_store_r(c13, mr + 8,  nc + 24, p, bias, Cf, Ch, fm, fn);
    v64_store_r(c20, mr + 16, nc, p, bias, Cf, Ch, fm, fn); v64_store_r(c21, mr + 16, nc + 8, p, bias, Cf, Ch, fm, fn);
    v64_store_r(c22, mr + 16, nc + 16, p, bias, Cf, Ch, fm, fn); v64_store_r(c23, mr + 16, nc + 24, p, bias, Cf, Ch, fm, fn);
    v64_store_r(c30, mr + 24, nc, p, bias, Cf, Ch, fm, fn); v64_store_r(c31, mr + 24, nc + 8, p, bias, Cf, Ch, fm, fn);
    v64_store_r(c32, mr + 24, nc + 16, p, bias, Cf, Ch, fm, fn); v64_store_r(c33, mr + 24, nc + 24, p, bias, Cf, Ch, fm, fn);
}
template [[host_name("vis_gemm128")]]     [[kernel]] decltype(vis_gemm128_t<64>)  vis_gemm128_t<64>;

// ─── 1.7.6.dev22 (uji): vis_flash_r64 — seperti vis_flash_r dengan blok kunci 64 (BIHABA_VIS_FKB=64).
// Barrier, muat K/V dan reduksi softmax per kunci separuh; 8 fragmen S/P bernama (bukan array). Threadgroup 20 KB.
template <int HD>
[[kernel, max_total_threads_per_threadgroup(128)]]
void vis_flash_r64(device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]], device const half* V [[buffer(2)]],
                   device half* O [[buffer(3)]], constant VisAttnP& p [[buffer(4)]],
                   uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    constexpr int HT = HD / 8, LD = HD + 8;
    threadgroup half Ks[64 * LD], Vs[64 * LD];
    const int h = int(tgp.y), q0 = int(tgp.x) * 32 + int(sg) * 8;
    const long hoff = long(h) * p.Np * HD;
    const int qd = int(lane) / 4;
    const int fm = (qd & 4) + ((int(lane) / 2) % 4), fn = (qd & 2) * 2 + (int(lane) % 2) * 2;
    simdgroup_half8x8 qf[HT];
    simdgroup_float8x8 of[HT];
    #pragma unroll
    for (int i = 0; i < HT; ++i) {
        simdgroup_load(qf[i], Q + hoff + long(q0) * HD + i * 8, HD);
        of[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m_r = -1e30f, l_r = 0.0f;
    for (int k0 = 0; k0 < p.N; k0 += 64) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int t = int(tid); t < 64 * HT; t += 128) {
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
        simdgroup_float8x8 s4 = s0, s5 = s0, s6 = s0, s7 = s0;
        #pragma unroll
        for (int i = 0; i < HT; ++i) {
            simdgroup_half8x8 kf;
            simdgroup_load(kf, Ks + i * 8,           LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s0, qf[i], kf, s0);
            simdgroup_load(kf, Ks + 8 * LD + i * 8,  LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s1, qf[i], kf, s1);
            simdgroup_load(kf, Ks + 16 * LD + i * 8, LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s2, qf[i], kf, s2);
            simdgroup_load(kf, Ks + 24 * LD + i * 8, LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s3, qf[i], kf, s3);
            simdgroup_load(kf, Ks + 32 * LD + i * 8, LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s4, qf[i], kf, s4);
            simdgroup_load(kf, Ks + 40 * LD + i * 8, LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s5, qf[i], kf, s5);
            simdgroup_load(kf, Ks + 48 * LD + i * 8, LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s6, qf[i], kf, s6);
            simdgroup_load(kf, Ks + 56 * LD + i * 8, LD, ulong2(0, 0), true); simdgroup_multiply_accumulate(s7, qf[i], kf, s7);
        }
        float x[16];
        x[0]  = s0.thread_elements()[0]; x[1]  = s0.thread_elements()[1];
        x[2]  = s1.thread_elements()[0]; x[3]  = s1.thread_elements()[1];
        x[4]  = s2.thread_elements()[0]; x[5]  = s2.thread_elements()[1];
        x[6]  = s3.thread_elements()[0]; x[7]  = s3.thread_elements()[1];
        x[8]  = s4.thread_elements()[0]; x[9]  = s4.thread_elements()[1];
        x[10] = s5.thread_elements()[0]; x[11] = s5.thread_elements()[1];
        x[12] = s6.thread_elements()[0]; x[13] = s6.thread_elements()[1];
        x[14] = s7.thread_elements()[0]; x[15] = s7.thread_elements()[1];
        float bm = -1e30f;
        #pragma unroll
        for (int e = 0; e < 16; ++e) {
            const int col = k0 + (e >> 1) * 8 + fn + (e & 1);
            x[e] = col < p.N ? x[e] * p.scale_log2 : -1e30f;
            bm = max(bm, x[e]);
        }
        bm = max(bm, simd_shuffle_xor(bm, 1));
        bm = max(bm, simd_shuffle_xor(bm, 8));
        const float mn = max(m_r, bm), alpha = exp2(m_r - mn);
        float sum = 0.0f;
        #pragma unroll
        for (int e = 0; e < 16; ++e) { x[e] = exp2(x[e] - mn); sum += x[e]; }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 8);
        l_r = l_r * alpha + sum; m_r = mn;
        simdgroup_half8x8 p0, p1, p2, p3, p4, p5, p6, p7;
        p0.thread_elements()[0] = half(x[0]);  p0.thread_elements()[1] = half(x[1]);
        p1.thread_elements()[0] = half(x[2]);  p1.thread_elements()[1] = half(x[3]);
        p2.thread_elements()[0] = half(x[4]);  p2.thread_elements()[1] = half(x[5]);
        p3.thread_elements()[0] = half(x[6]);  p3.thread_elements()[1] = half(x[7]);
        p4.thread_elements()[0] = half(x[8]);  p4.thread_elements()[1] = half(x[9]);
        p5.thread_elements()[0] = half(x[10]); p5.thread_elements()[1] = half(x[11]);
        p6.thread_elements()[0] = half(x[12]); p6.thread_elements()[1] = half(x[13]);
        p7.thread_elements()[0] = half(x[14]); p7.thread_elements()[1] = half(x[15]);
        #pragma unroll
        for (int i = 0; i < HT; ++i) {
            of[i].thread_elements()[0] *= alpha;
            of[i].thread_elements()[1] *= alpha;
            simdgroup_half8x8 vf;
            simdgroup_load(vf, Vs + i * 8,           LD); simdgroup_multiply_accumulate(of[i], p0, vf, of[i]);
            simdgroup_load(vf, Vs + 8 * LD + i * 8,  LD); simdgroup_multiply_accumulate(of[i], p1, vf, of[i]);
            simdgroup_load(vf, Vs + 16 * LD + i * 8, LD); simdgroup_multiply_accumulate(of[i], p2, vf, of[i]);
            simdgroup_load(vf, Vs + 24 * LD + i * 8, LD); simdgroup_multiply_accumulate(of[i], p3, vf, of[i]);
            simdgroup_load(vf, Vs + 32 * LD + i * 8, LD); simdgroup_multiply_accumulate(of[i], p4, vf, of[i]);
            simdgroup_load(vf, Vs + 40 * LD + i * 8, LD); simdgroup_multiply_accumulate(of[i], p5, vf, of[i]);
            simdgroup_load(vf, Vs + 48 * LD + i * 8, LD); simdgroup_multiply_accumulate(of[i], p6, vf, of[i]);
            simdgroup_load(vf, Vs + 56 * LD + i * 8, LD); simdgroup_multiply_accumulate(of[i], p7, vf, of[i]);
        }
    }
    const float inv = 1.0f / l_r;
    const int qr = q0 + fm;
    if (qr < p.N) {
        device half* dst = O + long(qr) * p.ldo + long(h) * HD + fn;
        #pragma unroll
        for (int i = 0; i < HT; ++i) {
            dst[i * 8]     = half(of[i].thread_elements()[0] * inv);
            dst[i * 8 + 1] = half(of[i].thread_elements()[1] * inv);
        }
    }
}
template [[host_name("vis_flash_r64_64")]] [[kernel]] decltype(vis_flash_r64<64>) vis_flash_r64<64>;
template [[host_name("vis_flash_r64_72")]] [[kernel]] decltype(vis_flash_r64<72>) vis_flash_r64<72>;
template [[host_name("vis_flash_r64_80")]] [[kernel]] decltype(vis_flash_r64<80>) vis_flash_r64<80>;
