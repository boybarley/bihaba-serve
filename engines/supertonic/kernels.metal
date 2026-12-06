// bihaba-serve — kernel Metal Supertonic 3 (Created by Boy Barley, Bihaba — Team Pasai Aceh)
// GEMM memakai vis_gemm_k16 dari qwen35_vision.metal (half × half → float). Di sini hanya kernel khusus vocoder.
// Tata letak aktivasi: [T, C] (waktu × kanal, kanal bersebelahan).
#include <metal_stdlib>
using namespace metal;

// ST_ACT: tipe aktivasi masukan GEMM. half (bawaan, GEMM vis_gemm_k16) atau float (jalur presisi, st_gemm_f32);
// dipilih host lewat preprocessorMacros saat kompilasi.
#ifndef ST_ACT
#define ST_ACT half
#endif

// cols[t][k·C + c] = aff(x[max(t − (K−1−k)·dil, 0)][c])  →  conv kausal dengan bantalan "edge" (ONNX Pad mode=edge,
// kiri (K−1)·dil). aff: opsional x·sc[c] + sh[c] (BatchNorm inferensi dilipat ke sini).
struct StColP { int T, C, K, dil, affine; };
kernel void st_im2col(device const float* x [[buffer(0)]], device ST_ACT* cols [[buffer(1)]],
                      device const float* sc [[buffer(2)]], device const float* sh [[buffer(3)]],
                      constant StColP& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]])
{
    const int i = int(gid.x), t = int(gid.y), KC = p.K * p.C;
    if (i >= KC || t >= p.T) return;
    const int k = i / p.C, c = i - k * p.C;
    const int ts = max(t - (p.K - 1 - k) * p.dil, 0);
    float v = x[long(ts) * p.C + c];
    if (p.affine) v = v * sc[c] + sh[c];
    cols[long(t) * KC + i] = ST_ACT(v);
}

inline float st_tg_max(float v, threadgroup float* red, uint sg, uint lane, uint nsg) {
    v = simd_max(v);
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = red[0];
    for (uint i = 1; i < nsg; ++i) r = max(r, red[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

inline float st_tg_sum(float v, threadgroup float* red, uint sg, uint lane, uint nsg) {
    v = simd_sum(v);
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = 0.0f;
    for (uint i = 0; i < nsg; ++i) r += red[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// ConvNeXt: dwconv (K ≤ 7, dilasi, bantalan edge kiri padL / kanan sisanya, per cabang batch) + LayerNorm kanal.
// Baris r = b·T + t; indeks sumber dijepit ke [0, T−1] di dalam cabangnya (= ONNX Pad mode=edge). Satu threadgroup
// (256) per baris; C ≤ 1024. Vocoder: K 7, padL 6·dil (kausal). Vector estimator: K 5, pad dari graf.
struct StDwP { int T, C, dil, K, padL; float eps; };
kernel void st_dwconv_ln(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                         device const float* b [[buffer(2)]], device const float* g [[buffer(3)]],
                         device const float* be [[buffer(4)]], device ST_ACT* y [[buffer(5)]],
                         constant StDwP& p [[buffer(6)]],
                         uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint tn [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float red[32];
    const uint nsg = (tn + 31) / 32;
    const int t = int(r) % p.T, base = int(r) - t;
    float v[4];
    int n = 0;
    float s = 0.0f;
    for (int c = int(tid); c < p.C && n < 4; c += int(tn)) {
        float a = b[c];
        for (int k = 0; k < p.K; ++k) {
            const int ts = clamp(t - p.padL + k * p.dil, 0, p.T - 1);
            a += w[c * p.K + k] * x[long(base + ts) * p.C + c];
        }
        v[n++] = a; s += a;
    }
    const float mean = st_tg_sum(s, red, sg, lane, nsg) / float(p.C);
    float q = 0.0f;
    for (int i = 0; i < n; ++i) { const float d = v[i] - mean; q += d * d; }
    const float inv = rsqrt(st_tg_sum(q, red, sg, lane, nsg) / float(p.C) + p.eps);
    n = 0;
    for (int c = int(tid); c < p.C && n < 4; c += int(tn), ++n)
        y[long(r) * p.C + c] = ST_ACT((v[n] - mean) * inv * g[c] + be[c]);
}

// h = (h + gamma[c] · y) · m[baris]   (layer scale ConvNeXt; gamma tidak dilipat ke bobot half agar presisi terjaga;
// m = mask laten per baris, opsional)
struct StResP { int R, C, use_mask; };
kernel void st_res_gamma(device float* h [[buffer(0)]], device const float* y [[buffer(1)]],
                         device const float* g [[buffer(2)]], device const float* m [[buffer(3)]],
                         constant StResP& p [[buffer(4)]], uint i [[thread_position_in_grid]])
{
    if (int(i) >= p.R * p.C) return;
    const float v = h[i] + g[int(i) % p.C] * y[i];
    h[i] = p.use_mask ? v * m[int(i) / p.C] : v;
}

// PReLU satu kemiringan → half
kernel void st_prelu_half(device const float* x [[buffer(0)]], device ST_ACT* y [[buffer(1)]],
                          constant float& a [[buffer(2)]], constant int& n [[buffer(3)]],
                          uint i [[thread_position_in_grid]])
{
    if (int(i) >= n) return;
    const float v = x[i];
    y[i] = ST_ACT(v >= 0.0f ? v : a * v);
}

// ─── jalur presisi: GEMM float32 C[M,N] = A[M,K] · W[N,K]^T (+ bias) (EPI 2: GELU erf), ubin 16×16 ───────────────
inline float st_erf(float x) {   // Abramowitz–Stegun 7.1.26, galat maks 1.5e-7 (sama dengan vis_erf)
    const float s = x < 0.0f ? -1.0f : 1.0f;
    x = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * x);
    const float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * precise::exp(-x * x);
    return s * y;
}
struct StGemmP { int M, N, K, epi, has_bias; };
kernel void st_gemm_f32(device const float* A [[buffer(0)]], device const float* W [[buffer(1)]],
                        device const float* bias [[buffer(2)]], device float* Cm [[buffer(3)]],
                        constant StGemmP& p [[buffer(4)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint2 lt [[thread_position_in_threadgroup]])
{
    threadgroup float As[16][17], Ws[16][17];
    const int tx = int(lt.x), ty = int(lt.y);
    const int m = int(tg.y) * 16 + ty, n = int(tg.x) * 16 + tx, nw = int(tg.x) * 16 + ty;
    float acc = 0.0f;
    for (int k0 = 0; k0 < p.K; k0 += 16) {
        const int k = k0 + tx;
        As[ty][tx] = (m < p.M && k < p.K) ? A[long(m) * p.K + k] : 0.0f;
        Ws[ty][tx] = (nw < p.N && k < p.K) ? W[long(nw) * p.K + k] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 16; ++kk) acc = fma(As[ty][kk], Ws[tx][kk], acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (m >= p.M || n >= p.N) return;
    float v = acc + (p.has_bias ? bias[n] : 0.0f);
    if (p.epi == 2) v = 0.5f * v * (1.0f + st_erf(v * 0.7071067811865476f));
    Cm[long(m) * p.N + n] = v;
}

// ─── vector estimator (jalur float) ──────────────────────────────────────────────────────────────────────────
// h[r, c] = (h[r, c] + vec[c]) · m[r]   (vec opsional: embedding waktu per blok)
struct StRowP { int R, C, has_vec; };
kernel void st_row_add_mask(device float* h [[buffer(0)]], device const float* vec [[buffer(1)]],
                            device const float* m [[buffer(2)]], constant StRowP& p [[buffer(3)]],
                            uint i [[thread_position_in_grid]])
{
    if (int(i) >= p.R * p.C) return;
    const float v = h[i] + (p.has_vec ? vec[int(i) % p.C] : 0.0f);
    h[i] = v * m[int(i) / p.C];
}

// RoPE setengah-putar per kepala: x1 = q[.., j], x2 = q[.., half + j];
// (x1·cos − x2·sin, x1·sin + x2·cos); tabel cos/sin [L, half] dihitung host (posisi / panjang · theta).
struct StRopeP { int R, L, H, D, hf, ld; };
kernel void st_rope(device float* q [[buffer(0)]], device const float* cs [[buffer(1)]], device const float* sn [[buffer(2)]],
                    constant StRopeP& p [[buffer(3)]], uint2 gid [[thread_position_in_grid]])
{
    const int i = int(gid.x), r = int(gid.y);
    if (i >= p.H * p.hf || r >= p.R) return;
    const int h = i / p.hf, j = i - h * p.hf, t = r % p.L;
    device float* x = q + long(r) * p.ld + h * p.D;
    const float c = cs[t * p.hf + j], s = sn[t * p.hf + j];
    const float x1 = x[j], x2 = x[p.hf + j];
    x[j] = x1 * c - x2 * s;
    x[p.hf + j] = x1 * s + x2 * c;
}

// Atensi silang: satu threadgroup per (baris kueri r, kepala h). Cabang b = r / L memakai K/V baris b·Lk .. b·Lk+Lk−1.
// skor = q·k / scale → softmax (stabil) → Σ p·v. Kunci tanpa mask (teks batch 1 selalu penuh). Lk ≤ 1024, D ≤ 128.
struct StAttnP { int L, Lk, H, D, ld, kv_ld; float scale; };
kernel void st_attn(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                    device const float* v [[buffer(2)]], device float* o [[buffer(3)]],
                    constant StAttnP& p [[buffer(4)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint2 tn2 [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sc[1024], qs[128], red[32];
    const uint tn = tn2.x;   // grid 2D → atribut posisi harus bertipe vektor sama
    const uint nsg = (tn + 31) / 32;
    const int r = int(tg.x), h = int(tg.y), b = r / p.L;
    const device float* qr = q + long(r) * p.ld + h * p.D;
    for (int d = int(tid); d < p.D; d += int(tn)) qs[d] = qr[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device float* kb = k + long(b) * p.Lk * p.kv_ld + h * p.D;
    float mx = -INFINITY;
    for (int j = int(tid); j < p.Lk; j += int(tn)) {
        const device float* kj = kb + long(j) * p.kv_ld;
        float s = 0.0f;
        for (int d = 0; d < p.D; ++d) s = fma(qs[d], kj[d], s);
        s = s / p.scale;
        sc[j] = s; mx = max(mx, s);
    }
    mx = st_tg_max(mx, red, sg, lane, nsg);
    float sum = 0.0f;
    for (int j = int(tid); j < p.Lk; j += int(tn)) { const float e = precise::exp(sc[j] - mx); sc[j] = e; sum += e; }
    sum = st_tg_sum(sum, red, sg, lane, nsg);   // berisi barrier → sc terlihat semua thread
    const device float* vb = v + long(b) * p.Lk * p.kv_ld + h * p.D;
    for (int d = int(tid); d < p.D; d += int(tn)) {
        float a = 0.0f;
        for (int j = 0; j < p.Lk; ++j) a = fma(sc[j], vb[long(j) * p.kv_ld + d], a);
        o[long(r) * p.ld + h * p.D + d] = a / sum;
    }
}

// h = LN(h + y · m) · m   (residu atensi + LayerNorm pasca, per baris; C ≤ 1024)
struct StLnP { int C; float eps; };
kernel void st_add_ln(device float* h [[buffer(0)]], device const float* y [[buffer(1)]],
                      device const float* m [[buffer(2)]], device const float* w [[buffer(3)]],
                      device const float* be [[buffer(4)]], constant StLnP& p [[buffer(5)]],
                      uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint tn [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float red[32];
    const uint nsg = (tn + 31) / 32;
    const float mr = m[r];
    float v[4];
    int n = 0;
    float s = 0.0f;
    for (int c = int(tid); c < p.C && n < 4; c += int(tn)) {
        const float a = h[long(r) * p.C + c] + y[long(r) * p.C + c] * mr;
        v[n++] = a; s += a;
    }
    const float mean = st_tg_sum(s, red, sg, lane, nsg) / float(p.C);
    float q = 0.0f;
    for (int i = 0; i < n; ++i) { const float d = v[i] - mean; q += d * d; }
    const float inv = rsqrt(st_tg_sum(q, red, sg, lane, nsg) / float(p.C) + p.eps);
    n = 0;
    for (int c = int(tid); c < p.C && n < 4; c += int(tn), ++n)
        h[long(r) * p.C + c] = ((v[n] - mean) * inv * w[c] + be[c]) * mr;
}
