// bihaba-serve — kernel encoder audio Qwen3-ASR (AuT) (Created by Boy Barley, Bihaba — Team Pasai Aceh)
// Terpisah dari kernels.metal: jalur teks tidak tersentuh. GEMM memakai vis_gemm_k16 dari qwen35_vision.metal
// (dikompilasi sebagai library kedua); di sini hanya kernel khusus audio. Bobot fp16 (dari bf16 saat muat),
// akumulasi float, aliran residual float32. Rujukan kebenaran: scripts/cek_asr_encoder.py (numpy, cos 1.0 vs mlx-audio).
#include <metal_stdlib>
using namespace metal;

inline float au_erf(float x) {   // Abramowitz–Stegun 7.1.26 (sama dengan vis_erf)
    const float s = x < 0.0f ? -1.0f : 1.0f;
    x = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * x);
    const float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-x * x);
    return s * y;
}
inline float au_gelu(float x) { return 0.5f * x * (1.0f + au_erf(x * 0.7071067811865476f)); }

struct AuConvP { int nch, F, T, C, Fo, To, Cout, order; };

// conv2d1: mel half [nch, F, T] (1 kanal) → GELU → half kanal-terakhir [nch, Fo, To, Cout]. Kernel 3×3, stride 2,
// padding 1; sumbu kernel pertama = frekuensi, kedua = waktu. w half [Cout, 3, 3].
kernel void au_conv1(device const half* mel [[buffer(0)]], device const half* w [[buffer(1)]], device const half* b [[buffer(2)]],
                     device half* out [[buffer(3)]], constant AuConvP& p [[buffer(4)]],
                     uint3 gid [[thread_position_in_grid]])
{
    const int co = int(gid.x), pix = int(gid.y), ch = int(gid.z);
    if (co >= p.Cout || pix >= p.Fo * p.To) return;
    const int fo = pix / p.To, to = pix % p.To;
    float acc = float(b[co]);
    for (int i = 0; i < 3; ++i) {
        const int fi = fo * 2 - 1 + i;
        if (fi < 0 || fi >= p.F) continue;
        for (int j = 0; j < 3; ++j) {
            const int ti = to * 2 - 1 + j;
            if (ti < 0 || ti >= p.T) continue;
            acc += float(mel[(long(ch) * p.F + fi) * p.T + ti]) * float(w[co * 9 + i * 3 + j]);
        }
    }
    out[((long(ch) * p.Fo + fo) * p.To + to) * p.Cout + co] = half(au_gelu(acc));
}

// im2col untuk conv 3×3 s2 p1: in half [nch, F, T, C] → kolom half [baris, 9·C], kolom k = (i·3 + j)·C + c
// (bobot disusun ulang ke [Cout, 3, 3, C] saat muat). order 0: baris (ch, fo, to); order 1: baris (ch, to, fo) —
// conv3 memakai order 1 supaya keluaran GEMM-nya per (ch, to) = 16 frek × 480 kanal berurutan = masukan conv_out.
kernel void au_im2col(device const half* in [[buffer(0)]], device half* cols [[buffer(1)]], constant AuConvP& p [[buffer(2)]],
                      uint2 gid [[thread_position_in_grid]])
{
    const int kv = int(gid.x), row = int(gid.y);          // kv: indeks half4 dalam 9·C
    const int K4 = 9 * p.C / 4, rows = p.nch * p.Fo * p.To;
    if (kv >= K4 || row >= rows) return;
    int ch, fo, to;
    if (p.order == 0) { to = row % p.To; fo = (row / p.To) % p.Fo; ch = row / (p.To * p.Fo); }
    else              { fo = row % p.Fo; to = (row / p.Fo) % p.To; ch = row / (p.Fo * p.To); }
    const int k = kv * 4, tap = k / p.C, c = k % p.C;
    const int fi = fo * 2 - 1 + tap / 3, ti = to * 2 - 1 + tap % 3;
    half4 v = half4(0.0h);
    if (fi >= 0 && fi < p.F && ti >= 0 && ti < p.T)
        v = *((const device half4*)(in + ((long(ch) * p.F + fi) * p.T + ti) * p.C + c));
    *((device half4*)(cols + long(row) * (9 * p.C) + k)) = v;
}

// LayerNorm float → half dengan eps sebagai parameter (vis_layernorm memakai 1e-6 tetap; encoder audio 1e-5).
kernel void au_layernorm(device const float* x [[buffer(0)]], device const half* w [[buffer(1)]], device const half* b [[buffer(2)]],
                         device half* y [[buffer(3)]], constant int& D [[buffer(4)]], constant float& eps [[buffer(5)]],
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
    const float inv = rsqrt(vt / float(D) + eps);
    device half* yr = y + long(row) * D;
    for (int i = int(tid); i < D; i += int(ntg)) yr[i] = half((xr[i] - mean) * inv * float(w[i]) + float(b[i]));
}

// Atensi block-diagonal per jendela (≤ AU_WMAX token), head_dim 64. qkv float [N, 3·D] (q | k | v, tiap [heads, 64]),
// keluaran half [N, D]. Grid (jumlah jendela, heads), 128 thread; K dan V jendela di threadgroup (half), tiap thread satu
// baris query dengan softmax online (float). Skala q = 1/sqrt(64) seperti AudioAttention (q·scale lalu SDPA scale 1).
constant constexpr int AU_WMAX = 112;
constant constexpr int AU_HD = 64;
struct AuAttnP { int N, win, D; float scale; };
[[max_total_threads_per_threadgroup(128)]]
kernel void au_attn_win(device const float* qkv [[buffer(0)]], device half* out [[buffer(1)]], constant AuAttnP& p [[buffer(2)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half Ks[AU_WMAX * AU_HD], Vs[AU_WMAX * AU_HD];
    const int w0 = int(tg.x) * p.win, h = int(tg.y);
    const int wl = min(p.win, p.N - w0);
    const long ld = 3L * p.D;
    for (int idx = int(tid); idx < wl * AU_HD; idx += 128) {
        const int r = idx / AU_HD, d = idx % AU_HD;
        const long base = long(w0 + r) * ld + h * AU_HD + d;
        Ks[idx] = half(qkv[base + p.D]);
        Vs[idx] = half(qkv[base + 2 * p.D]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) >= wl) return;
    const device float* qr = qkv + long(w0 + int(tid)) * ld + h * AU_HD;
    float q[AU_HD], acc[AU_HD];
    for (int d = 0; d < AU_HD; ++d) { q[d] = qr[d] * p.scale; acc[d] = 0.0f; }
    float m = -1e30f, l = 0.0f;
    for (int j = 0; j < wl; ++j) {
        float s = 0.0f;
        for (int d = 0; d < AU_HD; ++d) s += q[d] * float(Ks[j * AU_HD + d]);
        const float mn = max(m, s), a = exp(m - mn), pj = exp(s - mn);
        l = l * a + pj;
        for (int d = 0; d < AU_HD; ++d) acc[d] = acc[d] * a + pj * float(Vs[j * AU_HD + d]);
        m = mn;
    }
    const float inv = 1.0f / l;
    device half* o = out + long(w0 + int(tid)) * p.D + h * AU_HD;
    for (int d = 0; d < AU_HD; ++d) o[d] = half(acc[d] * inv);
}
