// bihaba-serve — kernel Metal Supertonic 3 (Created by Boy Barley, Bihaba — Team Pasai Aceh)
// GEMM memakai vis_gemm_k16 dari qwen35_vision.metal (half × half → float). Di sini hanya kernel khusus vocoder.
// Tata letak aktivasi: [T, C] (waktu × kanal, kanal bersebelahan).
#include <metal_stdlib>
using namespace metal;

// cols[t][k·C + c] = aff(x[max(t − (K−1−k)·dil, 0)][c])  →  conv kausal dengan bantalan "edge" (ONNX Pad mode=edge,
// kiri (K−1)·dil). aff: opsional x·sc[c] + sh[c] (BatchNorm inferensi dilipat ke sini).
struct StColP { int T, C, K, dil, affine; };
kernel void st_im2col(device const float* x [[buffer(0)]], device half* cols [[buffer(1)]],
                      device const float* sc [[buffer(2)]], device const float* sh [[buffer(3)]],
                      constant StColP& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]])
{
    const int i = int(gid.x), t = int(gid.y), KC = p.K * p.C;
    if (i >= KC || t >= p.T) return;
    const int k = i / p.C, c = i - k * p.C;
    const int ts = max(t - (p.K - 1 - k) * p.dil, 0);
    float v = x[long(ts) * p.C + c];
    if (p.affine) v = v * sc[c] + sh[c];
    cols[long(t) * KC + i] = half(v);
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

// ConvNeXt: dwconv k7 kausal (edge, dilasi) + LayerNorm kanal → half. Satu threadgroup (256) per baris waktu; C ≤ 1024.
struct StDwP { int T, C, dil; float eps; };
kernel void st_dwconv_ln(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                         device const float* b [[buffer(2)]], device const float* g [[buffer(3)]],
                         device const float* be [[buffer(4)]], device half* y [[buffer(5)]],
                         constant StDwP& p [[buffer(6)]],
                         uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint tn [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float red[32];
    const uint nsg = (tn + 31) / 32;
    float v[4];
    int n = 0;
    float s = 0.0f;
    for (int c = int(tid); c < p.C && n < 4; c += int(tn)) {
        float a = b[c];
        for (int k = 0; k < 7; ++k) {
            const int ts = max(int(t) - (6 - k) * p.dil, 0);
            a += w[c * 7 + k] * x[long(ts) * p.C + c];
        }
        v[n++] = a; s += a;
    }
    const float mean = st_tg_sum(s, red, sg, lane, nsg) / float(p.C);
    float q = 0.0f;
    for (int i = 0; i < n; ++i) { const float d = v[i] - mean; q += d * d; }
    const float inv = rsqrt(st_tg_sum(q, red, sg, lane, nsg) / float(p.C) + p.eps);
    n = 0;
    for (int c = int(tid); c < p.C && n < 4; c += int(tn), ++n)
        y[long(t) * p.C + c] = half((v[n] - mean) * inv * g[c] + be[c]);
}

// h += gamma[c] · y   (layer scale ConvNeXt; gamma tidak dilipat ke bobot half agar tidak kehilangan presisi)
kernel void st_res_gamma(device float* h [[buffer(0)]], device const float* y [[buffer(1)]],
                         device const float* g [[buffer(2)]], constant int2& tc [[buffer(3)]],
                         uint i [[thread_position_in_grid]])
{
    if (int(i) >= tc.x * tc.y) return;
    h[i] += g[int(i) % tc.y] * y[i];
}

// PReLU satu kemiringan → half
kernel void st_prelu_half(device const float* x [[buffer(0)]], device half* y [[buffer(1)]],
                          constant float& a [[buffer(2)]], constant int& n [[buffer(3)]],
                          uint i [[thread_position_in_grid]])
{
    if (int(i) >= n) return;
    const float v = x[i];
    y[i] = half(v >= 0.0f ? v : a * v);
}
