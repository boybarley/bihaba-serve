// bihaba-inkling — Metal kernels for Inkling 2 Mini (inkling2_loop), Bihaba-Metal.
// Created by Boy Barley (Bihaba — Team Pasai Aceh), written with Claude.
//
// Reference: mlx-vlm models/inkling2 (ec9a754). Every kernel keeps the rounding points of that reference:
// a value that MLX holds as bfloat16 is rounded here with rbf() at the same place, and accumulations are f32.
// Activations live in f32 device buffers; "bf16-valued" means the float holds an exactly representable bf16.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ---------------------------------------------------------------------------------------------- bf16 helpers
inline float bf(ushort b) { return as_type<float>(uint(b) << 16); }
inline float rbf(float x) {                       // round to nearest even bf16, kept as float
    uint u = as_type<uint>(x);
    if ((u & 0x7f800000u) == 0x7f800000u) return x;   // inf / nan unchanged
    u += 0x7fffu + ((u >> 16) & 1u);
    return as_type<float>(u & 0xffff0000u);
}
inline ushort tobf(float x) { return ushort(as_type<uint>(rbf(x)) >> 16); }

// ---------------------------------------------------------------------------------------------- affine 8-bit matvec
// y[n] = sum_k (scale*q + bias) * x[k], group 64; W uint32 [N, K/4], scales/biases bf16 [N, K/64].
// One SIMD group per output row, 8 rows per threadgroup. round_out: 1 -> bf16-valued output (MLX bf16 matmul).
struct QmvP { uint N; uint K; uint round_out; float mul; };
kernel void qmv8(device const uint* W [[buffer(0)]], device const ushort* S [[buffer(1)]],
                 device const ushort* B [[buffer(2)]], device const float* x [[buffer(3)]],
                 device float* y [[buffer(4)]], constant QmvP& p [[buffer(5)]],
                 uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]]) {
    const uint n = tg * 8 + sg;
    if (n >= p.N) return;
    const uint words = p.K / 4, groups = p.K / 64;
    device const uint* w = W + (ulong)n * words;
    device const ushort* s = S + (ulong)n * groups;
    device const ushort* b = B + (ulong)n * groups;
    float acc = 0.0f;
    for (uint i = lane; i < words; i += 32) {
        const uint q = w[i];
        const uint g = i / 16;
        const float sc = bf(s[g]), bi = bf(b[g]);
        const uint k = i * 4;
        acc += (sc * float(q & 0xff) + bi) * x[k] + (sc * float((q >> 8) & 0xff) + bi) * x[k + 1]
             + (sc * float((q >> 16) & 0xff) + bi) * x[k + 2] + (sc * float(q >> 24) + bi) * x[k + 3];
    }
    acc = simd_sum(acc);
    if (lane == 0) { acc *= p.mul; y[n] = p.round_out ? rbf(acc) : acc; }
}

// Dense bf16 matvec: y[n] = sum_k W[n,k] x[k] (W bf16 [N, K]); used for sink_proj, gate_weight-free paths.
kernel void mv_bf16(device const ushort* W [[buffer(0)]], device const float* x [[buffer(1)]],
                    device float* y [[buffer(2)]], constant QmvP& p [[buffer(3)]],
                    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const uint n = tg * 8 + sg;
    if (n >= p.N) return;
    device const ushort* w = W + (ulong)n * p.K;
    float acc = 0.0f;
    for (uint k = lane; k < p.K; k += 32) acc += bf(w[k]) * x[k];
    acc = simd_sum(acc);
    if (lane == 0) { acc *= p.mul; y[n] = p.round_out ? rbf(acc) : acc; }
}

// ---------------------------------------------------------------------------------------------- RMSNorm
// y = x * rsqrt(mean(x^2) + eps) [* w]; one threadgroup of 256 threads per vector (rows of a [R, D] block).
struct NormP { uint D; float eps; uint has_w; uint round_out; };
kernel void rmsnorm(device const float* x [[buffer(0)]], device const ushort* w [[buffer(1)]],
                    device float* y [[buffer(2)]], constant NormP& p [[buffer(3)]],
                    uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    device const float* xr = x + (ulong)row * p.D;
    device float* yr = y + (ulong)row * p.D;
    float s = 0.0f;
    for (uint i = t; i < p.D; i += 256) s += xr[i] * xr[i];
    s = simd_sum(s);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0; i < 8; ++i) tot += part[i];
    const float r = metal::precise::rsqrt(tot / float(p.D) + p.eps);
    for (uint i = t; i < p.D; i += 256) {
        float v = xr[i] * r;
        if (p.has_w) v *= bf(w[i]);
        yr[i] = p.round_out ? rbf(v) : v;
    }
}

// Embedding row from an 8-bit affine table, rounded to bf16 (QuantizedEmbedding output dtype).
struct EmbP { uint D; uint token; };
kernel void embed8(device const uint* W [[buffer(0)]], device const ushort* S [[buffer(1)]],
                   device const ushort* B [[buffer(2)]], device float* y [[buffer(3)]],
                   constant EmbP& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.D) return;
    const ulong row = p.token;
    const uint q = (W[row * (p.D / 4) + i / 4] >> (8 * (i % 4))) & 0xff;
    const uint g = i / 64;
    y[i] = rbf(bf(S[row * (p.D / 64) + g]) * float(q) + bf(B[row * (p.D / 64) + g]));
}

// ---------------------------------------------------------------------------------------------- attention residual
// _attention_residual: states [R, D] f32 (blocks then partial), queries [Q, D] f32.
// keys = rmsnorm(states) (no weight, eps 1e-6); score[r][q] = keys_r . query_q * D^-0.5; softmax over r;
// out[q] = sum_r w * keys_r. One threadgroup (256 threads). R <= 8, Q <= 4.
struct ResP { uint D; uint R; uint Q; uint norm; };
kernel void attn_residual(device const float* states [[buffer(0)]], device const float* query [[buffer(1)]],
                          device float* out [[buffer(2)]], constant ResP& p [[buffer(3)]],
                          uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8][8];
    threadgroup float inv[8];
    threadgroup float wts[8][4];
    // inverse RMS of each state
    for (uint r = 0; r < p.R; ++r) {
        float s = 0.0f;
        for (uint i = t; i < p.D; i += 256) { const float v = states[r * p.D + i]; s += v * v; }
        s = simd_sum(s);
        if (lane == 0) part[r][sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < p.R) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += part[t][i];
        inv[t] = p.norm ? metal::precise::rsqrt(tot / float(p.D) + 1e-6f) : 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // scores: keys_r . query_q
    for (uint q = 0; q < p.Q; ++q) {
        for (uint r = 0; r < p.R; ++r) {
            float s = 0.0f;
            for (uint i = t; i < p.D; i += 256) s += (states[r * p.D + i] * inv[r]) * query[q * p.D + i];
            s = simd_sum(s);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0) part[r][sg] = s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t == 0) {
                float tot = 0.0f;
                for (uint i = 0; i < 8; ++i) tot += part[r][i];
                wts[r][q] = tot * metal::precise::rsqrt(float(p.D));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < p.Q) {   // softmax over r
        float m = -INFINITY;
        for (uint r = 0; r < p.R; ++r) m = max(m, wts[r][t]);
        float z = 0.0f;
        for (uint r = 0; r < p.R; ++r) { wts[r][t] = metal::precise::exp(wts[r][t] - m); z += wts[r][t]; }
        for (uint r = 0; r < p.R; ++r) wts[r][t] /= z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint q = 0; q < p.Q; ++q)
        for (uint i = t; i < p.D; i += 256) {
            float acc = 0.0f;
            for (uint r = 0; r < p.R; ++r) acc += wts[r][q] * (states[r * p.D + i] * inv[r]);
            out[q * p.D + i] = acc;
        }
}

// ---------------------------------------------------------------------------------------------- message controller
// pair = [rmsnorm(x), rmsnorm(m)] (no weight) -> bf16; hidden = bf16(pair @ down^T) [rank];
// forget = tanh(hidden @ forget^T), gain = tanh(hidden @ gain^T); out = (1 - forget) * x + gain * m. All f32 vectors.
struct CtlP { uint D; uint rank; float eps; };
kernel void msg_controller(device const float* x [[buffer(0)]], device const float* m [[buffer(1)]],
                           device const ushort* down [[buffer(2)]], device const ushort* fw [[buffer(3)]],
                           device const ushort* gw [[buffer(4)]], device float* out [[buffer(5)]],
                           constant CtlP& p [[buffer(6)]], uint t [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[2][8];
    threadgroup float hid[128];
    threadgroup float rs[2];
    float sx = 0.0f, sm = 0.0f;
    for (uint i = t; i < p.D; i += 256) { sx += x[i] * x[i]; sm += m[i] * m[i]; }
    sx = simd_sum(sx); sm = simd_sum(sm);
    if (lane == 0) { part[0][sg] = sx; part[1][sg] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 2) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += part[t][i];
        rs[t] = metal::precise::rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // hidden: one SIMD group per rank row (8 groups, loop over rows)
    for (uint r = sg; r < p.rank; r += 8) {
        device const ushort* w = down + (ulong)r * 2 * p.D;
        float acc = 0.0f;
        for (uint i = lane; i < p.D; i += 32) {
            acc += bf(w[i]) * rbf(x[i] * rs[0]);
            acc += bf(w[p.D + i]) * rbf(m[i] * rs[1]);
        }
        acc = simd_sum(acc);
        if (lane == 0) hid[r] = rbf(acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < p.D; i += 256) {
        float f = 0.0f, g = 0.0f;
        for (uint r = 0; r < p.rank; ++r) { f += hid[r] * bf(fw[(ulong)i * p.rank + r]); g += hid[r] * bf(gw[(ulong)i * p.rank + r]); }
        out[i] = (1.0f - metal::precise::tanh(f)) * x[i] + metal::precise::tanh(g) * m[i];
    }
}

// ---------------------------------------------------------------------------------------------- short convolutions
// Static depthwise conv over the last W inputs (state holds W-1 previous inputs, f32, oldest first):
// result = bf16((sum_j xv_j * w[c][j] + input) / divisor) [+ residual]; output rounded to bf16 if round_out.
// Shifts the state window by one.
struct ConvP { uint C; uint W; float divisor; uint has_res; uint round_out; };
kernel void sconv(device float* state [[buffer(0)]], device const ushort* w [[buffer(1)]],
                  device const float* x [[buffer(2)]], device const float* res [[buffer(3)]],
                  device float* out [[buffer(4)]], constant ConvP& p [[buffer(5)]],
                  uint c [[thread_position_in_grid]]) {
    if (c >= p.C) return;
    const uint W = p.W;
    const float input = x[c];
    float value = 0.0f;
    for (uint j = 0; j < W; ++j) {
        const float xv = j < W - 1 ? state[j * p.C + c] : input;
        value = value + xv * bf(w[c * W + j]);
    }
    float result = rbf((value + input) / p.divisor);
    if (p.has_res) result += res[c];
    out[c] = p.round_out ? rbf(result) : result;
    for (uint j = 0; j + 1 < W - 1; ++j) state[j * p.C + c] = state[(j + 1) * p.C + c];
    state[(W - 2) * p.C + c] = input;
}

// Dynamic conv (full-attention k/v): weights[h][c][lag] = static[lag][h*hd+c] + dyn[h*W+lag];
// out = sum_{lag=0..W-1} x_{t-lag} * weight (lag 0 = current input); result bf16((out + input) / divisor).
struct DConvP { uint C; uint W; uint hd; float divisor; };
kernel void dconv(device float* state [[buffer(0)]], device const ushort* stat [[buffer(1)]],
                  device const float* dyn [[buffer(2)]], device const float* x [[buffer(3)]],
                  device float* out [[buffer(4)]], constant DConvP& p [[buffer(5)]],
                  uint c [[thread_position_in_grid]]) {
    if (c >= p.C) return;
    const uint W = p.W, h = c / p.hd;
    const float input = x[c];
    float acc = 0.0f;
    for (uint lag = 0; lag < W; ++lag) {
        const float v = lag == 0 ? input : state[(W - 1 - lag) * p.C + c];
        const float wt = bf(stat[lag * p.C + c]) + dyn[h * W + lag];
        acc = acc + v * wt;
    }
    out[c] = rbf((acc + input) / p.divisor);
    for (uint j = 0; j + 1 < W - 1; ++j) state[j * p.C + c] = state[(j + 1) * p.C + c];
    state[(W - 2) * p.C + c] = input;
}

// ---------------------------------------------------------------------------------------------- head preparation
// Decode path of inkling2_prepare_attention_heads: q *= q_scale then l2-clip (per head, 128), k l2-clip,
// v RMSNorm without gamma, r *= rel_scale then l2-clip (per head, 16). tau scales q and r (full attention, long
// context). Writes q, r into f32 scratch (bf16-valued) and k, v as bf16 into the KV cache slot.
struct PrepP { uint heads; uint kv; float clip; float rel_clip; float eps; float tau; };
kernel void prep_heads(device float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                       device const float* v [[buffer(2)]], device float* r [[buffer(3)]],
                       device const ushort* qs [[buffer(4)]], device const ushort* rs [[buffer(5)]],
                       device ushort* kc [[buffer(6)]], device ushort* vc [[buffer(7)]],
                       constant PrepP& p [[buffer(8)]], uint slot [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    if (slot >= p.heads + 2 * p.kv) {
        const uint head = slot - p.heads - 2 * p.kv;
        if (head >= p.heads || lane >= 16) return;
        float sum = 0.0f, own = 0.0f;
        for (uint i = 0; i < 16; ++i) {
            const float xv = r[head * 16 + i] * bf(rs[head * 16 + i]);
            sum += xv * xv;
            if (i == lane) own = xv;
        }
        const float f = p.rel_clip / (metal::precise::sqrt(sum) + 1e-6f);
        float o = rbf(own * (f > 1.0f ? 1.0f : f));
        if (p.tau != 1.0f) o = rbf(o * p.tau);
        r[head * 16 + lane] = o;   // every lane has read all 16 inputs above (lockstep SIMD group)
        return;
    }
    const bool query = slot < p.heads, value = slot >= p.heads + p.kv;
    const uint head = query ? slot : slot - p.heads - (value ? p.kv : 0);
    const uint off = head * 128 + lane * 4;
    float xs[4], sum = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        xs[i] = query ? q[off + i] : (value ? v[off + i] : k[off + i]);
        if (query) xs[i] *= bf(qs[off + i]);
        sum += xs[i] * xs[i];
    }
    sum = simd_sum(sum);
    float f;
    if (value) f = metal::precise::rsqrt(sum / 128.0f + p.eps);
    else { const float ratio = p.clip / (metal::precise::sqrt(sum) + 1e-6f); f = ratio > 1.0f ? 1.0f : ratio; }
    for (uint i = 0; i < 4; ++i) {
        float o = rbf(xs[i] * f);
        if (query) { if (p.tau != 1.0f) o = rbf(o * p.tau); q[off + i] = o; }
        else if (value) vc[off + i] = tobf(o);
        else kc[off + i] = tobf(o);
    }
}

// ---------------------------------------------------------------------------------------------- attention (decode)
// One threadgroup (256 threads) per query head. Keys/values bf16 in a ring of `cap` slots: position s lives in
// slot s % cap. score_s = (scale*q).k_s + bias(dist) with bias = bf16(r . rel_proj[:, dist]) for dist < extent,
// 0 otherwise (global), keys outside the window excluded; the sink is one more logit with a zero value.
struct AttP { uint heads; uint kv; uint pos; uint start; uint cap; uint extent; float scale; };
kernel void attend(device const float* q [[buffer(0)]], device const float* r [[buffer(1)]],
                   device const ushort* kc [[buffer(2)]], device const ushort* vc [[buffer(3)]],
                   device const ushort* relp [[buffer(4)]], device const float* sink [[buffer(5)]],
                   device float* sc [[buffer(6)]], device float* out [[buffer(7)]],
                   constant AttP& p [[buffer(8)]], uint h [[threadgroup_position_in_grid]],
                   uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float qs[128];
    threadgroup float rv[16];
    threadgroup float red[8];
    const uint kvh = h / (p.heads / p.kv);
    const uint n = p.pos - p.start + 1;
    device float* s = sc + (ulong)h * p.cap;
    if (t < 128) qs[t] = p.scale * q[h * 128 + t];
    if (t < 16) rv[t] = r[h * 16 + t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = sink[h];
    for (uint i = t; i < n; i += 256) {
        const uint pos = p.start + i;
        device const ushort* kr = kc + ((ulong)(pos % p.cap) * p.kv + kvh) * 128;
        float d = 0.0f;
        for (uint j = 0; j < 128; ++j) d += qs[j] * bf(kr[j]);
        const uint dist = p.pos - pos;
        if (dist < p.extent) {
            float acc = 0.0f;
            for (uint j = 0; j < 16; ++j) acc += rv[j] * bf(relp[j * p.extent + dist]);
            d += rbf(acc);
        }
        s[i] = d;
        m = max(m, d);
    }
    m = simd_max(m);
    if (lane == 0) red[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = red[0];
    for (uint i = 1; i < 8; ++i) m = max(m, red[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float z = 0.0f;
    for (uint i = t; i < n; i += 256) { const float e = metal::precise::exp(s[i] - m); s[i] = e; z += e; }
    z = simd_sum(z);
    if (lane == 0) red[sg] = z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = metal::precise::exp(sink[h] - m);
    for (uint i = 0; i < 8; ++i) tot += red[i];
    if (t < 128) {
        float acc = 0.0f;
        for (uint i = 0; i < n; ++i) {
            const uint pos = p.start + i;
            acc += s[i] * bf(vc[((ulong)(pos % p.cap) * p.kv + kvh) * 128 + t]);
        }
        out[h * 128 + t] = rbf(acc / tot);
    }
}

// out = bf16(attn * sigmoid(gate)) (gate bf16-valued from qmv8)
kernel void gate_mul(device const float* a [[buffer(0)]], device const float* g [[buffer(1)]],
                     device float* out [[buffer(2)]], constant uint& n [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    out[i] = rbf(a[i] * (1.0f / (1.0f + metal::precise::exp(-g[i]))));
}

// ---------------------------------------------------------------------------------------------- MoE
// Router: scores = sigmoid(x . gate_weight_e) f32; top-k of (score + bias); weights = score / sum * route_scale.
struct RouteP { uint E; uint D; uint topk; float route_scale; };
kernel void route(device const float* x [[buffer(0)]], device const ushort* gw [[buffer(1)]],
                  device const float* bias [[buffer(2)]], device int* idx [[buffer(3)]],
                  device float* wts [[buffer(4)]], constant RouteP& p [[buffer(5)]],
                  uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float score[256];
    for (uint e = sg; e < p.E; e += 8) {
        device const ushort* w = gw + (ulong)e * p.D;
        float acc = 0.0f;
        for (uint i = lane; i < p.D; i += 32) acc += x[i] * bf(w[i]);
        acc = simd_sum(acc);
        if (lane == 0) score[e] = 1.0f / (1.0f + metal::precise::exp(-acc));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        uint chosen[16];
        float sum = 0.0f;
        for (uint k = 0; k < p.topk; ++k) {
            int best = -1; float bv = -INFINITY;
            for (uint e = 0; e < p.E; ++e) {
                bool used = false;
                for (uint j = 0; j < k; ++j) used |= chosen[j] == e;
                const float v = score[e] + bias[e];
                if (!used && v > bv) { bv = v; best = int(e); }
            }
            chosen[k] = uint(best);
            sum += score[best];
        }
        for (uint k = 0; k < p.topk; ++k) {
            idx[k] = int(chosen[k]);
            wts[k] = score[chosen[k]] / (sum + 1e-20f) * p.route_scale;
        }
    }
}

// Expert weight formats: NVFP4 (fmt 1): uint32 [E, N, K/8] (8 E2M1 values, value j at bits 4j), scales u8 E4M3
// [E, N, K/16], per-expert global scale f32 [E]. Affine 4-bit (fmt 0): uint32 [E, N, K/8], scales/biases bf16
// [E, N, K/64].
constant float E2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                           -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
inline float e4m3(uint b) {
    const uint e = (b >> 3) & 0xf, m = b & 7;
    const float v = e == 0 ? float(m) * 0.001953125f : as_type<float>(((e + 120u) << 23) | (m << 20));
    return (b & 0x80) ? -v : v;
}

inline float dot_expert(uint fmt, device const uint* W, device const uchar* S8, device const ushort* S,
                        device const ushort* B, ulong row, uint K, device const float* x, uint lane) {
    const uint words = K / 8;
    device const uint* w = W + row * words;
    float acc = 0.0f;
    if (fmt == 1) {
        device const uchar* s = S8 + row * (K / 16);
        for (uint i = lane; i < words; i += 32) {
            const uint q = w[i];
            const float sc = e4m3(s[i / 2]);
            const uint k = i * 8;
            float part = 0.0f;
            for (uint j = 0; j < 8; ++j) part += E2M1[(q >> (4 * j)) & 0xf] * x[k + j];
            acc += sc * part;
        }
    } else {
        device const ushort* s = S + row * (K / 64);
        device const ushort* b = B + row * (K / 64);
        for (uint i = lane; i < words; i += 32) {
            const uint q = w[i];
            const float sc = bf(s[i / 8]), bi = bf(b[i / 8]);
            const uint k = i * 8;
            for (uint j = 0; j < 8; ++j) acc += (sc * float((q >> (4 * j)) & 0xf) + bi) * x[k + j];
        }
    }
    return simd_sum(acc);
}

// gate/up for the top-k experts and the softcapped SwiGLU:
// act[k][n] = bf16(tanh(g/gcap)*gcap*sigmoid(g) * tanh(u/ucap)*ucap), g = bf16(dot_gate*gs), u = bf16(dot_up*us).
// cut (prefill only): the scalar per-expert kernels take experts with <= cut assignments, the matrix ones > cut
struct MoeP { uint N; uint K; uint topk; uint fmt; float gcap; float ucap; uint cut; };
kernel void moe_gate_up(device const uint* GW [[buffer(0)]], device const uchar* GS8 [[buffer(1)]],
                        device const ushort* GS [[buffer(2)]], device const ushort* GB [[buffer(3)]],
                        device const float* GG [[buffer(4)]],
                        device const uint* UW [[buffer(5)]], device const uchar* US8 [[buffer(6)]],
                        device const ushort* US [[buffer(7)]], device const ushort* UB [[buffer(8)]],
                        device const float* UG [[buffer(9)]],
                        device const float* x [[buffer(10)]], device const int* idx [[buffer(11)]],
                        device float* act [[buffer(12)]], constant MoeP& p [[buffer(13)]],
                        uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint r = tg * 8 + sg;
    if (r >= p.N * p.topk) return;
    const uint k = r / p.N, n = r % p.N;
    const uint e = uint(idx[k]);
    const ulong row = (ulong)e * p.N + n;
    float g = dot_expert(p.fmt, GW, GS8, GS, GB, row, p.K, x, lane);
    float u = dot_expert(p.fmt, UW, US8, US, UB, row, p.K, x, lane);
    if (lane == 0) {
        if (p.fmt == 1) { g *= GG[e]; u *= UG[e]; }
        g = rbf(g); u = rbf(u);
        const float a = metal::precise::tanh(g / p.gcap) * p.gcap * (1.0f / (1.0f + metal::precise::exp(-g)))
                      * metal::precise::tanh(u / p.ucap) * p.ucap;
        act[k * p.N + n] = rbf(a);
    }
}

// down projection of every chosen expert and the weighted sum: y[n] = bf16(sum_k bf16(dot_k * ds) * w_k).
kernel void moe_down(device const uint* DW [[buffer(0)]], device const uchar* DS8 [[buffer(1)]],
                     device const ushort* DS [[buffer(2)]], device const ushort* DB [[buffer(3)]],
                     device const float* DG [[buffer(4)]], device const float* act [[buffer(5)]],
                     device const int* idx [[buffer(6)]], device const float* wts [[buffer(7)]],
                     device float* y [[buffer(8)]], constant MoeP& p [[buffer(9)]],
                     uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const uint n = tg * 8 + sg;
    if (n >= p.N) return;
    float sum = 0.0f;
    for (uint k = 0; k < p.topk; ++k) {
        const uint e = uint(idx[k]);
        float d = dot_expert(p.fmt, DW, DS8, DS, DB, (ulong)e * p.N + n, p.K, act + k * p.K, lane);
        if (p.fmt == 1) d *= DG[e];
        sum += rbf(d) * wts[k];
    }
    if (lane == 0) y[n] = rbf(sum);
}

// ---------------------------------------------------------------------------------------------- output
// logits = tanh(l / cap) * cap over [0, V); argmax per threadgroup then a second pass.
kernel void softcap_argmax1(device const float* l [[buffer(0)]], device float* bv [[buffer(1)]],
                            device int* bi [[buffer(2)]], constant uint& V [[buffer(3)]],
                            constant float& cap [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                            uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tv[8];
    threadgroup int ti[8];
    float best = -INFINITY; int at = 0;
    for (uint i = tg * 1024 + t; i < min(V, tg * 1024 + 1024); i += 256) {
        const float v = metal::precise::tanh(l[i] / cap) * cap;
        if (v > best) { best = v; at = int(i); }
    }
    for (uint o = 16; o > 0; o /= 2) {
        const float ov = simd_shuffle_down(best, o); const int oi = simd_shuffle_down(at, o);
        if (ov > best || (ov == best && oi < at)) { best = ov; at = oi; }
    }
    if (lane == 0) { tv[sg] = best; ti[sg] = at; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        float b = tv[0]; int a = ti[0];
        for (uint i = 1; i < 8; ++i) if (tv[i] > b || (tv[i] == b && ti[i] < a)) { b = tv[i]; a = ti[i]; }
        bv[tg] = b; bi[tg] = a;
    }
}

// copy n floats
kernel void copyv(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                  constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) dst[i] = src[i];
}

// bf16 -> f32 copy (debug dumps of cache entries)
kernel void cvt_bf16(device const ushort* src [[buffer(0)]], device float* dst [[buffer(1)]],
                     constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) dst[i] = bf(src[i]);
}
// int -> f32 copy (debug dumps of expert ids)
kernel void cvt_int(device const int* src [[buffer(0)]], device float* dst [[buffer(1)]],
                    constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) dst[i] = float(src[i]);
}

// ---------------------------------------------------------------------------------------------- parallel versions
// Message controller in three steps (same arithmetic as msg_controller):
// 1. pair = [bf16(rmsnorm(x)), bf16(rmsnorm(m))] (one threadgroup), 2. hid[r] = bf16(pair . down_r) (one SIMD group
// per row), 3. out[i] = (1 - tanh(hid . forget_i)) * x[i] + tanh(hid . gain_i) * m[i] (one thread per output).
kernel void ctl_pair(device const float* x [[buffer(0)]], device const float* m [[buffer(1)]],
                     device float* pair [[buffer(2)]], constant CtlP& p [[buffer(3)]],
                     uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[2][8];
    threadgroup float rs[2];
    float sx = 0.0f, sm = 0.0f;
    for (uint i = t; i < p.D; i += 256) { sx += x[i] * x[i]; sm += m[i] * m[i]; }
    sx = simd_sum(sx); sm = simd_sum(sm);
    if (lane == 0) { part[0][sg] = sx; part[1][sg] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 2) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += part[t][i];
        rs[t] = metal::precise::rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < p.D; i += 256) { pair[i] = rbf(x[i] * rs[0]); pair[p.D + i] = rbf(m[i] * rs[1]); }
}
kernel void ctl_down(device const float* pair [[buffer(0)]], device const ushort* down [[buffer(1)]],
                     device float* hid [[buffer(2)]], constant CtlP& p [[buffer(3)]],
                     uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const uint r = tg * 8 + sg;
    if (r >= p.rank) return;
    device const ushort* w = down + (ulong)r * 2 * p.D;
    float acc = 0.0f;
    for (uint i = lane; i < p.D; i += 32) { acc += bf(w[i]) * pair[i]; acc += bf(w[p.D + i]) * pair[p.D + i]; }
    acc = simd_sum(acc);
    if (lane == 0) hid[r] = rbf(acc);
}
kernel void ctl_out(device const float* x [[buffer(0)]], device const float* m [[buffer(1)]],
                    device const float* hid [[buffer(2)]], device const ushort* fw [[buffer(3)]],
                    device const ushort* gw [[buffer(4)]], device float* out [[buffer(5)]],
                    constant CtlP& p [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.D) return;
    device const ushort* f_ = fw + (ulong)i * p.rank;
    device const ushort* g_ = gw + (ulong)i * p.rank;
    float f = 0.0f, g = 0.0f;
    for (uint r = 0; r < p.rank; ++r) { const float h = hid[r]; f += h * bf(f_[r]); g += h * bf(g_[r]); }
    out[i] = (1.0f - metal::precise::tanh(f)) * x[i] + metal::precise::tanh(g) * m[i];
}

// Router in two steps: score[e] = sigmoid(x . w_e) (one SIMD group per expert), then a parallel top-k over
// score + bias (one thread per expert, E <= 256) and weights = score / sum * route_scale.
kernel void route_scores(device const float* x [[buffer(0)]], device const ushort* gw [[buffer(1)]],
                         device float* score [[buffer(2)]], constant RouteP& p [[buffer(3)]],
                         uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint e = tg * 8 + sg;
    if (e >= p.E) return;
    device const ushort* w = gw + (ulong)e * p.D;
    float acc = 0.0f;
    for (uint i = lane; i < p.D; i += 32) acc += x[i] * bf(w[i]);
    acc = simd_sum(acc);
    if (lane == 0) score[e] = 1.0f / (1.0f + metal::precise::exp(-acc));
}
kernel void route_topk(device const float* score [[buffer(0)]], device const float* bias [[buffer(1)]],
                       device int* idx [[buffer(2)]], device float* wts [[buffer(3)]],
                       constant RouteP& p [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[8];
    threadgroup int bi[8];
    threadgroup int chosen[16];
    float v = t < p.E ? score[t] + bias[t] : -INFINITY;
    for (uint k = 0; k < p.topk; ++k) {
        float b = v; int at = t < p.E ? int(t) : 0x7fffffff;
        for (uint o = 16; o > 0; o /= 2) {
            const float ob = simd_shuffle_down(b, o); const int oa = simd_shuffle_down(at, o);
            if (ob > b || (ob == b && oa < at)) { b = ob; at = oa; }
        }
        if (lane == 0) { bv[sg] = b; bi[sg] = at; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            float best = bv[0]; int a = bi[0];
            for (uint i = 1; i < 8; ++i) if (bv[i] > best || (bv[i] == best && bi[i] < a)) { best = bv[i]; a = bi[i]; }
            chosen[k] = a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(t) == chosen[k]) v = -INFINITY;
    }
    if (t == 0) {
        float sum = 0.0f;
        for (uint k = 0; k < p.topk; ++k) sum += score[chosen[k]];
        for (uint k = 0; k < p.topk; ++k) { idx[k] = chosen[k]; wts[k] = score[chosen[k]] / (sum + 1e-20f) * p.route_scale; }
    }
}

// ---------------------------------------------------------------------------------------------- faster versions (2)
// qmv8 with 128-bit loads: lane reads 4 words (16 values) per step; group of 64 = 4 uint4.
kernel void qmv8v(device const uint4* W [[buffer(0)]], device const ushort* S [[buffer(1)]],
                  device const ushort* B [[buffer(2)]], device const float4* x [[buffer(3)]],
                  device float* y [[buffer(4)]], constant QmvP& p [[buffer(5)]],
                  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
    const uint n = tg * 8 + sg;
    if (n >= p.N) return;
    const uint n4 = p.K / 16, groups = p.K / 64;
    device const uint4* w = W + (ulong)n * n4;
    device const ushort* s = S + (ulong)n * groups;
    device const ushort* b = B + (ulong)n * groups;
    float acc = 0.0f;
    for (uint i = lane; i < n4; i += 32) {
        const uint4 q = w[i];
        const uint g = i / 4;
        const float sc = bf(s[g]), bi = bf(b[g]);
        const uint k4 = i * 4;   // float4 index of the first value
        const uint qq[4] = {q.x, q.y, q.z, q.w};
        for (uint j = 0; j < 4; ++j) {
            const uint v = qq[j];
            const float4 xv = x[k4 + j];
            acc += (sc * float(v & 0xff) + bi) * xv.x + (sc * float((v >> 8) & 0xff) + bi) * xv.y
                 + (sc * float((v >> 16) & 0xff) + bi) * xv.z + (sc * float(v >> 24) + bi) * xv.w;
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) { acc *= p.mul; y[n] = p.round_out ? rbf(acc) : acc; }
}

// Controller step 2 with 4 SIMD groups per row (2 rows per threadgroup), step 3 with one SIMD group per output.
kernel void ctl_down4(device const float* pair [[buffer(0)]], device const ushort* down [[buffer(1)]],
                      device float* hid [[buffer(2)]], constant CtlP& p [[buffer(3)]],
                      uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    const uint r = tg * 2 + sg / 4, quarter = sg % 4;
    const uint L = 2 * p.D, chunk = L / 4;
    float acc = 0.0f;
    if (r < p.rank) {
        device const ushort* w = down + (ulong)r * L + quarter * chunk;
        device const float* pp = pair + quarter * chunk;
        for (uint i = lane; i < chunk; i += 32) acc += bf(w[i]) * pp[i];
    }
    acc = simd_sum(acc);
    if (lane == 0) part[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0 && quarter == 0 && r < p.rank)
        hid[r] = rbf(part[sg] + part[sg + 1] + part[sg + 2] + part[sg + 3]);
}
kernel void ctl_out_sg(device const float* x [[buffer(0)]], device const float* m [[buffer(1)]],
                       device const float* hid [[buffer(2)]], device const ushort* fw [[buffer(3)]],
                       device const ushort* gw [[buffer(4)]], device float* out [[buffer(5)]],
                       constant CtlP& p [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint i = tg * 8 + sg;
    if (i >= p.D) return;
    device const ushort* f_ = fw + (ulong)i * p.rank;
    device const ushort* g_ = gw + (ulong)i * p.rank;
    float f = 0.0f, g = 0.0f;
    for (uint r = lane; r < p.rank; r += 32) { const float h = hid[r]; f += h * bf(f_[r]); g += h * bf(g_[r]); }
    f = simd_sum(f); g = simd_sum(g);
    if (lane == 0) out[i] = (1.0f - metal::precise::tanh(f)) * x[i] + metal::precise::tanh(g) * m[i];
}

// Attention residual in two steps. Step 1, one threadgroup per state r: inv[r] = rsqrt(mean(s_r^2) + eps) (or 1)
// and score[r][q] = (s_r * inv[r]) . query_q * D^-0.5. Step 2, one thread per (q, i): softmax over r and the
// weighted sum of the normalized states.
kernel void ares_score(device const float* states [[buffer(0)]], device const float* query [[buffer(1)]],
                       device float* sw [[buffer(2)]], constant ResP& p [[buffer(3)]],
                       uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[5][8];
    device const float* s = states + (ulong)r * p.D;
    float ss = 0.0f, d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = t; i < p.D; i += 256) {
        const float v = s[i];
        ss += v * v;
        for (uint q = 0; q < p.Q; ++q) d[q] += v * query[q * p.D + i];
    }
    ss = simd_sum(ss);
    for (uint q = 0; q < 4; ++q) d[q] = simd_sum(d[q]);
    if (lane == 0) { part[0][sg] = ss; for (uint q = 0; q < 4; ++q) part[1 + q][sg] = d[q]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += part[0][i];
        const float inv = p.norm ? metal::precise::rsqrt(tot / float(p.D) + 1e-6f) : 1.0f;
        sw[8 * 4 + r] = inv;
        for (uint q = 0; q < p.Q; ++q) {
            float dq = 0.0f;
            for (uint i = 0; i < 8; ++i) dq += part[1 + q][i];
            sw[r * 4 + q] = dq * inv * metal::precise::rsqrt(float(p.D));
        }
    }
}
kernel void ares_sum(device const float* states [[buffer(0)]], device const float* sw [[buffer(1)]],
                     device float* out [[buffer(2)]], constant ResP& p [[buffer(3)]],
                     uint gid [[thread_position_in_grid]]) {
    if (gid >= p.Q * p.D) return;
    const uint q = gid / p.D, i = gid % p.D;
    float m = -INFINITY;
    for (uint r = 0; r < p.R; ++r) m = max(m, sw[r * 4 + q]);
    float z = 0.0f, acc = 0.0f;
    for (uint r = 0; r < p.R; ++r) z += metal::precise::exp(sw[r * 4 + q] - m);
    for (uint r = 0; r < p.R; ++r)
        acc += (metal::precise::exp(sw[r * 4 + q] - m) / z) * (states[r * p.D + i] * sw[8 * 4 + r]);
    out[q * p.D + i] = acc;
}

// MoE with a byte LUT (two E2M1 values per byte) in threadgroup memory and 128-bit weight loads (NVFP4), or
// 128-bit loads for affine 4-bit. dot over K for one row; lane handles uint4 = 32 values.
inline float dot_expert_v(uint fmt, device const uint4* W, device const uchar* S8, device const ushort* S,
                          device const ushort* B, ulong row, uint K, device const float4* x, uint lane,
                          threadgroup const float2* lut) {
    const uint n4 = K / 32;
    device const uint4* w = W + row * n4;
    float acc = 0.0f;
    if (fmt == 1) {
        device const uchar* s = S8 + row * (K / 16);
        for (uint i = lane; i < n4; i += 32) {
            const uint4 q = w[i];
            const uint qq[4] = {q.x, q.y, q.z, q.w};
            for (uint j = 0; j < 4; ++j) {     // word j = values 8*(4i+j) .. +7, scale index (4i+j)/2
                const uint v = qq[j];
                const uint k4 = (i * 4 + j) * 2;
                const float4 x0 = x[k4], x1 = x[k4 + 1];
                const float2 a = lut[v & 0xff], b = lut[(v >> 8) & 0xff], c = lut[(v >> 16) & 0xff], d = lut[v >> 24];
                const float part = a.x * x0.x + a.y * x0.y + b.x * x0.z + b.y * x0.w
                                 + c.x * x1.x + c.y * x1.y + d.x * x1.z + d.y * x1.w;
                acc += e4m3(s[(i * 4 + j) / 2]) * part;
            }
        }
    } else {
        device const ushort* s = S + row * (K / 64);
        device const ushort* b = B + row * (K / 64);
        for (uint i = lane; i < n4; i += 32) {
            const uint4 q = w[i];
            const uint qq[4] = {q.x, q.y, q.z, q.w};
            const uint g = i / 2;               // 64 values = 2 uint4
            const float sc = bf(s[g]), bi = bf(b[g]);
            for (uint j = 0; j < 4; ++j) {
                const uint v = qq[j];
                const uint k4 = (i * 4 + j) * 2;
                const float4 x0 = x[k4], x1 = x[k4 + 1];
                acc += (sc * float(v & 0xf) + bi) * x0.x + (sc * float((v >> 4) & 0xf) + bi) * x0.y
                     + (sc * float((v >> 8) & 0xf) + bi) * x0.z + (sc * float((v >> 12) & 0xf) + bi) * x0.w
                     + (sc * float((v >> 16) & 0xf) + bi) * x1.x + (sc * float((v >> 20) & 0xf) + bi) * x1.y
                     + (sc * float((v >> 24) & 0xf) + bi) * x1.z + (sc * float(v >> 28) + bi) * x1.w;
            }
        }
    }
    return simd_sum(acc);
}
inline void fill_lut(threadgroup float2* lut, uint t) {
    lut[t] = float2(E2M1[t & 0xf], E2M1[t >> 4]);
}
kernel void moe_gate_up_v(device const uint4* GW [[buffer(0)]], device const uchar* GS8 [[buffer(1)]],
                          device const ushort* GS [[buffer(2)]], device const ushort* GB [[buffer(3)]],
                          device const float* GG [[buffer(4)]],
                          device const uint4* UW [[buffer(5)]], device const uchar* US8 [[buffer(6)]],
                          device const ushort* US [[buffer(7)]], device const ushort* UB [[buffer(8)]],
                          device const float* UG [[buffer(9)]],
                          device const float4* x [[buffer(10)]], device const int* idx [[buffer(11)]],
                          device float* act [[buffer(12)]], constant MoeP& p [[buffer(13)]],
                          uint tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 lut[256];
    fill_lut(lut, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = tg * 8 + sg;
    if (r >= p.N * p.topk) return;
    const uint k = r / p.N, n = r % p.N;
    const uint e = uint(idx[k]);
    const ulong row = (ulong)e * p.N + n;
    float g = dot_expert_v(p.fmt, GW, GS8, GS, GB, row, p.K, x, lane, lut);
    float u = dot_expert_v(p.fmt, UW, US8, US, UB, row, p.K, x, lane, lut);
    if (lane == 0) {
        if (p.fmt == 1) { g *= GG[e]; u *= UG[e]; }
        g = rbf(g); u = rbf(u);
        const float a = metal::precise::tanh(g / p.gcap) * p.gcap * (1.0f / (1.0f + metal::precise::exp(-g)))
                      * metal::precise::tanh(u / p.ucap) * p.ucap;
        act[k * p.N + n] = rbf(a);
    }
}
kernel void moe_down_v(device const uint4* DW [[buffer(0)]], device const uchar* DS8 [[buffer(1)]],
                       device const ushort* DS [[buffer(2)]], device const ushort* DB [[buffer(3)]],
                       device const float* DG [[buffer(4)]], device const float* act [[buffer(5)]],
                       device const int* idx [[buffer(6)]], device const float* wts [[buffer(7)]],
                       device float* y [[buffer(8)]], constant MoeP& p [[buffer(9)]],
                       uint tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 lut[256];
    fill_lut(lut, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n = tg * 8 + sg;
    if (n >= p.N) return;
    float sum = 0.0f;
    for (uint k = 0; k < p.topk; ++k) {
        const uint e = uint(idx[k]);
        float d = dot_expert_v(p.fmt, DW, DS8, DS, DB, (ulong)e * p.N + n, p.K,
                               (device const float4*)(act + k * p.K), lane, lut);
        if (p.fmt == 1) d *= DG[e];
        sum += rbf(d) * wts[k];
    }
    if (lane == 0) y[n] = rbf(sum);
}

// ---------------------------------------------------------------------------------------------- faster versions (3)
// E2M1 nibble -> value * 2^-14, exactly: (n & 7) << 9 puts exponent bits at fp16 exponent bits 10-11 and the mantissa
// bit at 9 (fp16 subnormal for exponent 0); sign to bit 15. Callers multiply the scale by 2^14 (exact).
inline float fp4s(uint n) { return float(as_type<half>(ushort(((n & 7u) << 9) | ((n & 8u) << 12)))); }

inline float dot_expert2(uint fmt, device const uint* W, device const uchar* S8, device const ushort* S,
                         device const ushort* B, ulong row, uint K, device const float* x, uint lane) {
    const uint words = K / 8;
    device const uint* w = W + row * words;
    float acc = 0.0f;
    if (fmt == 1) {
        device const uchar* s = S8 + row * (K / 16);
        for (uint i = lane; i < words; i += 32) {
            const uint q = w[i];
            const float sc = e4m3(s[i / 2]) * 16384.0f;
            const float4 x0 = *(device const float4*)(x + i * 8), x1 = *(device const float4*)(x + i * 8 + 4);
            const float part = fp4s(q) * x0.x + fp4s(q >> 4) * x0.y + fp4s(q >> 8) * x0.z + fp4s(q >> 12) * x0.w
                             + fp4s(q >> 16) * x1.x + fp4s(q >> 20) * x1.y + fp4s(q >> 24) * x1.z + fp4s(q >> 28) * x1.w;
            acc += sc * part;
        }
    } else {
        device const ushort* s = S + row * (K / 64);
        device const ushort* b = B + row * (K / 64);
        for (uint i = lane; i < words; i += 32) {
            const uint q = w[i];
            const float sc = bf(s[i / 8]), bi = bf(b[i / 8]);
            const float4 x0 = *(device const float4*)(x + i * 8), x1 = *(device const float4*)(x + i * 8 + 4);
            acc += (sc * float(q & 0xf) + bi) * x0.x + (sc * float((q >> 4) & 0xf) + bi) * x0.y
                 + (sc * float((q >> 8) & 0xf) + bi) * x0.z + (sc * float((q >> 12) & 0xf) + bi) * x0.w
                 + (sc * float((q >> 16) & 0xf) + bi) * x1.x + (sc * float((q >> 20) & 0xf) + bi) * x1.y
                 + (sc * float((q >> 24) & 0xf) + bi) * x1.z + (sc * float(q >> 28) + bi) * x1.w;
        }
    }
    return simd_sum(acc);
}
kernel void moe_gate_up2(device const uint* GW [[buffer(0)]], device const uchar* GS8 [[buffer(1)]],
                         device const ushort* GS [[buffer(2)]], device const ushort* GB [[buffer(3)]],
                         device const float* GG [[buffer(4)]],
                         device const uint* UW [[buffer(5)]], device const uchar* US8 [[buffer(6)]],
                         device const ushort* US [[buffer(7)]], device const ushort* UB [[buffer(8)]],
                         device const float* UG [[buffer(9)]],
                         device const float* x [[buffer(10)]], device const int* idx [[buffer(11)]],
                         device float* act [[buffer(12)]], constant MoeP& p [[buffer(13)]],
                         uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint r = tg * 8 + sg;
    if (r >= p.N * p.topk) return;
    const uint k = r / p.N, n = r % p.N;
    const uint e = uint(idx[k]);
    const ulong row = (ulong)e * p.N + n;
    float g = dot_expert2(p.fmt, GW, GS8, GS, GB, row, p.K, x, lane);
    float u = dot_expert2(p.fmt, UW, US8, US, UB, row, p.K, x, lane);
    if (lane == 0) {
        if (p.fmt == 1) { g *= GG[e]; u *= UG[e]; }
        g = rbf(g); u = rbf(u);
        const float a = metal::precise::tanh(g / p.gcap) * p.gcap * (1.0f / (1.0f + metal::precise::exp(-g)))
                      * metal::precise::tanh(u / p.ucap) * p.ucap;
        act[k * p.N + n] = rbf(a);
    }
}
kernel void moe_down2(device const uint* DW [[buffer(0)]], device const uchar* DS8 [[buffer(1)]],
                      device const ushort* DS [[buffer(2)]], device const ushort* DB [[buffer(3)]],
                      device const float* DG [[buffer(4)]], device const float* act [[buffer(5)]],
                      device const int* idx [[buffer(6)]], device const float* wts [[buffer(7)]],
                      device float* y [[buffer(8)]], constant MoeP& p [[buffer(9)]],
                      uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const uint n = tg * 8 + sg;
    if (n >= p.N) return;
    float sum = 0.0f;
    for (uint k = 0; k < p.topk; ++k) {
        const uint e = uint(idx[k]);
        float d = dot_expert2(p.fmt, DW, DS8, DS, DB, (ulong)e * p.N + n, p.K, act + k * p.K, lane);
        if (p.fmt == 1) d *= DG[e];
        sum += rbf(d) * wts[k];
    }
    if (lane == 0) y[n] = rbf(sum);
}

// Attention residual in one pass, one threadgroup: every state and query read once.
kernel void ares1(device const float* states [[buffer(0)]], device const float* query [[buffer(1)]],
                  device float* out [[buffer(2)]], constant ResP& p [[buffer(3)]],
                  uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[40][8];
    threadgroup float inv[8], wq[8][4];
    float ss[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float d[8][4];
    for (uint r = 0; r < 8; ++r) for (uint q = 0; q < 4; ++q) d[r][q] = 0.0f;
    for (uint i = t; i < p.D; i += 256) {
        float qv[4];
        for (uint q = 0; q < 4; ++q) qv[q] = q < p.Q ? query[q * p.D + i] : 0.0f;
        for (uint r = 0; r < 8; ++r) {
            if (r >= p.R) break;
            const float v = states[r * p.D + i];
            ss[r] += v * v;
            for (uint q = 0; q < 4; ++q) d[r][q] += v * qv[q];
        }
    }
    for (uint r = 0; r < 8; ++r) {
        if (r >= p.R) break;
        const float a = simd_sum(ss[r]);
        if (lane == 0) part[r][sg] = a;
        for (uint q = 0; q < 4; ++q) {
            if (q >= p.Q) break;
            const float b = simd_sum(d[r][q]);
            if (lane == 0) part[8 + r * 4 + q][sg] = b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < p.R) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += part[t][i];
        inv[t] = p.norm ? metal::precise::rsqrt(tot / float(p.D) + 1e-6f) : 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < p.Q) {
        const float scale = metal::precise::rsqrt(float(p.D));
        float sc[8], m = -INFINITY;
        for (uint r = 0; r < p.R; ++r) {
            float tot = 0.0f;
            for (uint i = 0; i < 8; ++i) tot += part[8 + r * 4 + t][i];
            sc[r] = tot * inv[r] * scale;
            m = max(m, sc[r]);
        }
        float z = 0.0f;
        for (uint r = 0; r < p.R; ++r) { sc[r] = metal::precise::exp(sc[r] - m); z += sc[r]; }
        for (uint r = 0; r < p.R; ++r) wq[r][t] = sc[r] / z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint q = 0; q < p.Q; ++q)
        for (uint i = t; i < p.D; i += 256) {
            float acc = 0.0f;
            for (uint r = 0; r < p.R; ++r) acc += wq[r][q] * (states[r * p.D + i] * inv[r]);
            out[q * p.D + i] = acc;
        }
}

// Three message controllers (attn, k, v) in one dispatch per step. Controller c uses x + xo[c], m + c * D.
struct Ctl3P { uint D; uint rank; float eps; uint xo0; uint xo1; uint xo2; };
kernel void ctl_pair3(device const float* x [[buffer(0)]], device const float* m [[buffer(1)]],
                      device float* pair [[buffer(2)]], constant Ctl3P& p [[buffer(3)]],
                      uint c [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[2][8];
    threadgroup float rs[2];
    device const float* xc = x + (c == 0 ? p.xo0 : c == 1 ? p.xo1 : p.xo2);
    device const float* mc = m + c * p.D;
    device float* pc = pair + c * 2 * p.D;
    float sx = 0.0f, sm = 0.0f;
    for (uint i = t; i < p.D; i += 256) { sx += xc[i] * xc[i]; sm += mc[i] * mc[i]; }
    sx = simd_sum(sx); sm = simd_sum(sm);
    if (lane == 0) { part[0][sg] = sx; part[1][sg] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 2) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += part[t][i];
        rs[t] = metal::precise::rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < p.D; i += 256) { pc[i] = rbf(xc[i] * rs[0]); pc[p.D + i] = rbf(mc[i] * rs[1]); }
}
kernel void ctl_down3(device const float* pair [[buffer(0)]], device const ushort* d0 [[buffer(1)]],
                      device const ushort* d1 [[buffer(2)]], device const ushort* d2 [[buffer(3)]],
                      device float* hid [[buffer(4)]], constant Ctl3P& p [[buffer(5)]],
                      uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    const uint per = (p.rank + 1) / 2, c = tg / per;
    const uint r = (tg % per) * 2 + sg / 4, quarter = sg % 4;
    const uint L = 2 * p.D, chunk = L / 4;
    device const ushort* down = c == 0 ? d0 : c == 1 ? d1 : d2;
    float acc = 0.0f;
    if (r < p.rank) {
        device const ushort* w = down + (ulong)r * L + quarter * chunk;
        device const float* pp = pair + c * L + quarter * chunk;
        for (uint i = lane; i < chunk; i += 32) acc += bf(w[i]) * pp[i];
    }
    acc = simd_sum(acc);
    if (lane == 0) part[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0 && quarter == 0 && r < p.rank)
        hid[c * 128 + r] = rbf(part[sg] + part[sg + 1] + part[sg + 2] + part[sg + 3]);
}
kernel void ctl_out3(device const float* x [[buffer(0)]], device const float* m [[buffer(1)]],
                     device const float* hid [[buffer(2)]], device const ushort* f0 [[buffer(3)]],
                     device const ushort* f1 [[buffer(4)]], device const ushort* f2 [[buffer(5)]],
                     device const ushort* g0 [[buffer(6)]], device const ushort* g1 [[buffer(7)]],
                     device const ushort* g2 [[buffer(8)]], device float* out [[buffer(9)]],
                     constant Ctl3P& p [[buffer(10)]], uint tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint per = (p.D + 7) / 8, c = tg / per;
    const uint i = (tg % per) * 8 + sg;
    if (i >= p.D) return;
    device const ushort* fw = c == 0 ? f0 : c == 1 ? f1 : f2;
    device const ushort* gw = c == 0 ? g0 : c == 1 ? g1 : g2;
    device const float* xc = x + (c == 0 ? p.xo0 : c == 1 ? p.xo1 : p.xo2);
    device const float* mc = m + c * p.D;
    device const ushort* f_ = fw + (ulong)i * p.rank;
    device const ushort* g_ = gw + (ulong)i * p.rank;
    float f = 0.0f, g = 0.0f;
    for (uint r = lane; r < p.rank; r += 32) { const float h = hid[c * 128 + r]; f += h * bf(f_[r]); g += h * bf(g_[r]); }
    f = simd_sum(f); g = simd_sum(g);
    if (lane == 0) out[c * p.D + i] = (1.0f - metal::precise::tanh(f)) * xc[i] + metal::precise::tanh(g) * mc[i];
}

// qmv8 with 4 rows per SIMD group: x read once per step for the four rows (MLX-style). 32 rows per threadgroup.
kernel void qmv8r4(device const uint* W [[buffer(0)]], device const ushort* S [[buffer(1)]],
                   device const ushort* B [[buffer(2)]], device const float* x [[buffer(3)]],
                   device float* y [[buffer(4)]], constant QmvP& p [[buffer(5)]],
                   uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    const uint n0 = (tg * 8 + sg) * 4;
    if (n0 >= p.N) return;
    const uint words = p.K / 4, groups = p.K / 64;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = lane; i < words; i += 32) {
        const float4 xv = *(device const float4*)(x + i * 4);
        const uint g = i / 16;
        for (uint r = 0; r < 4; ++r) {
            const uint n = n0 + r;
            if (n >= p.N) break;
            const uint q = W[(ulong)n * words + i];
            const float sc = bf(S[(ulong)n * groups + g]), bi = bf(B[(ulong)n * groups + g]);
            acc[r] += (sc * float(q & 0xff) + bi) * xv.x + (sc * float((q >> 8) & 0xff) + bi) * xv.y
                    + (sc * float((q >> 16) & 0xff) + bi) * xv.z + (sc * float(q >> 24) + bi) * xv.w;
        }
    }
    for (uint r = 0; r < 4; ++r) {
        const float a = simd_sum(acc[r]);
        if (lane == 0 && n0 + r < p.N) y[n0 + r] = p.round_out ? rbf(a * p.mul) : a * p.mul;
    }
}

// gate and up of one expert row in one loop: x read once for both (NVFP4 or affine 4-bit).
inline float2 dot_expert_gu(uint fmt, device const uint* GW, device const uchar* GS8, device const ushort* GS,
                            device const ushort* GB, device const uint* UW, device const uchar* US8,
                            device const ushort* US, device const ushort* UB, ulong row, uint K,
                            device const float* x, uint lane) {
    const uint words = K / 8;
    device const uint* gw = GW + row * words;
    device const uint* uw = UW + row * words;
    float ga = 0.0f, ua = 0.0f;
    if (fmt == 1) {
        device const uchar* gs = GS8 + row * (K / 16);
        device const uchar* us = US8 + row * (K / 16);
        for (uint i = lane; i < words; i += 32) {
            const uint g = gw[i], u = uw[i];
            const float4 x0 = *(device const float4*)(x + i * 8), x1 = *(device const float4*)(x + i * 8 + 4);
            const float gp = fp4s(g) * x0.x + fp4s(g >> 4) * x0.y + fp4s(g >> 8) * x0.z + fp4s(g >> 12) * x0.w
                           + fp4s(g >> 16) * x1.x + fp4s(g >> 20) * x1.y + fp4s(g >> 24) * x1.z + fp4s(g >> 28) * x1.w;
            const float up = fp4s(u) * x0.x + fp4s(u >> 4) * x0.y + fp4s(u >> 8) * x0.z + fp4s(u >> 12) * x0.w
                           + fp4s(u >> 16) * x1.x + fp4s(u >> 20) * x1.y + fp4s(u >> 24) * x1.z + fp4s(u >> 28) * x1.w;
            ga += e4m3(gs[i / 2]) * 16384.0f * gp;
            ua += e4m3(us[i / 2]) * 16384.0f * up;
        }
    } else {
        device const ushort* gs = GS + row * (K / 64); device const ushort* gb = GB + row * (K / 64);
        device const ushort* us = US + row * (K / 64); device const ushort* ub = UB + row * (K / 64);
        for (uint i = lane; i < words; i += 32) {
            const uint g = gw[i], u = uw[i];
            const float4 x0 = *(device const float4*)(x + i * 8), x1 = *(device const float4*)(x + i * 8 + 4);
            const float gsc = bf(gs[i / 8]), gbi = bf(gb[i / 8]), usc = bf(us[i / 8]), ubi = bf(ub[i / 8]);
            const float xs[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            for (uint j = 0; j < 8; ++j) {
                ga += (gsc * float((g >> (4 * j)) & 0xf) + gbi) * xs[j];
                ua += (usc * float((u >> (4 * j)) & 0xf) + ubi) * xs[j];
            }
        }
    }
    return float2(simd_sum(ga), simd_sum(ua));
}
kernel void moe_gate_up3(device const uint* GW [[buffer(0)]], device const uchar* GS8 [[buffer(1)]],
                         device const ushort* GS [[buffer(2)]], device const ushort* GB [[buffer(3)]],
                         device const float* GG [[buffer(4)]],
                         device const uint* UW [[buffer(5)]], device const uchar* US8 [[buffer(6)]],
                         device const ushort* US [[buffer(7)]], device const ushort* UB [[buffer(8)]],
                         device const float* UG [[buffer(9)]],
                         device const float* x [[buffer(10)]], device const int* idx [[buffer(11)]],
                         device float* act [[buffer(12)]], constant MoeP& p [[buffer(13)]],
                         uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint r = tg * 8 + sg;
    if (r >= p.N * p.topk) return;
    const uint k = r / p.N, n = r % p.N;
    const uint e = uint(idx[k]);
    const float2 gu = dot_expert_gu(p.fmt, GW, GS8, GS, GB, UW, US8, US, UB, (ulong)e * p.N + n, p.K, x, lane);
    if (lane == 0) {
        float g = gu.x, u = gu.y;
        if (p.fmt == 1) { g *= GG[e]; u *= UG[e]; }
        g = rbf(g); u = rbf(u);
        const float a = metal::precise::tanh(g / p.gcap) * p.gcap * (1.0f / (1.0f + metal::precise::exp(-g)))
                      * metal::precise::tanh(u / p.ucap) * p.ucap;
        act[k * p.N + n] = rbf(a);
    }
}

// ============================================================================================== prefill (chunks)
// Batched versions of the decode kernels for T prompt tokens at once (layer by layer). Same arithmetic per token as
// the decode kernels; [T][...] rows unless noted. Weights are read once per 8 tokens in the matrix products.
struct QmmP { uint N; uint K; uint round_out; float mul; uint T; uint ldx; uint ldy; };
kernel void qmm8(device const uint* W [[buffer(0)]], device const ushort* S [[buffer(1)]],
                 device const ushort* B [[buffer(2)]], device const float* x [[buffer(3)]],
                 device float* y [[buffer(4)]], constant QmmP& p [[buffer(5)]],
                 uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]]) {
    const uint n = tg.x * 8 + sg;
    if (n >= p.N) return;
    const uint t0 = tg.y * 8, nt = min(8u, p.T - t0);
    const uint words = p.K / 4, groups = p.K / 64;
    device const uint* w = W + (ulong)n * words;
    device const ushort* s = S + (ulong)n * groups;
    device const ushort* b = B + (ulong)n * groups;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint i = lane; i < words; i += 32) {
        const uint q = w[i];
        const uint g = i / 16;
        const float sc = bf(s[g]), bi = bf(b[g]);
        const float w0 = sc * float(q & 0xff) + bi, w1 = sc * float((q >> 8) & 0xff) + bi;
        const float w2 = sc * float((q >> 16) & 0xff) + bi, w3 = sc * float(q >> 24) + bi;
        const uint k = i * 4;
        for (uint j = 0; j < 8; ++j) {
            if (j >= nt) break;
            device const float* xr = x + (ulong)(t0 + j) * p.ldx + k;
            acc[j] += w0 * xr[0] + w1 * xr[1] + w2 * xr[2] + w3 * xr[3];
        }
    }
    for (uint j = 0; j < 8; ++j) {
        if (j >= nt) break;
        float a = simd_sum(acc[j]);
        if (lane == 0) { a *= p.mul; y[(ulong)(t0 + j) * p.ldy + n] = p.round_out ? rbf(a) : a; }
    }
}
kernel void mv_bf16b(device const ushort* W [[buffer(0)]], device const float* x [[buffer(1)]],
                     device float* y [[buffer(2)]], constant QmmP& p [[buffer(3)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const uint n = tg.x * 8 + sg;
    if (n >= p.N) return;
    const uint t0 = tg.y * 8, nt = min(8u, p.T - t0);
    device const ushort* w = W + (ulong)n * p.K;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint k = lane; k < p.K; k += 32) {
        const float wv = bf(w[k]);
        for (uint j = 0; j < 8; ++j) {
            if (j >= nt) break;
            acc[j] += wv * x[(ulong)(t0 + j) * p.ldx + k];
        }
    }
    for (uint j = 0; j < 8; ++j) {
        if (j >= nt) break;
        float a = simd_sum(acc[j]);
        if (lane == 0) { a *= p.mul; y[(ulong)(t0 + j) * p.ldy + n] = p.round_out ? rbf(a) : a; }
    }
}

struct EmbBP { uint D; uint T; };
kernel void embed8b(device const uint* W [[buffer(0)]], device const ushort* S [[buffer(1)]],
                    device const ushort* B [[buffer(2)]], device const int* ids [[buffer(3)]],
                    device float* y [[buffer(4)]], constant EmbBP& p [[buffer(5)]],
                    uint gi [[thread_position_in_grid]]) {
    if (gi >= p.D * p.T) return;
    const uint t = gi / p.D, i = gi % p.D;
    const ulong row = uint(ids[t]);
    const uint q = (W[row * (p.D / 4) + i / 4] >> (8 * (i % 4))) & 0xff;
    const uint g = i / 64;
    y[gi] = rbf(bf(S[row * (p.D / 64) + g]) * float(q) + bf(B[row * (p.D / 64) + g]));
}

// strided row copy: dst[r * dld + i] = src[r * sld + i], i < n
struct RowsP { uint n; uint sld; uint dld; uint rows; };
kernel void copyrows(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                     constant RowsP& p [[buffer(2)]], uint gi [[thread_position_in_grid]]) {
    if (gi >= p.n * p.rows) return;
    const uint r = gi / p.n, i = gi % p.n;
    dst[(ulong)r * p.dld + i] = src[(ulong)r * p.sld + i];
}

// attention residual per token: state r of token t at states[r * ld + t * D]; out[q * ld + t * D]
struct ResBP { uint D; uint R; uint Q; uint norm; uint ld; };
kernel void ares1b(device const float* states_ [[buffer(0)]], device const float* query [[buffer(1)]],
                   device float* out_ [[buffer(2)]], constant ResBP& p [[buffer(3)]],
                   uint tok [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[40][8];
    threadgroup float inv[8], wq[8][4];
    device const float* states = states_ + (ulong)tok * p.D;
    device float* out = out_ + (ulong)tok * p.D;
    float ss[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float d[8][4];
    for (uint r = 0; r < 8; ++r) for (uint q = 0; q < 4; ++q) d[r][q] = 0.0f;
    for (uint i = t; i < p.D; i += 256) {
        float qv[4];
        for (uint q = 0; q < 4; ++q) qv[q] = q < p.Q ? query[q * p.D + i] : 0.0f;
        for (uint r = 0; r < 8; ++r) {
            if (r >= p.R) break;
            const float v = states[(ulong)r * p.ld + i];
            ss[r] += v * v;
            for (uint q = 0; q < 4; ++q) d[r][q] += v * qv[q];
        }
    }
    for (uint r = 0; r < 8; ++r) {
        if (r >= p.R) break;
        const float a = simd_sum(ss[r]);
        if (lane == 0) part[r][sg] = a;
        for (uint q = 0; q < 4; ++q) {
            if (q >= p.Q) break;
            const float b = simd_sum(d[r][q]);
            if (lane == 0) part[8 + r * 4 + q][sg] = b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < p.R) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += part[t][i];
        inv[t] = p.norm ? metal::precise::rsqrt(tot / float(p.D) + 1e-6f) : 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < p.Q) {
        const float scale = metal::precise::rsqrt(float(p.D));
        float sc[8], m = -INFINITY;
        for (uint r = 0; r < p.R; ++r) {
            float tot = 0.0f;
            for (uint i = 0; i < 8; ++i) tot += part[8 + r * 4 + t][i];
            sc[r] = tot * inv[r] * scale;
            m = max(m, sc[r]);
        }
        float z = 0.0f;
        for (uint r = 0; r < p.R; ++r) { sc[r] = metal::precise::exp(sc[r] - m); z += sc[r]; }
        for (uint r = 0; r < p.R; ++r) wq[r][t] = sc[r] / z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint q = 0; q < p.Q; ++q)
        for (uint i = t; i < p.D; i += 256) {
            float acc = 0.0f;
            for (uint r = 0; r < p.R; ++r) acc += wq[r][q] * (states[(ulong)r * p.ld + i] * inv[r]);
            out[(ulong)q * p.ld + i] = acc;
        }
}

// message controllers per token: controller c (of n) reads x at xo[c] + t*D, m at (c*T + t)*D; out (c*T + t)*D
struct CtlBP { uint D; uint rank; float eps; uint xo0; uint xo1; uint xo2; uint T; uint n; };
kernel void ctl_pairb(device const float* x [[buffer(0)]], device const float* m [[buffer(1)]],
                      device float* pair [[buffer(2)]], constant CtlBP& p [[buffer(3)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[2][8];
    threadgroup float rs[2];
    const uint c = tg.x, tok = tg.y;
    device const float* xc = x + (c == 0 ? p.xo0 : c == 1 ? p.xo1 : p.xo2) + (ulong)tok * p.D;
    device const float* mc = m + ((ulong)c * p.T + tok) * p.D;
    device float* pc = pair + ((ulong)c * p.T + tok) * 2 * p.D;
    float sx = 0.0f, sm = 0.0f;
    for (uint i = t; i < p.D; i += 256) { sx += xc[i] * xc[i]; sm += mc[i] * mc[i]; }
    sx = simd_sum(sx); sm = simd_sum(sm);
    if (lane == 0) { part[0][sg] = sx; part[1][sg] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 2) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += part[t][i];
        rs[t] = metal::precise::rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < p.D; i += 256) { pc[i] = rbf(xc[i] * rs[0]); pc[p.D + i] = rbf(mc[i] * rs[1]); }
}
kernel void ctl_downb(device const float* pair [[buffer(0)]], device const ushort* d0 [[buffer(1)]],
                      device const ushort* d1 [[buffer(2)]], device const ushort* d2 [[buffer(3)]],
                      device float* hid [[buffer(4)]], constant CtlBP& p [[buffer(5)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    const uint per = (p.rank + 1) / 2, c = tg.x / per, tok = tg.y;
    const uint r = (tg.x % per) * 2 + sg / 4, quarter = sg % 4;
    const uint L = 2 * p.D, chunk = L / 4;
    device const ushort* down = c == 0 ? d0 : c == 1 ? d1 : d2;
    float acc = 0.0f;
    if (r < p.rank) {
        device const ushort* w = down + (ulong)r * L + quarter * chunk;
        device const float* pp = pair + ((ulong)c * p.T + tok) * L + quarter * chunk;
        for (uint i = lane; i < chunk; i += 32) acc += bf(w[i]) * pp[i];
    }
    acc = simd_sum(acc);
    if (lane == 0) part[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0 && quarter == 0 && r < p.rank)
        hid[((ulong)c * p.T + tok) * 128 + r] = rbf(part[sg] + part[sg + 1] + part[sg + 2] + part[sg + 3]);
}
kernel void ctl_outb(device const float* x [[buffer(0)]], device const float* m [[buffer(1)]],
                     device const float* hid [[buffer(2)]], device const ushort* f0 [[buffer(3)]],
                     device const ushort* f1 [[buffer(4)]], device const ushort* f2 [[buffer(5)]],
                     device const ushort* g0 [[buffer(6)]], device const ushort* g1 [[buffer(7)]],
                     device const ushort* g2 [[buffer(8)]], device float* out [[buffer(9)]],
                     constant CtlBP& p [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint per = (p.D + 7) / 8, c = tg.x / per, tok = tg.y;
    const uint i = (tg.x % per) * 8 + sg;
    if (i >= p.D) return;
    device const ushort* fw = c == 0 ? f0 : c == 1 ? f1 : f2;
    device const ushort* gw = c == 0 ? g0 : c == 1 ? g1 : g2;
    device const float* xc = x + (c == 0 ? p.xo0 : c == 1 ? p.xo1 : p.xo2) + (ulong)tok * p.D;
    device const float* mc = m + ((ulong)c * p.T + tok) * p.D;
    device const float* hc = hid + ((ulong)c * p.T + tok) * 128;
    device const ushort* f_ = fw + (ulong)i * p.rank;
    device const ushort* g_ = gw + (ulong)i * p.rank;
    float f = 0.0f, g = 0.0f;
    for (uint r = lane; r < p.rank; r += 32) { const float h = hc[r]; f += h * bf(f_[r]); g += h * bf(g_[r]); }
    f = simd_sum(f); g = simd_sum(g);
    if (lane == 0)
        out[((ulong)c * p.T + tok) * p.D + i] = (1.0f - metal::precise::tanh(f)) * xc[i] + metal::precise::tanh(g) * mc[i];
}

// short convolutions over T tokens in order (one thread per channel walks the tokens; state as in sconv/dconv)
struct ConvBP { uint C; uint W; float divisor; uint has_res; uint round_out; uint T; };
kernel void sconvb(device float* state [[buffer(0)]], device const ushort* w [[buffer(1)]],
                   device const float* x [[buffer(2)]], device const float* res [[buffer(3)]],
                   device float* out [[buffer(4)]], constant ConvBP& p [[buffer(5)]],
                   uint c [[thread_position_in_grid]]) {
    if (c >= p.C) return;
    const uint W = p.W;
    for (uint t = 0; t < p.T; ++t) {
        const ulong o = (ulong)t * p.C + c;
        const float input = x[o];
        float value = 0.0f;
        for (uint j = 0; j < W; ++j) {
            const float xv = j < W - 1 ? state[j * p.C + c] : input;
            value = value + xv * bf(w[c * W + j]);
        }
        float result = rbf((value + input) / p.divisor);
        if (p.has_res) result += res[o];
        out[o] = p.round_out ? rbf(result) : result;
        for (uint j = 0; j + 1 < W - 1; ++j) state[j * p.C + c] = state[(j + 1) * p.C + c];
        state[(W - 2) * p.C + c] = input;
    }
}
struct DConvBP { uint C; uint W; uint hd; float divisor; uint T; uint dld; };
kernel void dconvb(device float* state [[buffer(0)]], device const ushort* stat [[buffer(1)]],
                   device const float* dyn [[buffer(2)]], device const float* x [[buffer(3)]],
                   device float* out [[buffer(4)]], constant DConvBP& p [[buffer(5)]],
                   uint c [[thread_position_in_grid]]) {
    if (c >= p.C) return;
    const uint W = p.W, h = c / p.hd;
    for (uint t = 0; t < p.T; ++t) {
        const ulong o = (ulong)t * p.C + c;
        const float input = x[o];
        device const float* dt = dyn + (ulong)t * p.dld;
        float acc = 0.0f;
        for (uint lag = 0; lag < W; ++lag) {
            const float v = lag == 0 ? input : state[(W - 1 - lag) * p.C + c];
            const float wt = bf(stat[lag * p.C + c]) + dt[h * W + lag];
            acc = acc + v * wt;
        }
        out[o] = rbf((acc + input) / p.divisor);
        for (uint j = 0; j + 1 < W - 1; ++j) state[j * p.C + c] = state[(j + 1) * p.C + c];
        state[(W - 2) * p.C + c] = input;
    }
}

// head preparation per token (grid: slot x token); cache slot of token t is (pos0 + t) % cap. tau from position.
struct PrepBP { uint heads; uint kv; float clip; float rel_clip; float eps; uint global_; float log_alpha;
                float log_floor; uint pos0; uint cap; };
kernel void prep_headsb(device float* q_ [[buffer(0)]], device const float* k_ [[buffer(1)]],
                        device const float* v_ [[buffer(2)]], device float* r_ [[buffer(3)]],
                        device const ushort* qs [[buffer(4)]], device const ushort* rs [[buffer(5)]],
                        device ushort* kc_ [[buffer(6)]], device ushort* vc_ [[buffer(7)]],
                        constant PrepBP& p [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint slot = tg.x, tok = tg.y, KVD = p.kv * 128;
    const uint P = p.pos0 + tok;
    const float tau = p.global_ ? 1.0f + p.log_alpha * metal::precise::log(max(float(P + 1) / p.log_floor, 1.0f)) : 1.0f;
    device float* q = q_ + (ulong)tok * p.heads * 128;
    device const float* k = k_ + (ulong)tok * KVD;
    device const float* v = v_ + (ulong)tok * KVD;
    device float* r = r_ + (ulong)tok * p.heads * 16;
    device ushort* kc = kc_ + (ulong)(P % p.cap) * KVD;
    device ushort* vc = vc_ + (ulong)(P % p.cap) * KVD;
    if (slot >= p.heads + 2 * p.kv) {
        const uint head = slot - p.heads - 2 * p.kv;
        if (head >= p.heads || lane >= 16) return;
        float sum = 0.0f, own = 0.0f;
        for (uint i = 0; i < 16; ++i) {
            const float xv = r[head * 16 + i] * bf(rs[head * 16 + i]);
            sum += xv * xv;
            if (i == lane) own = xv;
        }
        const float f = p.rel_clip / (metal::precise::sqrt(sum) + 1e-6f);
        float o = rbf(own * (f > 1.0f ? 1.0f : f));
        if (tau != 1.0f) o = rbf(o * tau);
        r[head * 16 + lane] = o;
        return;
    }
    const bool query = slot < p.heads, value = slot >= p.heads + p.kv;
    const uint head = query ? slot : slot - p.heads - (value ? p.kv : 0);
    const uint off = head * 128 + lane * 4;
    float xs[4], sum = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        xs[i] = query ? q[off + i] : (value ? v[off + i] : k[off + i]);
        if (query) xs[i] *= bf(qs[off + i]);
        sum += xs[i] * xs[i];
    }
    sum = simd_sum(sum);
    float f;
    if (value) f = metal::precise::rsqrt(sum / 128.0f + p.eps);
    else { const float ratio = p.clip / (metal::precise::sqrt(sum) + 1e-6f); f = ratio > 1.0f ? 1.0f : ratio; }
    for (uint i = 0; i < 4; ++i) {
        float o = rbf(xs[i] * f);
        if (query) { if (tau != 1.0f) o = rbf(o * tau); q[off + i] = o; }
        else if (value) vc[off + i] = tobf(o);
        else kc[off + i] = tobf(o);
    }
}

// causal attention per (head, token); keys in blocks of 1024 with a running max (one block = same sums as attend)
struct AttBP { uint heads; uint kv; uint pos0; uint cap; uint extent; float scale; uint sliding; uint win; };
kernel void attendb(device const float* q [[buffer(0)]], device const float* r [[buffer(1)]],
                    device const ushort* kc [[buffer(2)]], device const ushort* vc [[buffer(3)]],
                    device const ushort* relp [[buffer(4)]], device const float* sink [[buffer(5)]],
                    device float* out [[buffer(6)]], constant AttBP& p [[buffer(7)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float qs[128];
    threadgroup float rv[16];
    threadgroup float red[8];
    threadgroup float s[1024];
    const uint h = tg.x, tok = tg.y;
    const uint P = p.pos0 + tok;
    const uint start = p.sliding ? (P + 1 > p.win ? P + 1 - p.win : 0) : 0;
    const uint n = P - start + 1;
    const uint kvh = h / (p.heads / p.kv);
    const ulong hq = (ulong)tok * p.heads + h;
    if (t < 128) qs[t] = p.scale * q[hq * 128 + t];
    if (t < 16) rv[t] = r[hq * 16 + t];
    const float sk = sink[hq];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = sk, z = 0.0f, acc = 0.0f;
    for (uint b0 = 0; b0 < n; b0 += 1024) {
        const uint nb = min(1024u, n - b0);
        float bm = m;
        for (uint i = t; i < nb; i += 256) {
            const uint pos = start + b0 + i;
            device const ushort* kr = kc + ((ulong)(pos % p.cap) * p.kv + kvh) * 128;
            float d = 0.0f;
            for (uint j = 0; j < 128; ++j) d += qs[j] * bf(kr[j]);
            const uint dist = P - pos;
            if (dist < p.extent) {
                float a = 0.0f;
                for (uint j = 0; j < 16; ++j) a += rv[j] * bf(relp[j * p.extent + dist]);
                d += rbf(a);
            }
            s[i] = d;
            bm = max(bm, d);
        }
        bm = simd_max(bm);
        if (lane == 0) red[sg] = bm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float nm = red[0];
        for (uint i = 1; i < 8; ++i) nm = max(nm, red[i]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float rescale = metal::precise::exp(m - nm);
        m = nm;
        float zz = 0.0f;
        for (uint i = t; i < nb; i += 256) { const float e = metal::precise::exp(s[i] - m); s[i] = e; zz += e; }
        zz = simd_sum(zz);
        if (lane == 0) red[sg] = zz;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float bz = 0.0f;
        for (uint i = 0; i < 8; ++i) bz += red[i];
        z = b0 == 0 ? bz : z * rescale + bz;
        if (t < 128) {
            if (b0 > 0) acc *= rescale;
            for (uint i = 0; i < nb; ++i) {
                const uint pos = start + b0 + i;
                acc += s[i] * bf(vc[((ulong)(pos % p.cap) * p.kv + kvh) * 128 + t]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float tot = metal::precise::exp(sk - m) + z;
    if (t < 128) out[hq * 128 + t] = rbf(acc / tot);
}

// router per token: scores [T][E] (8 tokens per weight read), top-k per token
struct RouteBP { uint E; uint D; uint topk; float route_scale; uint T; };
kernel void route_scoresb(device const float* x [[buffer(0)]], device const ushort* gw [[buffer(1)]],
                          device float* score [[buffer(2)]], constant RouteBP& p [[buffer(3)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const uint e = tg.x * 8 + sg;
    if (e >= p.E) return;
    const uint t0 = tg.y * 8, nt = min(8u, p.T - t0);
    device const ushort* w = gw + (ulong)e * p.D;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint i = lane; i < p.D; i += 32) {
        const float wv = bf(w[i]);
        for (uint j = 0; j < 8; ++j) {
            if (j >= nt) break;
            acc[j] += x[(ulong)(t0 + j) * p.D + i] * wv;
        }
    }
    for (uint j = 0; j < 8; ++j) {
        if (j >= nt) break;
        const float a = simd_sum(acc[j]);
        if (lane == 0) score[(ulong)(t0 + j) * p.E + e] = 1.0f / (1.0f + metal::precise::exp(-a));
    }
}
kernel void route_topkb(device const float* score_ [[buffer(0)]], device const float* bias [[buffer(1)]],
                        device int* idx_ [[buffer(2)]], device float* wts_ [[buffer(3)]],
                        constant RouteBP& p [[buffer(4)]], uint tok [[threadgroup_position_in_grid]],
                        uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[8];
    threadgroup int bi[8];
    threadgroup int chosen[16];
    device const float* score = score_ + (ulong)tok * p.E;
    device int* idx = idx_ + tok * 16;
    device float* wts = wts_ + tok * 16;
    float v = t < p.E ? score[t] + bias[t] : -INFINITY;
    for (uint k = 0; k < p.topk; ++k) {
        float b = v; int at = t < p.E ? int(t) : 0x7fffffff;
        for (uint o = 16; o > 0; o /= 2) {
            const float ob = simd_shuffle_down(b, o); const int oa = simd_shuffle_down(at, o);
            if (ob > b || (ob == b && oa < at)) { b = ob; at = oa; }
        }
        if (lane == 0) { bv[sg] = b; bi[sg] = at; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            float best = bv[0]; int a = bi[0];
            for (uint i = 1; i < 8; ++i) if (bv[i] > best || (bv[i] == best && bi[i] < a)) { best = bv[i]; a = bi[i]; }
            chosen[k] = a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(t) == chosen[k]) v = -INFINITY;
    }
    if (t == 0) {
        float sum = 0.0f;
        for (uint k = 0; k < p.topk; ++k) sum += score[chosen[k]];
        for (uint k = 0; k < p.topk; ++k) { idx[k] = chosen[k]; wts[k] = score[chosen[k]] / (sum + 1e-20f) * p.route_scale; }
    }
}

// experts per token (grid: rows x token); same per-token arithmetic as moe_gate_up3 / moe_down2
kernel void moe_gate_upb(device const uint* GW [[buffer(0)]], device const uchar* GS8 [[buffer(1)]],
                         device const ushort* GS [[buffer(2)]], device const ushort* GB [[buffer(3)]],
                         device const float* GG [[buffer(4)]],
                         device const uint* UW [[buffer(5)]], device const uchar* US8 [[buffer(6)]],
                         device const ushort* US [[buffer(7)]], device const ushort* UB [[buffer(8)]],
                         device const float* UG [[buffer(9)]],
                         device const float* x_ [[buffer(10)]], device const int* idx_ [[buffer(11)]],
                         device float* act_ [[buffer(12)]], constant MoeP& p [[buffer(13)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint r = tg.x * 8 + sg, tok = tg.y;
    if (r >= p.N * p.topk) return;
    device const float* x = x_ + (ulong)tok * p.K;
    device const int* idx = idx_ + tok * 16;
    device float* act = act_ + (ulong)tok * p.topk * p.N;
    const uint k = r / p.N, n = r % p.N;
    const uint e = uint(idx[k]);
    const float2 gu = dot_expert_gu(p.fmt, GW, GS8, GS, GB, UW, US8, US, UB, (ulong)e * p.N + n, p.K, x, lane);
    if (lane == 0) {
        float g = gu.x, u = gu.y;
        if (p.fmt == 1) { g *= GG[e]; u *= UG[e]; }
        g = rbf(g); u = rbf(u);
        const float a = metal::precise::tanh(g / p.gcap) * p.gcap * (1.0f / (1.0f + metal::precise::exp(-g)))
                      * metal::precise::tanh(u / p.ucap) * p.ucap;
        act[k * p.N + n] = rbf(a);
    }
}
kernel void moe_downb(device const uint* DW [[buffer(0)]], device const uchar* DS8 [[buffer(1)]],
                      device const ushort* DS [[buffer(2)]], device const ushort* DB [[buffer(3)]],
                      device const float* DG [[buffer(4)]], device const float* act_ [[buffer(5)]],
                      device const int* idx_ [[buffer(6)]], device const float* wts_ [[buffer(7)]],
                      device float* y_ [[buffer(8)]], constant MoeP& p [[buffer(9)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const uint n = tg.x * 8 + sg, tok = tg.y;
    if (n >= p.N) return;
    device const float* act = act_ + (ulong)tok * p.topk * p.K;
    device const int* idx = idx_ + tok * 16;
    device const float* wts = wts_ + tok * 16;
    float sum = 0.0f;
    for (uint k = 0; k < p.topk; ++k) {
        const uint e = uint(idx[k]);
        float d = dot_expert2(p.fmt, DW, DS8, DS, DB, (ulong)e * p.N + n, p.K, act + k * p.K, lane);
        if (p.fmt == 1) d *= DG[e];
        sum += rbf(d) * wts[k];
    }
    if (lane == 0) y_[(ulong)tok * p.N + n] = rbf(sum);
}

// ---------------------------------------------------------------------------------------------- prefill (2)
// MoE grouped by expert: assignments a = t * topk + k sorted by expert (list, off[E + 1]); each expert reads its
// weights once per 8 of its tokens. Per-token sums keep the order of moe_gate_up3 / moe_down2 exactly.
struct GrpP { uint E; uint T; uint topk; };
kernel void moe_group(device const int* idx [[buffer(0)]], device int* off [[buffer(1)]], device int* list [[buffer(2)]],
                      constant GrpP& p [[buffer(3)]], uint t [[thread_position_in_grid]]) {
    if (t != 0) return;
    for (uint e = 0; e <= p.E; ++e) off[e] = 0;
    for (uint a = 0; a < p.T * p.topk; ++a) off[idx[(a / p.topk) * 16 + a % p.topk] + 1] += 1;
    for (uint e = 0; e < p.E; ++e) off[e + 1] += off[e];
    // cursor per expert in a scratch row after the list
    device int* cur = list + p.T * p.topk;
    for (uint e = 0; e < p.E; ++e) cur[e] = off[e];
    for (uint a = 0; a < p.T * p.topk; ++a) {
        const int e = idx[(a / p.topk) * 16 + a % p.topk];
        list[cur[e]++] = int(a);
    }
}
kernel void moe_gate_upg(device const uint* GW [[buffer(0)]], device const uchar* GS8 [[buffer(1)]],
                         device const ushort* GS [[buffer(2)]], device const ushort* GB [[buffer(3)]],
                         device const float* GG [[buffer(4)]],
                         device const uint* UW [[buffer(5)]], device const uchar* US8 [[buffer(6)]],
                         device const ushort* US [[buffer(7)]], device const ushort* UB [[buffer(8)]],
                         device const float* UG [[buffer(9)]],
                         device const float* X [[buffer(10)]], device const int* off [[buffer(11)]],
                         device const int* list [[buffer(12)]], device float* act [[buffer(13)]],
                         constant MoeP& p [[buffer(14)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint n = tg.x * 8 + sg, e = tg.y;
    const int a0 = off[e], cnt = off[e + 1] - a0;
    if (cnt == 0 || n >= p.N || (p.cut && uint(cnt) > p.cut)) return;
    const ulong row = (ulong)e * p.N + n;
    const uint words = p.K / 8;
    device const uint* gw = GW + row * words;
    device const uint* uw = UW + row * words;
    for (int c0 = 0; c0 < cnt; c0 += 8) {
        const uint nt = min(8u, uint(cnt - c0));
        uint as[8];
        for (uint j = 0; j < 8; ++j) as[j] = j < nt ? uint(list[a0 + c0 + j]) : 0u;
        float ga[8] = {0, 0, 0, 0, 0, 0, 0, 0}, ua[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (p.fmt == 1) {
            device const uchar* gs = GS8 + row * (p.K / 16);
            device const uchar* us = US8 + row * (p.K / 16);
            for (uint i = lane; i < words; i += 32) {
                const uint g = gw[i], u = uw[i];
                const float gsc = e4m3(gs[i / 2]) * 16384.0f, usc = e4m3(us[i / 2]) * 16384.0f;
                float fg[8], fu[8];
                for (uint j = 0; j < 8; ++j) { fg[j] = fp4s(g >> (4 * j)); fu[j] = fp4s(u >> (4 * j)); }
                for (uint j = 0; j < 8; ++j) {
                    if (j >= nt) break;
                    device const float* x = X + (ulong)(as[j] / p.topk) * p.K + i * 8;
                    const float4 x0 = *(device const float4*)x, x1 = *(device const float4*)(x + 4);
                    const float gp = fg[0] * x0.x + fg[1] * x0.y + fg[2] * x0.z + fg[3] * x0.w
                                   + fg[4] * x1.x + fg[5] * x1.y + fg[6] * x1.z + fg[7] * x1.w;
                    const float up = fu[0] * x0.x + fu[1] * x0.y + fu[2] * x0.z + fu[3] * x0.w
                                   + fu[4] * x1.x + fu[5] * x1.y + fu[6] * x1.z + fu[7] * x1.w;
                    ga[j] += gsc * gp;
                    ua[j] += usc * up;
                }
            }
        } else {
            device const ushort* gs = GS + row * (p.K / 64); device const ushort* gb = GB + row * (p.K / 64);
            device const ushort* us = US + row * (p.K / 64); device const ushort* ub = UB + row * (p.K / 64);
            for (uint i = lane; i < words; i += 32) {
                const uint g = gw[i], u = uw[i];
                const float gsc = bf(gs[i / 8]), gbi = bf(gb[i / 8]), usc = bf(us[i / 8]), ubi = bf(ub[i / 8]);
                float wg[8], wu[8];
                for (uint j = 0; j < 8; ++j) {
                    wg[j] = gsc * float((g >> (4 * j)) & 0xf) + gbi;
                    wu[j] = usc * float((u >> (4 * j)) & 0xf) + ubi;
                }
                for (uint j = 0; j < 8; ++j) {
                    if (j >= nt) break;
                    device const float* x = X + (ulong)(as[j] / p.topk) * p.K + i * 8;
                    for (uint q = 0; q < 8; ++q) { ga[j] += wg[q] * x[q]; ua[j] += wu[q] * x[q]; }
                }
            }
        }
        for (uint j = 0; j < 8; ++j) {
            if (j >= nt) break;
            float g = simd_sum(ga[j]), u = simd_sum(ua[j]);
            if (lane == 0) {
                if (p.fmt == 1) { g *= GG[e]; u *= UG[e]; }
                g = rbf(g); u = rbf(u);
                const float a = metal::precise::tanh(g / p.gcap) * p.gcap * (1.0f / (1.0f + metal::precise::exp(-g)))
                              * metal::precise::tanh(u / p.ucap) * p.ucap;
                act[(ulong)as[j] * p.N + n] = rbf(a);
            }
        }
    }
}
// down per expert: dk[a][n] = bf16(dot) * w (one per assignment); moe_sumk adds the k of each token in order
kernel void moe_downg(device const uint* DW [[buffer(0)]], device const uchar* DS8 [[buffer(1)]],
                      device const ushort* DS [[buffer(2)]], device const ushort* DB [[buffer(3)]],
                      device const float* DG [[buffer(4)]], device const float* act [[buffer(5)]],
                      device const int* off [[buffer(6)]], device const int* list [[buffer(7)]],
                      device const float* wts [[buffer(8)]], device float* dk [[buffer(9)]],
                      constant MoeP& p [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint n = tg.x * 8 + sg, e = tg.y;
    const int a0 = off[e], cnt = off[e + 1] - a0;
    if (cnt == 0 || n >= p.N || (p.cut && uint(cnt) > p.cut)) return;
    const ulong row = (ulong)e * p.N + n;
    const uint words = p.K / 8;
    device const uint* w = DW + row * words;
    for (int c0 = 0; c0 < cnt; c0 += 8) {
        const uint nt = min(8u, uint(cnt - c0));
        uint as[8];
        for (uint j = 0; j < 8; ++j) as[j] = j < nt ? uint(list[a0 + c0 + j]) : 0u;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (p.fmt == 1) {
            device const uchar* s = DS8 + row * (p.K / 16);
            for (uint i = lane; i < words; i += 32) {
                const uint q = w[i];
                const float sc = e4m3(s[i / 2]) * 16384.0f;
                float f[8];
                for (uint j = 0; j < 8; ++j) f[j] = fp4s(q >> (4 * j));
                for (uint j = 0; j < 8; ++j) {
                    if (j >= nt) break;
                    device const float* x = act + (ulong)as[j] * p.K + i * 8;
                    const float4 x0 = *(device const float4*)x, x1 = *(device const float4*)(x + 4);
                    const float part = f[0] * x0.x + f[1] * x0.y + f[2] * x0.z + f[3] * x0.w
                                     + f[4] * x1.x + f[5] * x1.y + f[6] * x1.z + f[7] * x1.w;
                    acc[j] += sc * part;
                }
            }
        } else {
            device const ushort* s = DS + row * (p.K / 64);
            device const ushort* b = DB + row * (p.K / 64);
            for (uint i = lane; i < words; i += 32) {
                const uint q = w[i];
                const float sc = bf(s[i / 8]), bi = bf(b[i / 8]);
                float wv[8];
                for (uint j = 0; j < 8; ++j) wv[j] = sc * float((q >> (4 * j)) & 0xf) + bi;
                for (uint j = 0; j < 8; ++j) {
                    if (j >= nt) break;
                    device const float* x = act + (ulong)as[j] * p.K + i * 8;
                    const float4 x0 = *(device const float4*)x, x1 = *(device const float4*)(x + 4);
                    acc[j] += wv[0] * x0.x + wv[1] * x0.y + wv[2] * x0.z + wv[3] * x0.w
                            + wv[4] * x1.x + wv[5] * x1.y + wv[6] * x1.z + wv[7] * x1.w;
                }
            }
        }
        for (uint j = 0; j < 8; ++j) {
            if (j >= nt) break;
            float d = simd_sum(acc[j]);
            if (lane == 0) {
                if (p.fmt == 1) d *= DG[e];
                const uint t = as[j] / p.topk, k = as[j] % p.topk;
                dk[(ulong)as[j] * p.N + n] = rbf(d) * wts[t * 16 + k];
            }
        }
    }
}
struct SumKP { uint N; uint topk; uint T; };
kernel void moe_sumk(device const float* dk [[buffer(0)]], device float* y [[buffer(1)]],
                     constant SumKP& p [[buffer(2)]], uint gi [[thread_position_in_grid]]) {
    if (gi >= p.N * p.T) return;
    const uint t = gi / p.N, n = gi % p.N;
    float sum = 0.0f;
    for (uint k = 0; k < p.topk; ++k) sum += dk[((ulong)t * p.topk + k) * p.N + n];
    y[gi] = rbf(sum);
}

// Affine 8-bit matrix product with simdgroup matrices: Y[t][n] = sum_k X[t][k] * W[n][k], tile 32 tokens x 32 rows,
// K in steps of 32 (weights dequantized to f32 in threadgroup memory once per tile). 4 SIMD groups, 2 x 2 of 16x16.
kernel void qmm8s(device const uint* W [[buffer(0)]], device const ushort* S [[buffer(1)]],
                  device const ushort* B [[buffer(2)]], device const float* X [[buffer(3)]],
                  device float* Y [[buffer(4)]], constant QmmP& p [[buffer(5)]],
                  uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float Xs[32 * 32];
    threadgroup float Ws[32 * 32];
    threadgroup float Cs[32 * 32];
    const uint n0 = tg.x * 32, t0 = tg.y * 32;
    const uint sm = sg / 2, sn = sg % 2;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 2; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
    const uint lr = tid / 4, lc = (tid % 4) * 8;          // this thread loads row lr, columns lc..lc+7
    const uint words = p.K / 4, groups = p.K / 64;
    for (uint k0 = 0; k0 < p.K; k0 += 32) {
        {
            const uint t = t0 + lr;
            for (uint j = 0; j < 8; ++j) Xs[lr * 32 + lc + j] = t < p.T ? X[(ulong)t * p.ldx + k0 + lc + j] : 0.0f;
            const uint n = n0 + lr;
            if (n < p.N) {
                const uint g = (k0 + lc) / 64;
                const float sc = bf(S[(ulong)n * groups + g]), bi = bf(B[(ulong)n * groups + g]);
                for (uint h = 0; h < 2; ++h) {
                    const uint q = W[(ulong)n * words + (k0 + lc) / 4 + h];
                    for (uint j = 0; j < 4; ++j) Ws[lr * 32 + lc + h * 4 + j] = sc * float((q >> (8 * j)) & 0xff) + bi;
                }
            } else {
                for (uint j = 0; j < 8; ++j) Ws[lr * 32 + lc + j] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 a[2], b[2];
            for (uint i = 0; i < 2; ++i) simdgroup_load(a[i], Xs + (sm * 16 + i * 8) * 32 + kk, 32);
            for (uint j = 0; j < 2; ++j) simdgroup_load(b[j], Ws + (sn * 16 + j * 8) * 32 + kk, 32, ulong2(0, 0), true);
            for (uint i = 0; i < 2; ++i)
                for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j) simdgroup_store(acc[i][j], Cs + (sm * 16 + i * 8) * 32 + sn * 16 + j * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < 8; ++j) {
        const uint t = t0 + lr, n = n0 + lc + j;
        if (t < p.T && n < p.N) {
            const float a = Cs[lr * 32 + lc + j] * p.mul;
            Y[(ulong)t * p.ldy + n] = p.round_out ? rbf(a) : a;
        }
    }
}

// ---------------------------------------------------------------------------------------------- prefill (3)
// Expert grouping with one threadgroup (atomics); order inside an expert does not change any result below.
kernel void moe_group2(device const int* idx [[buffer(0)]], device int* off [[buffer(1)]], device int* list [[buffer(2)]],
                       constant GrpP& p [[buffer(3)]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup atomic_int cnt[256];
    threadgroup int base[257];
    if (t < p.E) atomic_store_explicit(&cnt[t], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint A = p.T * p.topk;
    for (uint a = t; a < A; a += 1024)
        atomic_fetch_add_explicit(&cnt[idx[(a / p.topk) * 16 + a % p.topk]], 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        base[0] = 0;
        for (uint e = 0; e < p.E; ++e) base[e + 1] = base[e] + atomic_load_explicit(&cnt[e], memory_order_relaxed);
        for (uint e = 0; e <= p.E; ++e) off[e] = base[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < p.E) atomic_store_explicit(&cnt[t], base[t], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint a = t; a < A; a += 1024) {
        const int e = idx[(a / p.topk) * 16 + a % p.topk];
        list[atomic_fetch_add_explicit(&cnt[e], 1, memory_order_relaxed)] = int(a);
    }
}

// Expert weights of one row, 8 values at k0 + lc (one u32 word of 4-bit), dequantized to f32. NVFP4 values carry
// the e4m3 block scale; the per-expert global scale is applied to the sums.
inline void deq8(uint fmt, device const uint* Wt, device const uchar* S8, device const ushort* S, device const ushort* B,
                 ulong row, uint K, uint k, threadgroup float* dst) {
    const uint q = Wt[row * (K / 8) + k / 8];
    if (fmt == 1) {
        const float sc = e4m3(S8[row * (K / 16) + k / 16]) * 16384.0f;
        for (uint j = 0; j < 8; ++j) dst[j] = fp4s(q >> (4 * j)) * sc;
    } else {
        const float sc = bf(S[row * (K / 64) + k / 64]), bi = bf(B[row * (K / 64) + k / 64]);
        for (uint j = 0; j < 8; ++j) dst[j] = sc * float((q >> (4 * j)) & 0xf) + bi;
    }
}

// gate/up per expert with simdgroup matrices: tile 32 assignments x 32 rows, K steps of 32. grid (N/32, E).
kernel void moe_gate_ups(device const uint* GW [[buffer(0)]], device const uchar* GS8 [[buffer(1)]],
                         device const ushort* GS [[buffer(2)]], device const ushort* GB [[buffer(3)]],
                         device const float* GG [[buffer(4)]],
                         device const uint* UW [[buffer(5)]], device const uchar* US8 [[buffer(6)]],
                         device const ushort* US [[buffer(7)]], device const ushort* UB [[buffer(8)]],
                         device const float* UG [[buffer(9)]],
                         device const float* X [[buffer(10)]], device const int* off [[buffer(11)]],
                         device const int* list [[buffer(12)]], device float* act [[buffer(13)]],
                         constant MoeP& p [[buffer(14)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float Xs[32 * 32], Wg[32 * 32], Wu[32 * 32];
    threadgroup int ra[32];
    const uint e = tg.y, n0 = tg.x * 32;
    const int a0 = off[e], cnt = off[e + 1] - a0;
    if (uint(cnt) <= p.cut) return;   // cnt == 0 included
    const uint sm = sg / 2, sn = sg % 2, lr = tid / 4, lc = (tid % 4) * 8;
    const ulong row = (ulong)e * p.N + n0 + lr;
    const bool rok = n0 + lr < p.N;
    for (int c0 = 0; c0 < cnt; c0 += 32) {
        if (tid < 32) ra[tid] = c0 + int(tid) < cnt ? list[a0 + c0 + tid] : -1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 cg[2][2], cu[2][2];
        for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 2; ++j) { cg[i][j] = simdgroup_float8x8(0.0f); cu[i][j] = simdgroup_float8x8(0.0f); }
        const int my = ra[lr];
        device const float* xr = X + (ulong)(my < 0 ? 0 : uint(my) / p.topk) * p.K;
        for (uint k0 = 0; k0 < p.K; k0 += 32) {
            for (uint j = 0; j < 8; ++j) Xs[lr * 32 + lc + j] = my < 0 ? 0.0f : xr[k0 + lc + j];
            if (rok) {
                deq8(p.fmt, GW, GS8, GS, GB, row, p.K, k0 + lc, Wg + lr * 32 + lc);
                deq8(p.fmt, UW, US8, US, UB, row, p.K, k0 + lc, Wu + lr * 32 + lc);
            } else {
                for (uint j = 0; j < 8; ++j) { Wg[lr * 32 + lc + j] = 0.0f; Wu[lr * 32 + lc + j] = 0.0f; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_float8x8 a[2], bg[2], bu[2];
                for (uint i = 0; i < 2; ++i) simdgroup_load(a[i], Xs + (sm * 16 + i * 8) * 32 + kk, 32);
                for (uint j = 0; j < 2; ++j) {
                    simdgroup_load(bg[j], Wg + (sn * 16 + j * 8) * 32 + kk, 32, ulong2(0, 0), true);
                    simdgroup_load(bu[j], Wu + (sn * 16 + j * 8) * 32 + kk, 32, ulong2(0, 0), true);
                }
                for (uint i = 0; i < 2; ++i)
                    for (uint j = 0; j < 2; ++j) {
                        simdgroup_multiply_accumulate(cg[i][j], a[i], bg[j], cg[i][j]);
                        simdgroup_multiply_accumulate(cu[i][j], a[i], bu[j], cu[i][j]);
                    }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint i = 0; i < 2; ++i)
            for (uint j = 0; j < 2; ++j) {
                simdgroup_store(cg[i][j], Wg + (sm * 16 + i * 8) * 32 + sn * 16 + j * 8, 32);
                simdgroup_store(cu[i][j], Wu + (sm * 16 + i * 8) * 32 + sn * 16 + j * 8, 32);
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (my >= 0) {
            for (uint j = 0; j < 8; ++j) {
                const uint n = n0 + lc + j;
                if (n >= p.N) break;
                float g = Wg[lr * 32 + lc + j], u = Wu[lr * 32 + lc + j];
                if (p.fmt == 1) { g *= GG[e]; u *= UG[e]; }
                g = rbf(g); u = rbf(u);
                const float v = metal::precise::tanh(g / p.gcap) * p.gcap * (1.0f / (1.0f + metal::precise::exp(-g)))
                              * metal::precise::tanh(u / p.ucap) * p.ucap;
                act[(ulong)my * p.N + n] = rbf(v);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
// down per expert with simdgroup matrices: rows of act per assignment -> dk[a][n] = bf16(dot * g) * w
kernel void moe_downs(device const uint* DW [[buffer(0)]], device const uchar* DS8 [[buffer(1)]],
                      device const ushort* DS [[buffer(2)]], device const ushort* DB [[buffer(3)]],
                      device const float* DG [[buffer(4)]], device const float* act [[buffer(5)]],
                      device const int* off [[buffer(6)]], device const int* list [[buffer(7)]],
                      device const float* wts [[buffer(8)]], device float* dk [[buffer(9)]],
                      constant MoeP& p [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float Xs[32 * 32], Ws[32 * 32];
    threadgroup int ra[32];
    const uint e = tg.y, n0 = tg.x * 32;
    const int a0 = off[e], cnt = off[e + 1] - a0;
    if (uint(cnt) <= p.cut) return;   // cnt == 0 included
    const uint sm = sg / 2, sn = sg % 2, lr = tid / 4, lc = (tid % 4) * 8;
    const ulong row = (ulong)e * p.N + n0 + lr;
    const bool rok = n0 + lr < p.N;
    for (int c0 = 0; c0 < cnt; c0 += 32) {
        if (tid < 32) ra[tid] = c0 + int(tid) < cnt ? list[a0 + c0 + tid] : -1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 c[2][2];
        for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 2; ++j) c[i][j] = simdgroup_float8x8(0.0f);
        const int my = ra[lr];
        device const float* xr = act + (ulong)(my < 0 ? 0 : uint(my)) * p.K;
        for (uint k0 = 0; k0 < p.K; k0 += 32) {
            for (uint j = 0; j < 8; ++j) Xs[lr * 32 + lc + j] = my < 0 ? 0.0f : xr[k0 + lc + j];
            if (rok) deq8(p.fmt, DW, DS8, DS, DB, row, p.K, k0 + lc, Ws + lr * 32 + lc);
            else for (uint j = 0; j < 8; ++j) Ws[lr * 32 + lc + j] = 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_float8x8 a[2], b[2];
                for (uint i = 0; i < 2; ++i) simdgroup_load(a[i], Xs + (sm * 16 + i * 8) * 32 + kk, 32);
                for (uint j = 0; j < 2; ++j) simdgroup_load(b[j], Ws + (sn * 16 + j * 8) * 32 + kk, 32, ulong2(0, 0), true);
                for (uint i = 0; i < 2; ++i)
                    for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(c[i][j], a[i], b[j], c[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint i = 0; i < 2; ++i)
            for (uint j = 0; j < 2; ++j) simdgroup_store(c[i][j], Ws + (sm * 16 + i * 8) * 32 + sn * 16 + j * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (my >= 0) {
            const uint t = uint(my) / p.topk, k = uint(my) % p.topk;
            const float w = wts[t * 16 + k];
            for (uint j = 0; j < 8; ++j) {
                const uint n = n0 + lc + j;
                if (n >= p.N) break;
                float d = Ws[lr * 32 + lc + j];
                if (p.fmt == 1) d *= DG[e];
                dk[(ulong)my * p.N + n] = rbf(d) * w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// short convolutions, all tokens in parallel: token t reads inputs t-W+1..t (state for the ones before the chunk);
// the state is moved to the last W-1 inputs afterwards by conv_state (separate dispatch).
kernel void sconvp(device const float* state [[buffer(0)]], device const ushort* w [[buffer(1)]],
                   device const float* x [[buffer(2)]], device const float* res [[buffer(3)]],
                   device float* out [[buffer(4)]], constant ConvBP& p [[buffer(5)]],
                   uint gi [[thread_position_in_grid]]) {
    if (gi >= p.C * p.T) return;
    const uint t = gi / p.C, c = gi % p.C, W = p.W;
    const float input = x[gi];
    float value = 0.0f;
    for (uint j = 0; j < W; ++j) {
        const int s = int(t) - int(W - 1) + int(j);          // input index of tap j (W-1 = current)
        const float xv = j == W - 1 ? input : (s >= 0 ? x[(ulong)s * p.C + c] : state[(uint(int(W - 1) + s)) * p.C + c]);
        value = value + xv * bf(w[c * W + j]);
    }
    float result = rbf((value + input) / p.divisor);
    if (p.has_res) result += res[gi];
    out[gi] = p.round_out ? rbf(result) : result;
}
kernel void dconvp(device const float* state [[buffer(0)]], device const ushort* stat [[buffer(1)]],
                   device const float* dyn [[buffer(2)]], device const float* x [[buffer(3)]],
                   device float* out [[buffer(4)]], constant DConvBP& p [[buffer(5)]],
                   uint gi [[thread_position_in_grid]]) {
    if (gi >= p.C * p.T) return;
    const uint t = gi / p.C, c = gi % p.C, W = p.W, h = c / p.hd;
    const float input = x[gi];
    device const float* dt = dyn + (ulong)t * p.dld;
    float acc = 0.0f;
    for (uint lag = 0; lag < W; ++lag) {
        const int s = int(t) - int(lag);
        const float v = lag == 0 ? input : (s >= 0 ? x[(ulong)s * p.C + c] : state[(uint(int(W - 1) + s)) * p.C + c]);
        const float wt = bf(stat[lag * p.C + c]) + dt[h * W + lag];
        acc = acc + v * wt;
    }
    out[gi] = rbf((acc + input) / p.divisor);
}
// state rows j = 0..W-2 (oldest first) become the inputs t = T-W+1+j (older ones from the old state)
kernel void conv_state(device float* state [[buffer(0)]], device const float* x [[buffer(1)]],
                       constant ConvBP& p [[buffer(2)]], uint c [[thread_position_in_grid]]) {
    if (c >= p.C) return;
    const uint W = p.W;
    float nv[8];
    for (uint j = 0; j + 1 < W; ++j) {
        const int s = int(p.T) - int(W - 1) + int(j);
        nv[j] = s >= 0 ? x[(ulong)s * p.C + c] : state[(uint(int(W - 1) + s)) * p.C + c];
    }
    for (uint j = 0; j + 1 < W; ++j) state[j * p.C + c] = nv[j];
}

// ============================================================================================== vision (ViT)
// Reference: mlx-vlm models/inkling2/vision.py. Activations bf16-valued f32; every MLX bf16 op rounds with rbf().
// erf as in MLX (metal/kernels/erf.h, max error < 1 ulp)
inline float erf_mlx(float a) {
    float r, s, t, u;
    t = metal::abs(a);
    s = a * a;
    if (t > 0.927734375f) {
        r = metal::fma(-1.72853470e-5f, t, 3.83197126e-4f);
        u = metal::fma(-3.88396438e-3f, t, 2.42546219e-2f);
        r = metal::fma(r, s, u);
        r = metal::fma(r, t, -1.06777877e-1f);
        r = metal::fma(r, t, -6.34846687e-1f);
        r = metal::fma(r, t, -1.28717512e-1f);
        r = metal::fma(r, t, -t);
        r = 1.0f - metal::exp(r);
        r = metal::copysign(r, a);
    } else {
        r = -5.96761703e-4f;
        r = metal::fma(r, s, 4.99119423e-3f);
        r = metal::fma(r, s, -2.67681349e-2f);
        r = metal::fma(r, s, 1.12819925e-1f);
        r = metal::fma(r, s, -3.76125336e-1f);
        r = metal::fma(r, s, 1.28379166e-1f);
        r = metal::fma(r, a, a);
    }
    return r;
}

// Products with simdgroup matrices (tile 32 x 32, K steps of 32), bf16 output, optional bf16 bias added after the
// rounding (MLX: bf16 matmul, then + bias). qmm8sv: affine 8-bit weights dequantized to bf16 as MLX's qmm does
// (uji_vision_ops: 100% equal), K % 32 == 0; mmb_bf16: bf16 weights,
// any K % 4 == 0 (tail zero-filled).
struct MmP { uint N; uint K; uint T; uint ldx; uint ldy; uint has_bias; };
kernel void qmm8sv(device const uint* W [[buffer(0)]], device const ushort* S [[buffer(1)]],
                   device const ushort* B [[buffer(2)]], device const float* X [[buffer(3)]],
                   device float* Y [[buffer(4)]], device const ushort* bias [[buffer(5)]],
                   constant MmP& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float Xs[32 * 32], Ws[32 * 32];
    const uint n0 = tg.x * 32, t0 = tg.y * 32, sm = sg / 2, sn = sg % 2, lr = tid / 4, lc = (tid % 4) * 8;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 2; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
    const uint words = p.K / 4, groups = p.K / 64;
    for (uint k0 = 0; k0 < p.K; k0 += 32) {
        const uint t = t0 + lr, n = n0 + lr;
        for (uint j = 0; j < 8; ++j) Xs[lr * 32 + lc + j] = t < p.T ? X[(ulong)t * p.ldx + k0 + lc + j] : 0.0f;
        if (n < p.N) {
            const uint g = (k0 + lc) / 64;
            const float sc = bf(S[(ulong)n * groups + g]), bi = bf(B[(ulong)n * groups + g]);
            for (uint h = 0; h < 2; ++h) {
                const uint q = W[(ulong)n * words + (k0 + lc) / 4 + h];
                for (uint j = 0; j < 4; ++j) Ws[lr * 32 + lc + h * 4 + j] = rbf(sc * float((q >> (8 * j)) & 0xff) + bi);
            }
        } else {
            for (uint j = 0; j < 8; ++j) Ws[lr * 32 + lc + j] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 a[2], b[2];
            for (uint i = 0; i < 2; ++i) simdgroup_load(a[i], Xs + (sm * 16 + i * 8) * 32 + kk, 32);
            for (uint j = 0; j < 2; ++j) simdgroup_load(b[j], Ws + (sn * 16 + j * 8) * 32 + kk, 32, ulong2(0, 0), true);
            for (uint i = 0; i < 2; ++i)
                for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j) simdgroup_store(acc[i][j], Xs + (sm * 16 + i * 8) * 32 + sn * 16 + j * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < 8; ++j) {
        const uint t = t0 + lr, n = n0 + lc + j;
        if (t < p.T && n < p.N) {
            float a = rbf(Xs[lr * 32 + lc + j]);
            if (p.has_bias) a = rbf(a + bf(bias[n]));
            Y[(ulong)t * p.ldy + n] = a;
        }
    }
}
kernel void mmb_bf16(device const ushort* W [[buffer(0)]], device const float* X [[buffer(1)]],
                     device float* Y [[buffer(2)]], device const ushort* bias [[buffer(3)]],
                     constant MmP& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float Xs[32 * 32], Ws[32 * 32];
    const uint n0 = tg.x * 32, t0 = tg.y * 32, sm = sg / 2, sn = sg % 2, lr = tid / 4, lc = (tid % 4) * 8;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 2; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
    for (uint k0 = 0; k0 < p.K; k0 += 32) {
        const uint t = t0 + lr, n = n0 + lr;
        for (uint j = 0; j < 8; ++j) {
            const uint k = k0 + lc + j;
            Xs[lr * 32 + lc + j] = (t < p.T && k < p.K) ? X[(ulong)t * p.ldx + k] : 0.0f;
            Ws[lr * 32 + lc + j] = (n < p.N && k < p.K) ? bf(W[(ulong)n * p.K + k]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 a[2], b[2];
            for (uint i = 0; i < 2; ++i) simdgroup_load(a[i], Xs + (sm * 16 + i * 8) * 32 + kk, 32);
            for (uint j = 0; j < 2; ++j) simdgroup_load(b[j], Ws + (sn * 16 + j * 8) * 32 + kk, 32, ulong2(0, 0), true);
            for (uint i = 0; i < 2; ++i)
                for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j) simdgroup_store(acc[i][j], Xs + (sm * 16 + i * 8) * 32 + sn * 16 + j * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < 8; ++j) {
        const uint t = t0 + lr, n = n0 + lc + j;
        if (t < p.T && n < p.N) {
            float a = rbf(Xs[lr * 32 + lc + j]);
            if (p.has_bias) a = rbf(a + bf(bias[n]));
            Y[(ulong)t * p.ldy + n] = a;
        }
    }
}

// LayerNorm (MLX: normalized value cast to bf16, then w * n + b rounded once), one threadgroup per row
struct LnP { uint D; float eps; };
kernel void layernorm(device const float* x [[buffer(0)]], device const ushort* w [[buffer(1)]],
                      device const ushort* b [[buffer(2)]], device float* y [[buffer(3)]],
                      constant LnP& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                      uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    device const float* xr = x + (ulong)row * p.D;
    device float* yr = y + (ulong)row * p.D;
    float s = 0.0f;
    for (uint i = t; i < p.D; i += 256) s += xr[i];
    s = simd_sum(s);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0; i < 8; ++i) tot += part[i];
    const float mean = tot / float(p.D);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v = 0.0f;
    for (uint i = t; i < p.D; i += 256) { const float d = xr[i] - mean; v += d * d; }
    v = simd_sum(v);
    if (lane == 0) part[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tot = 0.0f;
    for (uint i = 0; i < 8; ++i) tot += part[i];
    const float inv = metal::precise::rsqrt(tot / float(p.D) + p.eps);
    for (uint i = t; i < p.D; i += 256) {
        const float nrm = rbf((xr[i] - mean) * inv);
        yr[i] = rbf(bf(w[i]) * nrm + bf(b[i]));   // one rounding after w * n + b (100% equal to MLX, uji_layernorm.py)
    }
}

// ViT input rows: row 0 = class token (bf16-valued, prepared on the host), row 1 + i = bf16(patch_i + pos_i)
struct VEmbP { uint D; uint M; };
kernel void vis_embed(device const float* xp [[buffer(0)]], device const float* pos [[buffer(1)]],
                      device const float* cls [[buffer(2)]], device float* out [[buffer(3)]],
                      constant VEmbP& p [[buffer(4)]], uint gi [[thread_position_in_grid]]) {
    if (gi >= (p.M + 1) * p.D) return;
    const uint r = gi / p.D, d = gi % p.D;
    out[gi] = r == 0 ? cls[d] : rbf(xp[(ulong)(r - 1) * p.D + d] + pos[(ulong)(r - 1) * p.D + d]);
}

// 2D RoPE on q and k ([N][heads*64]): out = bf16(a * cos + rotate_pairs(a) * sin), rotate (a0, a1) -> (-a1, a0)
struct VRopeP { uint N; uint heads; };
kernel void vis_rope(device float* q [[buffer(0)]], device float* k [[buffer(1)]],
                     device const float* cs [[buffer(2)]], device const float* sn [[buffer(3)]],
                     constant VRopeP& p [[buffer(4)]], uint gi [[thread_position_in_grid]]) {
    const uint per = p.heads * 32;
    if (gi >= p.N * per) return;
    const uint n = gi / per, j = gi % 32, h = (gi % per) / 32;
    const ulong o = ((ulong)n * p.heads + h) * 64 + 2 * j;
    const float c0 = cs[n * 64 + 2 * j], c1 = cs[n * 64 + 2 * j + 1];
    const float s0 = sn[n * 64 + 2 * j], s1 = sn[n * 64 + 2 * j + 1];
    float a0 = q[o], a1 = q[o + 1];
    q[o] = rbf(a0 * c0 + (-a1) * s0);
    q[o + 1] = rbf(a1 * c1 + a0 * s1);
    a0 = k[o]; a1 = k[o + 1];
    k[o] = rbf(a0 * c0 + (-a1) * s0);
    k[o + 1] = rbf(a1 * c1 + a0 * s1);
}

// bidirectional attention per (head, token), head dim 64, keys in blocks of 1024 with a running max
struct VAttP { uint N; uint heads; float scale; uint dbg; };   // dbg: vis_attn_mma writes row max, sum
kernel void vis_attn(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                     device const float* v [[buffer(2)]], device float* out [[buffer(3)]],
                     constant VAttP& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float qs[64];
    threadgroup float red[8];
    threadgroup float s[1024];
    const uint h = tg.x, i = tg.y;
    const ulong qo = ((ulong)i * p.heads + h) * 64;
    if (t < 64) qs[t] = q[qo + t] * p.scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = -INFINITY, z = 0.0f, acc = 0.0f;
    for (uint b0 = 0; b0 < p.N; b0 += 1024) {
        const uint nb = min(1024u, p.N - b0);
        float bm = m;
        for (uint j = t; j < nb; j += 256) {
            device const float* kr = k + ((ulong)(b0 + j) * p.heads + h) * 64;
            float d = 0.0f;
            for (uint e = 0; e < 64; ++e) d += qs[e] * kr[e];
            s[j] = d;
            bm = max(bm, d);
        }
        bm = simd_max(bm);
        if (lane == 0) red[sg] = bm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float nm = red[0];
        for (uint e = 1; e < 8; ++e) nm = max(nm, red[e]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float rescale = b0 == 0 ? 1.0f : metal::precise::exp(m - nm);
        m = nm;
        float zz = 0.0f;
        for (uint j = t; j < nb; j += 256) { const float e = metal::precise::exp(s[j] - m); s[j] = e; zz += e; }
        zz = simd_sum(zz);
        if (lane == 0) red[sg] = zz;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float bz = 0.0f;
        for (uint e = 0; e < 8; ++e) bz += red[e];
        z = z * rescale + bz;
        if (t < 64) {
            acc *= rescale;
            for (uint j = 0; j < nb; ++j) acc += s[j] * v[((ulong)(b0 + j) * p.heads + h) * 64 + t];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t < 64) out[qo + t] = rbf(acc / z);
}

// x = bf16(x + bf16(lambda * y)) ([N][D], lambda bf16 [D])
struct VScP { uint D; uint n; };
kernel void vis_scale_add(device float* x [[buffer(0)]], device const float* y [[buffer(1)]],
                          device const ushort* lam [[buffer(2)]], constant VScP& p [[buffer(3)]],
                          uint gi [[thread_position_in_grid]]) {
    if (gi >= p.n) return;
    x[gi] = rbf(x[gi] + rbf(bf(lam[gi % p.D]) * y[gi]));
}

// nn.gelu in bf16: x * (1 + erf(x / sqrt(2))) / 2 with every op rounded (sqrt(2) itself becomes bf16 1.4140625)
kernel void gelu_bf16(device float* x [[buffer(0)]], constant uint& n [[buffer(1)]],
                      uint gi [[thread_position_in_grid]]) {
    if (gi >= n) return;
    const float a = x[gi];
    const float e = rbf(erf_mlx(rbf(a / 1.4140625f)));
    x[gi] = rbf(rbf(a * rbf(1.0f + e)) * 0.5f);
}

// image features into the prompt rows: dst[pair.x] = src[pair.y] (rows of D)
struct ScatP { uint D; uint m; };
kernel void scatter_rows(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                         device const int2* pairs [[buffer(2)]], constant ScatP& p [[buffer(3)]],
                         uint gi [[thread_position_in_grid]]) {
    if (gi >= p.D * p.m) return;
    const int2 pr = pairs[gi / p.D];
    const uint d = gi % p.D;
    dst[(ulong)pr.x * p.D + d] = src[(ulong)pr.y * p.D + d];
}

// Bidirectional attention with simdgroup matrices: 32 queries of one head per threadgroup (4 SIMD groups x 8 rows),
// keys in tiles of 32. Pass 1: row max and sum of exp; pass 2: P = exp(S - max) (f32) times V. Same probabilities
// as vis_attn (one softmax over all keys), only the order of the sums differs.
kernel void vis_attn_mma(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                         device const float* v [[buffer(2)]], device float* out [[buffer(3)]],
                         constant VAttP& p [[buffer(4)]], device float* dbg [[buffer(5)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float Qs[32 * 64], Ks[32 * 64], Vs[32 * 64], Ss[4 * 8 * 32];
    const uint q0 = tg.x * 32, h = tg.y, HD = p.heads * 64;
    for (uint i = tid; i < 32 * 64; i += 128) {
        const uint r = i / 64, d = i % 64;
        Qs[i] = q0 + r < p.N ? q[(ulong)(q0 + r) * HD + h * 64 + d] * p.scale : 0.0f;
    }
    threadgroup float* S = Ss + sg * 8 * 32;
    const uint rr = lane / 4, c0 = (lane % 4) * 8;      // this lane: row rr of the SIMD group's 8, columns c0..c0+7
    float m = -INFINITY, l = 0.0f;
    // pass 1
    for (uint k0 = 0; k0 < p.N; k0 += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 32 * 64; i += 128) {
            const uint r = i / 64, d = i % 64;
            Ks[i] = k0 + r < p.N ? k[(ulong)(k0 + r) * HD + h * 64 + d] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < 4; ++j) {
            simdgroup_float8x8 c = simdgroup_float8x8(0.0f);
            for (uint d = 0; d < 8; ++d) {
                simdgroup_float8x8 a, b;
                simdgroup_load(a, Qs + sg * 8 * 64 + d * 8, 64);
                simdgroup_load(b, Ks + j * 8 * 64 + d * 8, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c, a, b, c);
            }
            simdgroup_store(c, S + j * 8, 32);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float tm = -INFINITY;
        for (uint e = 0; e < 8; ++e) if (k0 + c0 + e < p.N) tm = max(tm, S[rr * 32 + c0 + e]);
        tm = max(tm, simd_shuffle_xor(tm, 1u));
        tm = max(tm, simd_shuffle_xor(tm, 2u));
        const float nm = max(m, tm);
        float ts = 0.0f;
        for (uint e = 0; e < 8; ++e) if (k0 + c0 + e < p.N) ts += metal::precise::exp(S[rr * 32 + c0 + e] - nm);
        ts += simd_shuffle_xor(ts, 1u);
        ts += simd_shuffle_xor(ts, 2u);
        l = (m == -INFINITY ? 0.0f : l * metal::precise::exp(m - nm)) + ts;
        m = nm;
    }
    if (p.dbg && lane % 4 == 0 && q0 + sg * 8 + rr < p.N) {
        dbg[((q0 + sg * 8 + rr) * p.heads + h) * 2] = m;
        dbg[((q0 + sg * 8 + rr) * p.heads + h) * 2 + 1] = l;
    }
    // pass 2: S again (simdgroup products), P = exp(S - max) in f32, then P V per lane from threadgroup memory:
    // lane = row rr of the SIMD group's 8, output dims (lane % 4) * 16 .. + 16
    float acc[16];
    for (uint e = 0; e < 16; ++e) acc[e] = 0.0f;
    const uint d0 = (lane % 4) * 16;
    for (uint k0 = 0; k0 < p.N; k0 += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 32 * 64; i += 128) {
            const uint r = i / 64, d = i % 64;
            const bool in = k0 + r < p.N;
            Ks[i] = in ? k[(ulong)(k0 + r) * HD + h * 64 + d] : 0.0f;
            Vs[i] = in ? v[(ulong)(k0 + r) * HD + h * 64 + d] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < 4; ++j) {
            simdgroup_float8x8 c = simdgroup_float8x8(0.0f);
            for (uint d = 0; d < 8; ++d) {
                simdgroup_float8x8 a, b;
                simdgroup_load(a, Qs + sg * 8 * 64 + d * 8, 64);
                simdgroup_load(b, Ks + j * 8 * 64 + d * 8, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c, a, b, c);
            }
            simdgroup_store(c, S + j * 8, 32);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = 0; e < 8; ++e) {
            const uint ci = rr * 32 + c0 + e;
            S[ci] = k0 + c0 + e < p.N ? metal::precise::exp(S[ci] - m) : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint key = 0; key < 32; ++key) {
            const float pw = S[rr * 32 + key];
            threadgroup const float* vr = Vs + key * 64 + d0;
            for (uint e = 0; e < 16; ++e) acc[e] += pw * vr[e];
        }
    }
    const uint row = q0 + sg * 8 + rr;
    if (row < p.N)
        for (uint e = 0; e < 16; ++e) out[(ulong)row * HD + h * 64 + d0 + e] = rbf(acc[e] / l);
}

// test only (--uji-vattn): S = (scale * Q) K^T of the first 32 queries x 32 keys of head 0, with the same loads and
// simdgroup products as vis_attn_mma pass 1; out [32][32]
kernel void uji_mma_s(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                      device float* out [[buffer(2)]], constant VAttP& p [[buffer(3)]],
                      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float Qs[32 * 64], Ks[32 * 64], Ss[4 * 8 * 32];
    const uint HD = p.heads * 64;
    for (uint i = tid; i < 32 * 64; i += 128) {
        const uint r = i / 64, d = i % 64;
        Qs[i] = r < p.N ? q[(ulong)r * HD + d] * p.scale : 0.0f;
        Ks[i] = r < p.N ? k[(ulong)r * HD + d] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* S = Ss + sg * 8 * 32;
    for (uint j = 0; j < 4; ++j) {
        simdgroup_float8x8 c = simdgroup_float8x8(0.0f);
        for (uint d = 0; d < 8; ++d) {
            simdgroup_float8x8 a, b;
            simdgroup_load(a, Qs + sg * 8 * 64 + d * 8, 64);
            simdgroup_load(b, Ks + j * 8 * 64 + d * 8, 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c, a, b, c);
        }
        simdgroup_store(c, S + j * 8, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 32 * 32; i += 128) out[i] = Ss[(i / 32) * 32 + i % 32];
}

// ---------------------------------------------------------------------------------------------- decode attention, split
// Keys of one head in parts of 256, one threadgroup per (head, part): part max, sum of exp, and exp-weighted values
// (part[(h * P + c) * 130]: max, sum, 128 values). attend_comb merges the parts with the sink logit.
kernel void attend_part(device const float* q [[buffer(0)]], device const float* r [[buffer(1)]],
                        device const ushort* kc [[buffer(2)]], device const ushort* vc [[buffer(3)]],
                        device const ushort* relp [[buffer(4)]], device float* part [[buffer(5)]],
                        constant AttP& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float qs[128];
    threadgroup float rv[16];
    threadgroup float red[8];
    threadgroup float s[256];
    const uint h = tg.x, c = tg.y;
    const uint kvh = h / (p.heads / p.kv);
    const uint n = p.pos - p.start + 1, P = (n + 255) / 256;
    const uint i0 = c * 256, nb = min(256u, n - i0);
    if (t < 128) qs[t] = p.scale * q[h * 128 + t];
    if (t < 16) rv[t] = r[h * 16 + t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = -INFINITY;
    if (t < nb) {
        const uint pos = p.start + i0 + t;
        device const ushort* kr = kc + ((ulong)(pos % p.cap) * p.kv + kvh) * 128;
        float d = 0.0f;
        for (uint j = 0; j < 128; ++j) d += qs[j] * bf(kr[j]);
        const uint dist = p.pos - pos;
        if (dist < p.extent) {
            float acc = 0.0f;
            for (uint j = 0; j < 16; ++j) acc += rv[j] * bf(relp[j * p.extent + dist]);
            d += rbf(acc);
        }
        s[t] = d;
        m = d;
    }
    m = simd_max(m);
    if (lane == 0) red[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = red[0];
    for (uint i = 1; i < 8; ++i) m = max(m, red[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float e = 0.0f;
    if (t < nb) { e = metal::precise::exp(s[t] - m); s[t] = e; }
    float z = simd_sum(e);
    if (lane == 0) red[sg] = z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* out = part + ((ulong)h * P + c) * 130;
    if (t == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += red[i];
        out[0] = m;
        out[1] = tot;
    }
    if (t < 128) {
        float acc = 0.0f;
        for (uint i = 0; i < nb; ++i) {
            const uint pos = p.start + i0 + i;
            acc += s[i] * bf(vc[((ulong)(pos % p.cap) * p.kv + kvh) * 128 + t]);
        }
        out[2 + t] = acc;
    }
}
kernel void attend_comb(device const float* part [[buffer(0)]], device const float* sink [[buffer(1)]],
                        device float* outp [[buffer(2)]], constant AttP& p [[buffer(3)]],
                        uint h [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    const uint n = p.pos - p.start + 1, P = (n + 255) / 256;
    device const float* pp = part + (ulong)h * P * 130;
    float m = sink[h];
    for (uint c = 0; c < P; ++c) m = max(m, pp[c * 130]);
    float tot = metal::precise::exp(sink[h] - m), acc = 0.0f;
    for (uint c = 0; c < P; ++c) {
        const float f = metal::precise::exp(pp[c * 130] - m);
        tot += pp[c * 130 + 1] * f;
        acc += pp[c * 130 + 2 + t] * f;
    }
    outp[h * 128 + t] = rbf(acc / tot);
}

// ---------------------------------------------------------------------------------------------- larger tiles
// Affine 8-bit products on 64 x 64 tiles: 4 SIMD groups of 32 x 32 (16 accumulators each), K steps of 32,
// 16 values per thread per load. qmm8s64: f32 weights (text prefill); qmm8sv64: bf16 weights + bias (vision).
#define U_FULL _Pragma("clang loop unroll(full)")
template <bool VIS>
inline void qmm64_body(device const uint* W, device const ushort* S, device const ushort* B, device const float* X,
                       device float* Y, device const ushort* bias, uint N, uint K, uint T, uint ldx, uint ldy,
                       uint round_out, float mul, uint has_bias, uint2 tg, uint tid, uint sg,
                       threadgroup float* buf) {
    threadgroup float* Xs = buf;            // [64][32]
    threadgroup float* Ws = buf + 64 * 32;  // [64][32]
    const uint n0 = tg.x * 64, t0 = tg.y * 64, sm = sg / 2, sn = sg % 2;
    const uint lr = tid / 2, lc = (tid % 2) * 16;
    simdgroup_float8x8 acc[4][4];
    U_FULL for (uint i = 0; i < 4; ++i) U_FULL for (uint j = 0; j < 4; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
    const uint words = K / 4, groups = K / 64;
    for (uint k0 = 0; k0 < K; k0 += 32) {
        const uint t = t0 + lr, n = n0 + lr;
        if (t < T) {
            device const float4* xr = (device const float4*)(X + (ulong)t * ldx + k0 + lc);
            for (uint j = 0; j < 4; ++j) *(threadgroup float4*)(Xs + lr * 32 + lc + 4 * j) = xr[j];
        } else {
            for (uint j = 0; j < 16; ++j) Xs[lr * 32 + lc + j] = 0.0f;
        }
        if (n < N) {
            const uint g = (k0 + lc) / 64;
            const float sc = bf(S[(ulong)n * groups + g]), bi = bf(B[(ulong)n * groups + g]);
            device const uint* wr = W + (ulong)n * words + (k0 + lc) / 4;
            for (uint h = 0; h < 4; ++h) {
                const uint q = wr[h];
                for (uint j = 0; j < 4; ++j) {
                    const float w = sc * float((q >> (8 * j)) & 0xff) + bi;
                    Ws[lr * 32 + lc + h * 4 + j] = VIS ? rbf(w) : w;
                }
            }
        } else {
            for (uint j = 0; j < 16; ++j) Ws[lr * 32 + lc + j] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        U_FULL for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 a[4], b[4];
            U_FULL for (uint i = 0; i < 4; ++i) simdgroup_load(a[i], Xs + (sm * 32 + i * 8) * 32 + kk, 32);
            U_FULL for (uint j = 0; j < 4; ++j) simdgroup_load(b[j], Ws + (sn * 32 + j * 8) * 32 + kk, 32, ulong2(0, 0), true);
            U_FULL for (uint i = 0; i < 4; ++i)
                U_FULL for (uint j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* Cs = buf;            // [64][64], reuses Xs and Ws
    U_FULL for (uint i = 0; i < 4; ++i)
        U_FULL for (uint j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], Cs + (sm * 32 + i * 8) * 64 + sn * 32 + j * 8, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint cr = tid / 2, cc = (tid % 2) * 32, t = t0 + cr;
    if (t < T)
        for (uint j = 0; j < 32; ++j) {
            const uint n = n0 + cc + j;
            if (n >= N) break;
            float a = Cs[cr * 64 + cc + j] * mul;
            if (VIS) { a = rbf(a); if (has_bias) a = rbf(a + bf(bias[n])); }
            else if (round_out) a = rbf(a);
            Y[(ulong)t * ldy + n] = a;
        }
}
kernel void qmm8s64(device const uint* W [[buffer(0)]], device const ushort* S [[buffer(1)]],
                    device const ushort* B [[buffer(2)]], device const float* X [[buffer(3)]],
                    device float* Y [[buffer(4)]], constant QmmP& p [[buffer(5)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float buf[64 * 64];
    qmm64_body<false>(W, S, B, X, Y, S, p.N, p.K, p.T, p.ldx, p.ldy, p.round_out, p.mul, 0u, tg, tid, sg, buf);
}
kernel void qmm8sv64(device const uint* W [[buffer(0)]], device const ushort* S [[buffer(1)]],
                     device const ushort* B [[buffer(2)]], device const float* X [[buffer(3)]],
                     device float* Y [[buffer(4)]], device const ushort* bias [[buffer(5)]],
                     constant MmP& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float buf[64 * 64];
    qmm64_body<true>(W, S, B, X, Y, bias, p.N, p.K, p.T, p.ldx, p.ldy, 1u, 1.0f, p.has_bias, tg, tid, sg, buf);
}

// ViT attention, one pass: 64 queries of one head per threadgroup (8 SIMD groups x 8 rows), Q kept as simdgroup
// matrices, keys in tiles of 32; per lane (one row): running max and sum, rescaled accumulators, P V from
// threadgroup memory (the per-lane P V verified by --uji-vattn).
kernel void vis_attn_1p(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                        device const float* v [[buffer(2)]], device float* out [[buffer(3)]],
                        constant VAttP& p [[buffer(4)]], device float* dbg [[buffer(5)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float Ks[32 * 64], Vs[32 * 64], Ss[8 * 8 * 32];
    const uint q0 = tg.x * 64, h = tg.y, HD = p.heads * 64;
    // Q tile [64][64] staged through Ks (rows 0-31) and Vs (rows 32-63), then into registers
    for (uint i = tid; i < 64 * 64; i += 256) {
        const uint r = i / 64, d = i % 64;
        const float val = q0 + r < p.N ? q[(ulong)(q0 + r) * HD + h * 64 + d] * p.scale : 0.0f;
        if (r < 32) Ks[r * 64 + d] = val; else Vs[(r - 32) * 64 + d] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 qf[8];
    threadgroup const float* qsrc = sg < 4 ? Ks + sg * 8 * 64 : Vs + (sg - 4) * 8 * 64;
    U_FULL for (uint d = 0; d < 8; ++d) simdgroup_load(qf[d], qsrc + d * 8, 64);
    threadgroup float* S = Ss + sg * 8 * 32;
    const uint rr = lane / 4, c0 = (lane % 4) * 8, d0 = (lane % 4) * 16;
    float m = -INFINITY, l = 0.0f, acc[16];
    for (uint e = 0; e < 16; ++e) acc[e] = 0.0f;
    for (uint k0 = 0; k0 < p.N; k0 += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 32 * 64; i += 256) {
            const uint r = i / 64, d = i % 64;
            const bool in = k0 + r < p.N;
            Ks[i] = in ? k[(ulong)(k0 + r) * HD + h * 64 + d] : 0.0f;
            Vs[i] = in ? v[(ulong)(k0 + r) * HD + h * 64 + d] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        U_FULL for (uint j = 0; j < 4; ++j) {
            simdgroup_float8x8 c = simdgroup_float8x8(0.0f);
            U_FULL for (uint d = 0; d < 8; ++d) {
                simdgroup_float8x8 b;
                simdgroup_load(b, Ks + j * 8 * 64 + d * 8, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c, qf[d], b, c);
            }
            simdgroup_store(c, S + j * 8, 32);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float tm = -INFINITY;
        for (uint e = 0; e < 8; ++e) if (k0 + c0 + e < p.N) tm = max(tm, S[rr * 32 + c0 + e]);
        tm = max(tm, simd_shuffle_xor(tm, 1u));
        tm = max(tm, simd_shuffle_xor(tm, 2u));
        const float nm = max(m, tm);
        const float f = m == -INFINITY ? 0.0f : metal::precise::exp(m - nm);
        float ts = 0.0f;
        for (uint e = 0; e < 8; ++e) {
            const uint ci = rr * 32 + c0 + e;
            const float pe = k0 + c0 + e < p.N ? metal::precise::exp(S[ci] - nm) : 0.0f;
            S[ci] = pe;
            ts += pe;
        }
        ts += simd_shuffle_xor(ts, 1u);
        ts += simd_shuffle_xor(ts, 2u);
        l = l * f + ts;
        m = nm;
        for (uint e = 0; e < 16; ++e) acc[e] *= f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint key = 0; key < 32; ++key) {
            const float pw = S[rr * 32 + key];
            threadgroup const float* vr = Vs + key * 64 + d0;
            for (uint e = 0; e < 16; ++e) acc[e] += pw * vr[e];
        }
    }
    const uint row = q0 + sg * 8 + rr;
    if (p.dbg && lane % 4 == 0 && row < p.N) { dbg[(row * p.heads + h) * 2] = m; dbg[(row * p.heads + h) * 2 + 1] = l; }
    if (row < p.N)
        for (uint e = 0; e < 16; ++e) out[(ulong)row * HD + h * 64 + d0 + e] = rbf(acc[e] / l);
}

// MoE per expert with 32 assignments x 64 rows per tile: SIMD group sg owns rows sg*16..+16 for all 32 assignments.
kernel void moe_gate_ups64(device const uint* GW [[buffer(0)]], device const uchar* GS8 [[buffer(1)]],
                           device const ushort* GS [[buffer(2)]], device const ushort* GB [[buffer(3)]],
                           device const float* GG [[buffer(4)]],
                           device const uint* UW [[buffer(5)]], device const uchar* US8 [[buffer(6)]],
                           device const ushort* US [[buffer(7)]], device const ushort* UB [[buffer(8)]],
                           device const float* UG [[buffer(9)]],
                           device const float* X [[buffer(10)]], device const int* off [[buffer(11)]],
                           device const int* list [[buffer(12)]], device float* act [[buffer(13)]],
                           constant MoeP& p [[buffer(14)]], uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float Xs[32 * 32], Wg[64 * 32], Wu[64 * 32];
    threadgroup int ra[32];
    const uint e = tg.y, n0 = tg.x * 64;
    const int a0 = off[e], cnt = off[e + 1] - a0;
    if (uint(cnt) <= p.cut) return;
    const uint xr_ = tid / 4, xc_ = (tid % 4) * 8;      // X loads: row, 8 columns
    const uint wr_ = tid / 2, wc_ = (tid % 2) * 16;     // W loads: row, 16 columns
    const ulong row = (ulong)e * p.N + n0 + wr_;
    const bool rok = n0 + wr_ < p.N;
    for (int c0 = 0; c0 < cnt; c0 += 32) {
        if (tid < 32) ra[tid] = c0 + int(tid) < cnt ? list[a0 + c0 + tid] : -1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 cg[4][2], cu[4][2];
        U_FULL for (uint i = 0; i < 4; ++i) U_FULL for (uint j = 0; j < 2; ++j) {
            cg[i][j] = simdgroup_float8x8(0.0f); cu[i][j] = simdgroup_float8x8(0.0f);
        }
        const int my = ra[xr_];
        device const float* xr = X + (ulong)(my < 0 ? 0 : uint(my) / p.topk) * p.K;
        for (uint k0 = 0; k0 < p.K; k0 += 32) {
            for (uint j = 0; j < 8; ++j) Xs[xr_ * 32 + xc_ + j] = my < 0 ? 0.0f : xr[k0 + xc_ + j];
            if (rok) {
                deq8(p.fmt, GW, GS8, GS, GB, row, p.K, k0 + wc_, Wg + wr_ * 32 + wc_);
                deq8(p.fmt, GW, GS8, GS, GB, row, p.K, k0 + wc_ + 8, Wg + wr_ * 32 + wc_ + 8);
                deq8(p.fmt, UW, US8, US, UB, row, p.K, k0 + wc_, Wu + wr_ * 32 + wc_);
                deq8(p.fmt, UW, US8, US, UB, row, p.K, k0 + wc_ + 8, Wu + wr_ * 32 + wc_ + 8);
            } else {
                for (uint j = 0; j < 16; ++j) { Wg[wr_ * 32 + wc_ + j] = 0.0f; Wu[wr_ * 32 + wc_ + j] = 0.0f; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            U_FULL for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_float8x8 a[4], bg[2], bu[2];
                U_FULL for (uint i = 0; i < 4; ++i) simdgroup_load(a[i], Xs + (i * 8) * 32 + kk, 32);
                U_FULL for (uint j = 0; j < 2; ++j) {
                    simdgroup_load(bg[j], Wg + (sg * 16 + j * 8) * 32 + kk, 32, ulong2(0, 0), true);
                    simdgroup_load(bu[j], Wu + (sg * 16 + j * 8) * 32 + kk, 32, ulong2(0, 0), true);
                }
                U_FULL for (uint i = 0; i < 4; ++i)
                    U_FULL for (uint j = 0; j < 2; ++j) {
                        simdgroup_multiply_accumulate(cg[i][j], a[i], bg[j], cg[i][j]);
                        simdgroup_multiply_accumulate(cu[i][j], a[i], bu[j], cu[i][j]);
                    }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Wg / Wu reused as [32 assignments][64 rows]
        U_FULL for (uint i = 0; i < 4; ++i)
            U_FULL for (uint j = 0; j < 2; ++j) {
                simdgroup_store(cg[i][j], Wg + (i * 8) * 64 + sg * 16 + j * 8, 64);
                simdgroup_store(cu[i][j], Wu + (i * 8) * 64 + sg * 16 + j * 8, 64);
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint ot = tid / 4, oc = (tid % 4) * 16;
        const int mo = ra[ot];
        if (mo >= 0)
            for (uint j = 0; j < 16; ++j) {
                const uint n = n0 + oc + j;
                if (n >= p.N) break;
                float g = Wg[ot * 64 + oc + j], u = Wu[ot * 64 + oc + j];
                if (p.fmt == 1) { g *= GG[e]; u *= UG[e]; }
                g = rbf(g); u = rbf(u);
                const float v = metal::precise::tanh(g / p.gcap) * p.gcap * (1.0f / (1.0f + metal::precise::exp(-g)))
                              * metal::precise::tanh(u / p.ucap) * p.ucap;
                act[(ulong)mo * p.N + n] = rbf(v);
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
kernel void moe_downs64(device const uint* DW [[buffer(0)]], device const uchar* DS8 [[buffer(1)]],
                        device const ushort* DS [[buffer(2)]], device const ushort* DB [[buffer(3)]],
                        device const float* DG [[buffer(4)]], device const float* act [[buffer(5)]],
                        device const int* off [[buffer(6)]], device const int* list [[buffer(7)]],
                        device const float* wts [[buffer(8)]], device float* dk [[buffer(9)]],
                        constant MoeP& p [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float Xs[32 * 32], Ws[64 * 32];
    threadgroup int ra[32];
    const uint e = tg.y, n0 = tg.x * 64;
    const int a0 = off[e], cnt = off[e + 1] - a0;
    if (uint(cnt) <= p.cut) return;
    const uint xr_ = tid / 4, xc_ = (tid % 4) * 8, wr_ = tid / 2, wc_ = (tid % 2) * 16;
    const ulong row = (ulong)e * p.N + n0 + wr_;
    const bool rok = n0 + wr_ < p.N;
    for (int c0 = 0; c0 < cnt; c0 += 32) {
        if (tid < 32) ra[tid] = c0 + int(tid) < cnt ? list[a0 + c0 + tid] : -1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 c[4][2];
        U_FULL for (uint i = 0; i < 4; ++i) U_FULL for (uint j = 0; j < 2; ++j) c[i][j] = simdgroup_float8x8(0.0f);
        const int my = ra[xr_];
        device const float* xr = act + (ulong)(my < 0 ? 0 : uint(my)) * p.K;
        for (uint k0 = 0; k0 < p.K; k0 += 32) {
            for (uint j = 0; j < 8; ++j) Xs[xr_ * 32 + xc_ + j] = my < 0 ? 0.0f : xr[k0 + xc_ + j];
            if (rok) {
                deq8(p.fmt, DW, DS8, DS, DB, row, p.K, k0 + wc_, Ws + wr_ * 32 + wc_);
                deq8(p.fmt, DW, DS8, DS, DB, row, p.K, k0 + wc_ + 8, Ws + wr_ * 32 + wc_ + 8);
            } else {
                for (uint j = 0; j < 16; ++j) Ws[wr_ * 32 + wc_ + j] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            U_FULL for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_float8x8 a[4], b[2];
                U_FULL for (uint i = 0; i < 4; ++i) simdgroup_load(a[i], Xs + (i * 8) * 32 + kk, 32);
                U_FULL for (uint j = 0; j < 2; ++j) simdgroup_load(b[j], Ws + (sg * 16 + j * 8) * 32 + kk, 32, ulong2(0, 0), true);
                U_FULL for (uint i = 0; i < 4; ++i)
                    U_FULL for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(c[i][j], a[i], b[j], c[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        U_FULL for (uint i = 0; i < 4; ++i)
            U_FULL for (uint j = 0; j < 2; ++j) simdgroup_store(c[i][j], Ws + (i * 8) * 64 + sg * 16 + j * 8, 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint ot = tid / 4, oc = (tid % 4) * 16;
        const int mo = ra[ot];
        if (mo >= 0) {
            const uint t = uint(mo) / p.topk, kx = uint(mo) % p.topk;
            const float w = wts[t * 16 + kx];
            for (uint j = 0; j < 16; ++j) {
                const uint n = n0 + oc + j;
                if (n >= p.N) break;
                float d = Ws[ot * 64 + oc + j];
                if (p.fmt == 1) d *= DG[e];
                dk[(ulong)mo * p.N + n] = rbf(d) * w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// message controller output as a product: F = hid [T, rank] x forget^T, G = hid x gain^T (f32, rank = 64),
// out = (1 - tanh(F)) * x + tanh(G) * m. Tile 32 tokens x 32 outputs, 4 SIMD groups of 16 x 16. grid (n * D/32, T/32)
kernel void ctl_outm(device const float* x [[buffer(0)]], device const float* m [[buffer(1)]],
                     device const float* hid [[buffer(2)]], device const ushort* f0 [[buffer(3)]],
                     device const ushort* f1 [[buffer(4)]], device const ushort* f2 [[buffer(5)]],
                     device const ushort* g0 [[buffer(6)]], device const ushort* g1 [[buffer(7)]],
                     device const ushort* g2 [[buffer(8)]], device float* out [[buffer(9)]],
                     constant CtlBP& p [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float Hs[32 * 32], Fs[32 * 32], Gs[32 * 32];
    const uint per = (p.D + 31) / 32, c = tg.x / per, i0 = (tg.x % per) * 32, t0 = tg.y * 32;
    device const ushort* fw = c == 0 ? f0 : c == 1 ? f1 : f2;
    device const ushort* gw = c == 0 ? g0 : c == 1 ? g1 : g2;
    const uint sm = sg / 2, sn = sg % 2, lr = tid / 4, lc = (tid % 4) * 8;
    simdgroup_float8x8 af[2][2], ag[2][2];
    U_FULL for (uint a = 0; a < 2; ++a) U_FULL for (uint b = 0; b < 2; ++b) {
        af[a][b] = simdgroup_float8x8(0.0f); ag[a][b] = simdgroup_float8x8(0.0f);
    }
    for (uint k0 = 0; k0 < p.rank; k0 += 32) {
        const uint t = t0 + lr, i = i0 + lr;
        for (uint j = 0; j < 8; ++j) {
            const uint k = k0 + lc + j;
            Hs[lr * 32 + lc + j] = (t < p.T && k < p.rank) ? hid[((ulong)c * p.T + t) * 128 + k] : 0.0f;
            Fs[lr * 32 + lc + j] = (i < p.D && k < p.rank) ? bf(fw[(ulong)i * p.rank + k]) : 0.0f;
            Gs[lr * 32 + lc + j] = (i < p.D && k < p.rank) ? bf(gw[(ulong)i * p.rank + k]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        U_FULL for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 a[2], bf_[2], bg[2];
            U_FULL for (uint q = 0; q < 2; ++q) simdgroup_load(a[q], Hs + (sm * 16 + q * 8) * 32 + kk, 32);
            U_FULL for (uint q = 0; q < 2; ++q) {
                simdgroup_load(bf_[q], Fs + (sn * 16 + q * 8) * 32 + kk, 32, ulong2(0, 0), true);
                simdgroup_load(bg[q], Gs + (sn * 16 + q * 8) * 32 + kk, 32, ulong2(0, 0), true);
            }
            U_FULL for (uint a2 = 0; a2 < 2; ++a2)
                U_FULL for (uint b2 = 0; b2 < 2; ++b2) {
                    simdgroup_multiply_accumulate(af[a2][b2], a[a2], bf_[b2], af[a2][b2]);
                    simdgroup_multiply_accumulate(ag[a2][b2], a[a2], bg[b2], ag[a2][b2]);
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    U_FULL for (uint a2 = 0; a2 < 2; ++a2)
        U_FULL for (uint b2 = 0; b2 < 2; ++b2) {
            simdgroup_store(af[a2][b2], Fs + (sm * 16 + a2 * 8) * 32 + sn * 16 + b2 * 8, 32);
            simdgroup_store(ag[a2][b2], Gs + (sm * 16 + a2 * 8) * 32 + sn * 16 + b2 * 8, 32);
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint t = t0 + lr;
    if (t < p.T) {
        device const float* xc = x + (c == 0 ? p.xo0 : c == 1 ? p.xo1 : p.xo2) + (ulong)t * p.D;
        device const float* mc = m + ((ulong)c * p.T + t) * p.D;
        for (uint j = 0; j < 8; ++j) {
            const uint i = i0 + lc + j;
            if (i >= p.D) break;
            const float f = Fs[lr * 32 + lc + j], g = Gs[lr * 32 + lc + j];
            out[((ulong)c * p.T + t) * p.D + i] = (1.0f - metal::precise::tanh(f)) * xc[i] + metal::precise::tanh(g) * mc[i];
        }
    }
}

// gate/up with 32 assignments x 64 rows but K steps of 16 and an 8x8 scratch per SIMD group for the epilogue:
// ~12 KB threadgroup memory (two threadgroups per core) instead of 20 KB.
kernel void moe_gate_ups64b(device const uint* GW [[buffer(0)]], device const uchar* GS8 [[buffer(1)]],
                            device const ushort* GS [[buffer(2)]], device const ushort* GB [[buffer(3)]],
                            device const float* GG [[buffer(4)]],
                            device const uint* UW [[buffer(5)]], device const uchar* US8 [[buffer(6)]],
                            device const ushort* US [[buffer(7)]], device const ushort* UB [[buffer(8)]],
                            device const float* UG [[buffer(9)]],
                            device const float* X [[buffer(10)]], device const int* off [[buffer(11)]],
                            device const int* list [[buffer(12)]], device float* act [[buffer(13)]],
                            constant MoeP& p [[buffer(14)]], uint2 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float Xs[32 * 16], Wg[64 * 16], Wu[64 * 16], Es[4 * 128];
    threadgroup int ra[32];
    const uint e = tg.y, n0 = tg.x * 64;
    const int a0 = off[e], cnt = off[e + 1] - a0;
    if (uint(cnt) <= p.cut) return;
    const uint xr_ = tid / 4, xc_ = (tid % 4) * 4, wr_ = tid / 2, wc_ = (tid % 2) * 8;
    const ulong row = (ulong)e * p.N + n0 + wr_;
    const bool rok = n0 + wr_ < p.N;
    threadgroup float* Eg = Es + sg * 128;
    threadgroup float* Eu = Eg + 64;
    for (int c0 = 0; c0 < cnt; c0 += 32) {
        if (tid < 32) ra[tid] = c0 + int(tid) < cnt ? list[a0 + c0 + tid] : -1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 cg[4][2], cu[4][2];
        U_FULL for (uint i = 0; i < 4; ++i) U_FULL for (uint j = 0; j < 2; ++j) {
            cg[i][j] = simdgroup_float8x8(0.0f); cu[i][j] = simdgroup_float8x8(0.0f);
        }
        const int my = ra[xr_];
        device const float* xr = X + (ulong)(my < 0 ? 0 : uint(my) / p.topk) * p.K;
        for (uint k0 = 0; k0 < p.K; k0 += 16) {
            for (uint j = 0; j < 4; ++j) Xs[xr_ * 16 + xc_ + j] = my < 0 ? 0.0f : xr[k0 + xc_ + j];
            if (rok) {
                deq8(p.fmt, GW, GS8, GS, GB, row, p.K, k0 + wc_, Wg + wr_ * 16 + wc_);
                deq8(p.fmt, UW, US8, US, UB, row, p.K, k0 + wc_, Wu + wr_ * 16 + wc_);
            } else {
                for (uint j = 0; j < 8; ++j) { Wg[wr_ * 16 + wc_ + j] = 0.0f; Wu[wr_ * 16 + wc_ + j] = 0.0f; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            U_FULL for (uint kk = 0; kk < 16; kk += 8) {
                simdgroup_float8x8 a[4], bg[2], bu[2];
                U_FULL for (uint i = 0; i < 4; ++i) simdgroup_load(a[i], Xs + (i * 8) * 16 + kk, 16);
                U_FULL for (uint j = 0; j < 2; ++j) {
                    simdgroup_load(bg[j], Wg + (sg * 16 + j * 8) * 16 + kk, 16, ulong2(0, 0), true);
                    simdgroup_load(bu[j], Wu + (sg * 16 + j * 8) * 16 + kk, 16, ulong2(0, 0), true);
                }
                U_FULL for (uint i = 0; i < 4; ++i)
                    U_FULL for (uint j = 0; j < 2; ++j) {
                        simdgroup_multiply_accumulate(cg[i][j], a[i], bg[j], cg[i][j]);
                        simdgroup_multiply_accumulate(cu[i][j], a[i], bu[j], cu[i][j]);
                    }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        U_FULL for (uint i = 0; i < 4; ++i)
            U_FULL for (uint j = 0; j < 2; ++j) {
                simdgroup_store(cg[i][j], Eg, 8);
                simdgroup_store(cu[i][j], Eu, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint q = 0; q < 2; ++q) {
                    const uint idx = lane * 2 + q, r = idx / 8, cc = idx % 8;
                    const int mo = ra[i * 8 + r];
                    const uint n = n0 + sg * 16 + j * 8 + cc;
                    if (mo >= 0 && n < p.N) {
                        float g = Eg[idx], u = Eu[idx];
                        if (p.fmt == 1) { g *= GG[e]; u *= UG[e]; }
                        g = rbf(g); u = rbf(u);
                        const float v = metal::precise::tanh(g / p.gcap) * p.gcap * (1.0f / (1.0f + metal::precise::exp(-g)))
                                      * metal::precise::tanh(u / p.ucap) * p.ucap;
                        act[(ulong)mo * p.N + n] = rbf(v);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Prefill attention with simdgroup matrices: 32 queries of one head per threadgroup (4 SIMD groups x 8 rows), Q in
// registers (16 blocks of 8 x 8 per SIMD group), keys from the bf16 ring in tiles of 16. Per lane (one query row):
// relative bias for dist < extent, causal + window mask, online softmax starting from the sink (m = sink, l = 1),
// P V for 32 of the 128 output dims.
kernel void attendm(device const float* q [[buffer(0)]], device const float* r [[buffer(1)]],
                    device const ushort* kc [[buffer(2)]], device const ushort* vc [[buffer(3)]],
                    device const ushort* relp [[buffer(4)]], device const float* sink [[buffer(5)]],
                    device float* out [[buffer(6)]], constant AttBP& p [[buffer(7)]],
                    constant uint& T [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float Ks[16 * 128], Vs[16 * 128], Ss[4 * 8 * 16], rv[32 * 16];
    const uint t0 = tg.x * 32, h = tg.y, kvh = h / (p.heads / p.kv), HQ = p.heads * 128;
    for (uint i = tid; i < 32 * 128; i += 128) {
        const uint rw = i / 128, d = i % 128;
        const float val = t0 + rw < T ? q[(ulong)(t0 + rw) * HQ + h * 128 + d] * p.scale : 0.0f;
        if (rw < 16) Ks[rw * 128 + d] = val; else Vs[(rw - 16) * 128 + d] = val;
    }
    for (uint i = tid; i < 32 * 16; i += 128) {
        const uint rw = i / 16, j = i % 16;
        rv[i] = t0 + rw < T ? r[((ulong)(t0 + rw) * p.heads + h) * 16 + j] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 qf[16];
    threadgroup const float* qsrc = sg < 2 ? Ks + sg * 8 * 128 : Vs + (sg - 2) * 8 * 128;
    U_FULL for (uint d = 0; d < 16; ++d) simdgroup_load(qf[d], qsrc + d * 8, 128);
    threadgroup float* S = Ss + sg * 8 * 16;
    const uint rr = lane / 4, c0 = (lane % 4) * 4, d0 = (lane % 4) * 32;
    const uint trow = t0 + sg * 8 + rr;
    const bool valid = trow < T;
    const uint P = p.pos0 + trow;
    const uint start = p.sliding ? (P + 1 > p.win ? P + 1 - p.win : 0) : 0;
    threadgroup const float* myr = rv + (sg * 8 + rr) * 16;
    float m = valid ? sink[(ulong)trow * p.heads + h] : 0.0f, l = 1.0f, acc[32];
    for (uint e = 0; e < 32; ++e) acc[e] = 0.0f;
    const uint Pfirst = p.pos0 + t0, Plast = p.pos0 + min(t0 + 31, T - 1);
    const uint kbeg = p.sliding ? (Pfirst + 1 > p.win ? Pfirst + 1 - p.win : 0) : 0;
    for (uint kb = kbeg; kb <= Plast; kb += 16) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 16 * 128; i += 128) {
            const uint kr = i / 128, d = i % 128, pos = kb + kr;
            const bool in = pos <= Plast;
            const ulong o = ((ulong)(pos % p.cap) * p.kv + kvh) * 128 + d;
            Ks[i] = in ? bf(kc[o]) : 0.0f;
            Vs[i] = in ? bf(vc[o]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        U_FULL for (uint j = 0; j < 2; ++j) {
            simdgroup_float8x8 c = simdgroup_float8x8(0.0f);
            U_FULL for (uint d = 0; d < 16; ++d) {
                simdgroup_float8x8 b;
                simdgroup_load(b, Ks + j * 8 * 128 + d * 8, 128, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c, qf[d], b, c);
            }
            simdgroup_store(c, S + j * 8, 16);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float vals[4], tm = -INFINITY;
        for (uint e = 0; e < 4; ++e) {
            const uint key = kb + c0 + e;
            if (valid && key <= P && key >= start) {
                float s = S[rr * 16 + c0 + e];
                const uint dist = P - key;
                if (dist < p.extent) {
                    float a = 0.0f;
                    for (uint j = 0; j < 16; ++j) a += myr[j] * bf(relp[j * p.extent + dist]);
                    s += rbf(a);
                }
                vals[e] = s;
                tm = max(tm, s);
            } else {
                vals[e] = -INFINITY;
            }
        }
        tm = max(tm, simd_shuffle_xor(tm, 1u));
        tm = max(tm, simd_shuffle_xor(tm, 2u));
        const float nm = max(m, tm);
        const float f = metal::precise::exp(m - nm);
        float ts = 0.0f;
        for (uint e = 0; e < 4; ++e) {
            const float pe = vals[e] == -INFINITY ? 0.0f : metal::precise::exp(vals[e] - nm);
            S[rr * 16 + c0 + e] = pe;
            ts += pe;
        }
        ts += simd_shuffle_xor(ts, 1u);
        ts += simd_shuffle_xor(ts, 2u);
        l = l * f + ts;
        m = nm;
        for (uint e = 0; e < 32; ++e) acc[e] *= f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint key = 0; key < 16; ++key) {
            const float pw = S[rr * 16 + key];
            threadgroup const float* vr = Vs + key * 128 + d0;
            for (uint e = 0; e < 32; ++e) acc[e] += pw * vr[e];
        }
    }
    if (valid)
        for (uint e = 0; e < 32; ++e) out[(ulong)trow * HQ + h * 128 + d0 + e] = rbf(acc[e] / l);
}

// ViT attention, one pass with P V on simdgroup matrices: 64 queries per threadgroup (8 SIMD groups x 8 rows).
// Per tile: S = Q K^T (matrices), per lane row the running max / sum and P = exp(S - max), the per-row rescale as
// O = diag(f) O (exact: off-diagonal zeros), then O += P V (matrices). A full threadgroup barrier separates the
// lanes' P writes from the matrix loads of P.
kernel void vis_attn_1pm(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                         device const float* v [[buffer(2)]], device float* out [[buffer(3)]],
                         constant VAttP& p [[buffer(4)]], device float* dbg [[buffer(5)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float KV[2 * 32 * 64], Ss[8 * 8 * 32], Dg[8 * 64];
    threadgroup float* Ks = KV;
    threadgroup float* Vs = KV + 32 * 64;
    const uint q0 = tg.x * 64, h = tg.y, HD = p.heads * 64;
    for (uint i = tid; i < 64 * 64; i += 256) {
        const uint r = i / 64, d = i % 64;
        KV[i] = q0 + r < p.N ? q[(ulong)(q0 + r) * HD + h * 64 + d] * p.scale : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 qf[8], o[8];
    U_FULL for (uint d = 0; d < 8; ++d) {
        simdgroup_load(qf[d], KV + sg * 8 * 64 + d * 8, 64);
        o[d] = simdgroup_float8x8(0.0f);
    }
    threadgroup float* S = Ss + sg * 8 * 32;
    threadgroup float* D8 = Dg + sg * 64;
    const uint rr = lane / 4, c0 = (lane % 4) * 8;
    float m = -INFINITY, l = 0.0f;
    for (uint k0 = 0; k0 < p.N; k0 += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 32 * 64; i += 256) {
            const uint r = i / 64, d = i % 64;
            const bool in = k0 + r < p.N;
            Ks[i] = in ? k[(ulong)(k0 + r) * HD + h * 64 + d] : 0.0f;
            Vs[i] = in ? v[(ulong)(k0 + r) * HD + h * 64 + d] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        U_FULL for (uint j = 0; j < 4; ++j) {
            simdgroup_float8x8 c = simdgroup_float8x8(0.0f);
            U_FULL for (uint d = 0; d < 8; ++d) {
                simdgroup_float8x8 b;
                simdgroup_load(b, Ks + j * 8 * 64 + d * 8, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c, qf[d], b, c);
            }
            simdgroup_store(c, S + j * 8, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tm = -INFINITY;
        for (uint e = 0; e < 8; ++e) if (k0 + c0 + e < p.N) tm = max(tm, S[rr * 32 + c0 + e]);
        tm = max(tm, simd_shuffle_xor(tm, 1u));
        tm = max(tm, simd_shuffle_xor(tm, 2u));
        const float nm = max(m, tm);
        const float f = m == -INFINITY ? 0.0f : metal::precise::exp(m - nm);
        float ts = 0.0f;
        for (uint e = 0; e < 8; ++e) {
            const uint ci = rr * 32 + c0 + e;
            const float pe = k0 + c0 + e < p.N ? metal::precise::exp(S[ci] - nm) : 0.0f;
            S[ci] = pe;
            ts += pe;
        }
        ts += simd_shuffle_xor(ts, 1u);
        ts += simd_shuffle_xor(ts, 2u);
        l = l * f + ts;
        m = nm;
        for (uint q2 = 0; q2 < 2; ++q2) {   // diag(f): element idx of row idx / 8 belongs to lanes 4 * row .. + 3
            const uint idx = lane * 2 + q2;
            D8[idx] = (idx / 8 == idx % 8) ? f : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 F;
        simdgroup_load(F, D8, 8);
        U_FULL for (uint d = 0; d < 8; ++d) {
            simdgroup_float8x8 t;
            simdgroup_multiply(t, F, o[d]);
            o[d] = t;
        }
        U_FULL for (uint kk = 0; kk < 4; ++kk) {
            simdgroup_float8x8 a;
            simdgroup_load(a, S + kk * 8, 32);
            U_FULL for (uint d = 0; d < 8; ++d) {
                simdgroup_float8x8 b;
                simdgroup_load(b, Vs + kk * 8 * 64 + d * 8, 64);
                simdgroup_multiply_accumulate(o[d], a, b, o[d]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* O = KV + sg * 8 * 64;               // 8 rows x 64 per SIMD group (KV holds 64 rows)
    U_FULL for (uint d = 0; d < 8; ++d) simdgroup_store(o[d], O + d * 8, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = q0 + sg * 8 + rr;
    if (p.dbg && lane % 4 == 0 && row < p.N) { dbg[(row * p.heads + h) * 2] = m; dbg[(row * p.heads + h) * 2 + 1] = l; }
    if (row < p.N)
        for (uint e = 0; e < 16; ++e) {
            const uint d = (lane % 4) * 16 + e;
            out[(ulong)row * HD + h * 64 + d] = rbf(O[rr * 64 + d] / l);
        }
}

// ---------------------------------------------------------------------------------------------- small-T dense (prefill)
// qmm8s64 runs N/64 threadgroups when T <= 64 (16-48 for these layers), each walking all of K with two barriers per
// 32-wide step: a fixed ~95 ms per prompt chunk however few its tokens. Here, like qmv8: one SIMD group per output
// row, 8 rows per threadgroup (N/8 threadgroups), weights read once and dequantized once per word; up to 32 tokens
// of x staged in threadgroup memory 128 columns at a time. Same per-term arithmetic as qmm8 (fp32 dequant, fp32
// accumulate), summation order per lane then simd_sum.
kernel void qmm8t(device const uint* W [[buffer(0)]], device const ushort* S [[buffer(1)]],
                  device const ushort* B [[buffer(2)]], device const float* x [[buffer(3)]],
                  device float* y [[buffer(4)]], constant QmmP& p [[buffer(5)]],
                  uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float xs[32 * 128];
    const uint n = tg * 8 + sg, nt = min(p.T, 32u);
    const uint words = p.K / 4, groups = p.K / 64;
    device const uint* w = W + (ulong)min(n, p.N - 1) * words;
    device const ushort* s = S + (ulong)min(n, p.N - 1) * groups;
    device const ushort* b = B + (ulong)min(n, p.N - 1) * groups;
    float acc[32];
    for (uint j = 0; j < 32; ++j) acc[j] = 0.0f;
    for (uint k0 = 0; k0 < p.K; k0 += 128) {
        for (uint i = tid; i < nt * 32; i += 256) {          // nt rows x 32 float4
            const uint r = i / 32, c = (i % 32) * 4;
            *(threadgroup float4*)(xs + r * 128 + c) = *(device const float4*)(x + (ulong)r * p.ldx + k0 + c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint i = k0 / 4 + lane;                        // one word (4 weights) per lane per step
        const uint q = w[i];
        const float sc = bf(s[i / 16]), bi = bf(b[i / 16]);
        const float w0 = sc * float(q & 0xff) + bi, w1 = sc * float((q >> 8) & 0xff) + bi;
        const float w2 = sc * float((q >> 16) & 0xff) + bi, w3 = sc * float(q >> 24) + bi;
        threadgroup const float* xr = xs + lane * 4;
        for (uint j = 0; j < 32; ++j) {
            if (j >= nt) break;
            const float4 v = *(threadgroup const float4*)(xr + j * 128);
            acc[j] += w0 * v.x + w1 * v.y + w2 * v.z + w3 * v.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (n >= p.N) return;
    for (uint j = 0; j < 32; ++j) {
        if (j >= nt) break;
        float a = simd_sum(acc[j]);
        if (lane == 0) { a *= p.mul; y[(ulong)j * p.ldy + n] = p.round_out ? rbf(a) : a; }
    }
}

// ---------------------------------------------------------------------------------------------- small-T dense, split K
// --uji-qmm on layer 0 (28.5 MB of 8-bit weights per visit): qmv8 137 GB/s at T=1; qmm8s64 a flat ~1.8 ms per visit
// for any T <= 64 (N/64 threadgroups walk all of K: too little parallelism, and 64 rows of work for 16 tokens).
// qmm8sk: 16-row x 64-column tiles with simdgroup matrices (same per-step arithmetic as qmm8s64: fp32 dequant into
// threadgroup memory, fp32 multiply-accumulate) and K split into p.S parts (grid N/64 x T/16 x S); each part writes a
// partial tile, qmm_red sums the S parts in order and applies mul / rounding.
struct QmmKP { uint N; uint K; uint T; uint ldx; uint S; uint kpart; };
kernel void qmm8sk(device const uint* W [[buffer(0)]], device const ushort* Sc [[buffer(1)]],
                   device const ushort* B [[buffer(2)]], device const float* X [[buffer(3)]],
                   device float* P [[buffer(4)]], constant QmmKP& p [[buffer(5)]],
                   uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float Xs[16 * 32];
    threadgroup float Ws[64 * 32];
    const uint n0 = tg.x * 64, t0 = tg.y * 16, kb = tg.z * p.kpart, ke = kb + p.kpart;
    const uint lr = tid / 2, lc = (tid % 2) * 16;            // weight tile: row lr, 16 columns from lc
    const uint xr = tid / 8, xc = (tid % 8) * 4;             // x tile: row xr, 4 columns from xc
    simdgroup_float8x8 acc[2][2];
    U_FULL for (uint i = 0; i < 2; ++i) U_FULL for (uint j = 0; j < 2; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
    const uint words = p.K / 4, groups = p.K / 64;
    for (uint k0 = kb; k0 < ke; k0 += 32) {
        const uint t = t0 + xr, n = n0 + lr;
        *(threadgroup float4*)(Xs + xr * 32 + xc) = t < p.T ? *(device const float4*)(X + (ulong)t * p.ldx + k0 + xc)
                                                            : float4(0.0f);
        if (n < p.N) {
            const uint g = (k0 + lc) / 64;
            const float sc = bf(Sc[(ulong)n * groups + g]), bi = bf(B[(ulong)n * groups + g]);
            device const uint* wr = W + (ulong)n * words + (k0 + lc) / 4;
            for (uint h = 0; h < 4; ++h) {
                const uint q = wr[h];
                for (uint j = 0; j < 4; ++j) Ws[lr * 32 + lc + h * 4 + j] = sc * float((q >> (8 * j)) & 0xff) + bi;
            }
        } else {
            for (uint j = 0; j < 16; ++j) Ws[lr * 32 + lc + j] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        U_FULL for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 a[2], b[2];
            U_FULL for (uint i = 0; i < 2; ++i) simdgroup_load(a[i], Xs + (i * 8) * 32 + kk, 32);
            U_FULL for (uint j = 0; j < 2; ++j) simdgroup_load(b[j], Ws + (sg * 16 + j * 8) * 32 + kk, 32, ulong2(0, 0), true);
            U_FULL for (uint i = 0; i < 2; ++i)
                U_FULL for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* Cs = Ws;                              // [16][64], reuses Ws
    U_FULL for (uint i = 0; i < 2; ++i)
        U_FULL for (uint j = 0; j < 2; ++j) simdgroup_store(acc[i][j], Cs + (i * 8) * 64 + sg * 16 + j * 8, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint cr = tid / 8, cc = (tid % 8) * 8, t = t0 + cr;  // 16 rows x 8 threads x 8 columns
    if (t < p.T)
        for (uint j = 0; j < 8; ++j) {
            const uint n = n0 + cc + j;
            if (n < p.N) P[((ulong)tg.z * p.T + t) * p.N + n] = Cs[cr * 64 + cc + j];
        }
}
struct QmmRedP { uint N; uint T; uint S; uint ldy; uint round_out; float mul; };
kernel void qmm_red(device const float* P [[buffer(0)]], device float* y [[buffer(1)]],
                    constant QmmRedP& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.T * p.N) return;
    const uint t = i / p.N, n = i % p.N;
    float a = 0.0f;
    for (uint s = 0; s < p.S; ++s) a += P[((ulong)s * p.T + t) * p.N + n];
    a *= p.mul;
    y[(ulong)t * p.ldy + n] = p.round_out ? rbf(a) : a;
}

// ---------------------------------------------------------------------------------------------- decode MoE, 2 rows per SIMD group
// --uji-moe: the expert matvecs run at ~60 GB/s of expert weights (decode reads 8 x 4.48 MB per visit). Per 4-byte word
// a lane loads 32 bytes of x; here one SIMD group handles two output rows of the same expert, so every x load feeds
// two rows (gate/up: four weight rows). Per-row arithmetic written as in dot_expert_gu / dot_expert2.
kernel void moe_gate_up4(device const uint* GW [[buffer(0)]], device const uchar* GS8 [[buffer(1)]],
                         device const ushort* GS [[buffer(2)]], device const ushort* GB [[buffer(3)]],
                         device const float* GG [[buffer(4)]],
                         device const uint* UW [[buffer(5)]], device const uchar* US8 [[buffer(6)]],
                         device const ushort* US [[buffer(7)]], device const ushort* UB [[buffer(8)]],
                         device const float* UG [[buffer(9)]],
                         device const float* x [[buffer(10)]], device const int* idx [[buffer(11)]],
                         device float* act [[buffer(12)]], constant MoeP& p [[buffer(13)]],
                         uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint half_n = p.N / 2, r = tg * 8 + sg;
    if (r >= half_n * p.topk) return;
    const uint k = r / half_n, n0 = (r % half_n) * 2;
    const uint e = uint(idx[k]);
    const uint words = p.K / 8;
    const ulong row0 = (ulong)e * p.N + n0;
    device const uint* gw0 = GW + row0 * words; device const uint* gw1 = gw0 + words;
    device const uint* uw0 = UW + row0 * words; device const uint* uw1 = uw0 + words;
    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    if (p.fmt == 1) {
        device const uchar* gs0 = GS8 + row0 * (p.K / 16); device const uchar* gs1 = gs0 + p.K / 16;
        device const uchar* us0 = US8 + row0 * (p.K / 16); device const uchar* us1 = us0 + p.K / 16;
        for (uint i = lane; i < words; i += 32) {
            const float4 x0 = *(device const float4*)(x + i * 8), x1 = *(device const float4*)(x + i * 8 + 4);
            const uint a = gw0[i], b = uw0[i], c = gw1[i], d = uw1[i];
#define FP4DOT(q) (fp4s(q) * x0.x + fp4s(q >> 4) * x0.y + fp4s(q >> 8) * x0.z + fp4s(q >> 12) * x0.w \
                 + fp4s(q >> 16) * x1.x + fp4s(q >> 20) * x1.y + fp4s(q >> 24) * x1.z + fp4s(q >> 28) * x1.w)
            const float pa = FP4DOT(a), pb = FP4DOT(b), pc = FP4DOT(c), pd = FP4DOT(d);
            g0 += e4m3(gs0[i / 2]) * 16384.0f * pa;
            u0 += e4m3(us0[i / 2]) * 16384.0f * pb;
            g1 += e4m3(gs1[i / 2]) * 16384.0f * pc;
            u1 += e4m3(us1[i / 2]) * 16384.0f * pd;
        }
    } else {
        device const ushort* gs0 = GS + row0 * (p.K / 64); device const ushort* gb0 = GB + row0 * (p.K / 64);
        device const ushort* us0 = US + row0 * (p.K / 64); device const ushort* ub0 = UB + row0 * (p.K / 64);
        device const ushort* gs1 = gs0 + p.K / 64; device const ushort* gb1 = gb0 + p.K / 64;
        device const ushort* us1 = us0 + p.K / 64; device const ushort* ub1 = ub0 + p.K / 64;
        for (uint i = lane; i < words; i += 32) {
            const float4 x0 = *(device const float4*)(x + i * 8), x1 = *(device const float4*)(x + i * 8 + 4);
            const float xs[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            const uint a = gw0[i], b = uw0[i], c = gw1[i], d = uw1[i];
            const float as0 = bf(gs0[i / 8]), ab0 = bf(gb0[i / 8]), bs0 = bf(us0[i / 8]), bb0 = bf(ub0[i / 8]);
            const float cs1 = bf(gs1[i / 8]), cb1 = bf(gb1[i / 8]), ds1 = bf(us1[i / 8]), db1 = bf(ub1[i / 8]);
            for (uint j = 0; j < 8; ++j) {
                g0 += (as0 * float((a >> (4 * j)) & 0xf) + ab0) * xs[j];
                u0 += (bs0 * float((b >> (4 * j)) & 0xf) + bb0) * xs[j];
                g1 += (cs1 * float((c >> (4 * j)) & 0xf) + cb1) * xs[j];
                u1 += (ds1 * float((d >> (4 * j)) & 0xf) + db1) * xs[j];
            }
        }
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0); g1 = simd_sum(g1); u1 = simd_sum(u1);
    if (lane == 0) {
        if (p.fmt == 1) { g0 *= GG[e]; u0 *= UG[e]; g1 *= GG[e]; u1 *= UG[e]; }
        g0 = rbf(g0); u0 = rbf(u0); g1 = rbf(g1); u1 = rbf(u1);
        act[k * p.N + n0] = rbf(metal::precise::tanh(g0 / p.gcap) * p.gcap * (1.0f / (1.0f + metal::precise::exp(-g0)))
                                * metal::precise::tanh(u0 / p.ucap) * p.ucap);
        act[k * p.N + n0 + 1] = rbf(metal::precise::tanh(g1 / p.gcap) * p.gcap * (1.0f / (1.0f + metal::precise::exp(-g1)))
                                    * metal::precise::tanh(u1 / p.ucap) * p.ucap);
    }
}
kernel void moe_down3(device const uint* DW [[buffer(0)]], device const uchar* DS8 [[buffer(1)]],
                      device const ushort* DS [[buffer(2)]], device const ushort* DB [[buffer(3)]],
                      device const float* DG [[buffer(4)]], device const float* act [[buffer(5)]],
                      device const int* idx [[buffer(6)]], device const float* wts [[buffer(7)]],
                      device float* y [[buffer(8)]], constant MoeP& p [[buffer(9)]],
                      uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const uint n0 = (tg * 8 + sg) * 2;
    if (n0 >= p.N) return;
    const uint words = p.K / 8;
    float sum0 = 0.0f, sum1 = 0.0f;
    for (uint k = 0; k < p.topk; ++k) {
        const uint e = uint(idx[k]);
        const ulong row0 = (ulong)e * p.N + n0;
        device const uint* w0 = DW + row0 * words; device const uint* w1 = w0 + words;
        device const float* xk = act + k * p.K;
        float a0 = 0.0f, a1 = 0.0f;
        if (p.fmt == 1) {
            device const uchar* s0 = DS8 + row0 * (p.K / 16); device const uchar* s1 = s0 + p.K / 16;
            for (uint i = lane; i < words; i += 32) {
                const float4 x0 = *(device const float4*)(xk + i * 8), x1 = *(device const float4*)(xk + i * 8 + 4);
                const uint q0 = w0[i], q1 = w1[i];
                a0 += e4m3(s0[i / 2]) * 16384.0f * FP4DOT(q0);
                a1 += e4m3(s1[i / 2]) * 16384.0f * FP4DOT(q1);
            }
        } else {
            device const ushort* s0 = DS + row0 * (p.K / 64); device const ushort* b0 = DB + row0 * (p.K / 64);
            device const ushort* s1 = s0 + p.K / 64; device const ushort* b1 = b0 + p.K / 64;
            for (uint i = lane; i < words; i += 32) {
                const float4 x0 = *(device const float4*)(xk + i * 8), x1 = *(device const float4*)(xk + i * 8 + 4);
                const uint q0 = w0[i], q1 = w1[i];
                const float c0 = bf(s0[i / 8]), d0 = bf(b0[i / 8]), c1 = bf(s1[i / 8]), d1 = bf(b1[i / 8]);
                a0 += (c0 * float(q0 & 0xf) + d0) * x0.x + (c0 * float((q0 >> 4) & 0xf) + d0) * x0.y
                    + (c0 * float((q0 >> 8) & 0xf) + d0) * x0.z + (c0 * float((q0 >> 12) & 0xf) + d0) * x0.w
                    + (c0 * float((q0 >> 16) & 0xf) + d0) * x1.x + (c0 * float((q0 >> 20) & 0xf) + d0) * x1.y
                    + (c0 * float((q0 >> 24) & 0xf) + d0) * x1.z + (c0 * float(q0 >> 28) + d0) * x1.w;
                a1 += (c1 * float(q1 & 0xf) + d1) * x0.x + (c1 * float((q1 >> 4) & 0xf) + d1) * x0.y
                    + (c1 * float((q1 >> 8) & 0xf) + d1) * x0.z + (c1 * float((q1 >> 12) & 0xf) + d1) * x0.w
                    + (c1 * float((q1 >> 16) & 0xf) + d1) * x1.x + (c1 * float((q1 >> 20) & 0xf) + d1) * x1.y
                    + (c1 * float((q1 >> 24) & 0xf) + d1) * x1.z + (c1 * float(q1 >> 28) + d1) * x1.w;
            }
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1);
        if (p.fmt == 1) { a0 *= DG[e]; a1 *= DG[e]; }
        sum0 += rbf(a0) * wts[k];
        sum1 += rbf(a1) * wts[k];
    }
    if (lane == 0) { y[n0] = rbf(sum0); if (n0 + 1 < p.N) y[n0 + 1] = rbf(sum1); }
}
#undef FP4DOT

// ---------------------------------------------------------------------------------------------- attention residual, 1024 threads
// Decode GPU time (prof --waktu-decode): ares1 3.65 of 37.5 ms per token, one 256-thread threadgroup doing ~74 KB
// of reads with 40 reductions: latency. Same computation with 1024 threads (32 SIMD groups).
kernel void ares2(device const float* states [[buffer(0)]], device const float* query [[buffer(1)]],
                  device float* out [[buffer(2)]], constant ResP& p [[buffer(3)]],
                  uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[40][32];
    threadgroup float inv[8], wq[8][4];
    float ss[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float d[8][4];
    for (uint r = 0; r < 8; ++r) for (uint q = 0; q < 4; ++q) d[r][q] = 0.0f;
    for (uint i = t; i < p.D; i += 1024) {
        float qv[4];
        for (uint q = 0; q < 4; ++q) qv[q] = q < p.Q ? query[q * p.D + i] : 0.0f;
        for (uint r = 0; r < 8; ++r) {
            if (r >= p.R) break;
            const float v = states[r * p.D + i];
            ss[r] += v * v;
            for (uint q = 0; q < 4; ++q) d[r][q] += v * qv[q];
        }
    }
    for (uint r = 0; r < 8; ++r) {
        if (r >= p.R) break;
        const float a = simd_sum(ss[r]);
        if (lane == 0) part[r][sg] = a;
        for (uint q = 0; q < 4; ++q) {
            if (q >= p.Q) break;
            const float b = simd_sum(d[r][q]);
            if (lane == 0) part[8 + r * 4 + q][sg] = b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < p.R) {
        float tot = 0.0f;
        for (uint i = 0; i < 32; ++i) tot += part[t][i];
        inv[t] = p.norm ? metal::precise::rsqrt(tot / float(p.D) + 1e-6f) : 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < p.Q) {
        const float scale = metal::precise::rsqrt(float(p.D));
        float sc[8], m = -INFINITY;
        for (uint r = 0; r < p.R; ++r) {
            float tot = 0.0f;
            for (uint i = 0; i < 32; ++i) tot += part[8 + r * 4 + t][i];
            sc[r] = tot * inv[r] * scale;
            m = max(m, sc[r]);
        }
        float z = 0.0f;
        for (uint r = 0; r < p.R; ++r) { sc[r] = metal::precise::exp(sc[r] - m); z += sc[r]; }
        for (uint r = 0; r < p.R; ++r) wq[r][t] = sc[r] / z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint q = 0; q < p.Q; ++q)
        for (uint i = t; i < p.D; i += 1024) {
            float acc = 0.0f;
            for (uint r = 0; r < p.R; ++r) acc += wq[r][q] * (states[r * p.D + i] * inv[r]);
            out[q * p.D + i] = acc;
        }
}

// ---------------------------------------------------------------------------------------------- prefill MoE, 32x32 per SIMD group
// Prefill 512 tokens: MoE 1.64 of 2.67 s at ~2 TFLOP/s (--uji-moe: compute-bound from T = 128). moe_gate_ups64b /
// moe_downs64 give each SIMD group 32 x 16 outputs: per 8-wide K step 6 fragment loads for 8 products. Here each
// SIMD group owns 32 x 32 (4 x 4 fragments): 8 loads for 16 products. NVFP4 weights are staged as half: fp4 (2
// significant bits) x e4m3 (4 bits) needs at most 6 bits and stays within 2^-10 .. 2688, so the dequantized value is
// exact in half and the result is bit-identical to the float-staged kernels (same K order in steps of 8). Only for
// fmt == 1 (NVFP4); affine layers keep the old kernels.
inline void deq8h(device const uint* Wt, device const uchar* S8, ulong row, uint K, uint k, threadgroup half* dst) {
    const uint q = Wt[row * (K / 8) + k / 8];
    const float sc = e4m3(S8[row * (K / 16) + k / 16]) * 16384.0f;
    for (uint j = 0; j < 8; ++j) dst[j] = half(fp4s(q >> (4 * j)) * sc);
}
#define HLOAD_T(dstf, src, ld)                                                   \
    {                                                                            \
        simdgroup_half8x8 h_;                                                    \
        simdgroup_load(h_, src, ld, ulong2(0, 0), true);                         \
        dstf.thread_elements()[0] = float(h_.thread_elements()[0]);              \
        dstf.thread_elements()[1] = float(h_.thread_elements()[1]);              \
    }

// gate/up: 64 threads (2 SIMD groups), tile 32 assignments x 64 rows, K steps of 32. grid (N/64, E).
kernel void moe_gate_uph(device const uint* GW [[buffer(0)]], device const uchar* GS8 [[buffer(1)]],
                         device const ushort* GS [[buffer(2)]], device const ushort* GB [[buffer(3)]],
                         device const float* GG [[buffer(4)]],
                         device const uint* UW [[buffer(5)]], device const uchar* US8 [[buffer(6)]],
                         device const ushort* US [[buffer(7)]], device const ushort* UB [[buffer(8)]],
                         device const float* UG [[buffer(9)]],
                         device const float* X [[buffer(10)]], device const int* off [[buffer(11)]],
                         device const int* list [[buffer(12)]], device float* act [[buffer(13)]],
                         constant MoeP& p [[buffer(14)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float Xs[32 * 32], Es[2 * 128];
    threadgroup half Wg[64 * 32], Wu[64 * 32];
    threadgroup int ra[32];
    const uint e = tg.y, n0 = tg.x * 64;
    const int a0 = off[e], cnt = off[e + 1] - a0;
    if (uint(cnt) <= p.cut) return;
    const uint xr_ = tid / 2, xc_ = (tid % 2) * 16;          // x tile: row, 16 columns
    const ulong row = (ulong)e * p.N + n0 + tid;              // weight tile: one row per thread, 32 columns
    const bool rok = n0 + tid < p.N;
    threadgroup float* Eg = Es + sg * 128;
    threadgroup float* Eu = Eg + 64;
    for (int c0 = 0; c0 < cnt; c0 += 32) {
        if (tid < 32) ra[tid] = c0 + int(tid) < cnt ? list[a0 + c0 + tid] : -1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 cg[4][4], cu[4][4];
        U_FULL for (uint i = 0; i < 4; ++i) U_FULL for (uint j = 0; j < 4; ++j) {
            cg[i][j] = simdgroup_float8x8(0.0f); cu[i][j] = simdgroup_float8x8(0.0f);
        }
        const int my = ra[xr_];
        device const float* xr = X + (ulong)(my < 0 ? 0 : uint(my) / p.topk) * p.K;
        for (uint k0 = 0; k0 < p.K; k0 += 32) {
            for (uint j = 0; j < 16; ++j) Xs[xr_ * 32 + xc_ + j] = my < 0 ? 0.0f : xr[k0 + xc_ + j];
            if (rok) {
                for (uint h = 0; h < 4; ++h) {
                    deq8h(GW, GS8, row, p.K, k0 + h * 8, Wg + tid * 32 + h * 8);
                    deq8h(UW, US8, row, p.K, k0 + h * 8, Wu + tid * 32 + h * 8);
                }
            } else {
                for (uint j = 0; j < 32; ++j) { Wg[tid * 32 + j] = 0.0h; Wu[tid * 32 + j] = 0.0h; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            U_FULL for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_float8x8 a[4];
                U_FULL for (uint i = 0; i < 4; ++i) simdgroup_load(a[i], Xs + (i * 8) * 32 + kk, 32);
                U_FULL for (uint j = 0; j < 4; ++j) {
                    simdgroup_float8x8 bg, bu;
                    HLOAD_T(bg, Wg + (sg * 32 + j * 8) * 32 + kk, 32);
                    HLOAD_T(bu, Wu + (sg * 32 + j * 8) * 32 + kk, 32);
                    U_FULL for (uint i = 0; i < 4; ++i) {
                        simdgroup_multiply_accumulate(cg[i][j], a[i], bg, cg[i][j]);
                        simdgroup_multiply_accumulate(cu[i][j], a[i], bu, cu[i][j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        U_FULL for (uint i = 0; i < 4; ++i)
            U_FULL for (uint j = 0; j < 4; ++j) {
                simdgroup_store(cg[i][j], Eg, 8);
                simdgroup_store(cu[i][j], Eu, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint q = 0; q < 2; ++q) {
                    const uint idx = lane * 2 + q, r = idx / 8, cc = idx % 8;
                    const int mo = ra[i * 8 + r];
                    const uint n = n0 + sg * 32 + j * 8 + cc;
                    if (mo >= 0 && n < p.N) {
                        float g = Eg[idx] * GG[e], u = Eu[idx] * UG[e];
                        g = rbf(g); u = rbf(u);
                        const float v = metal::precise::tanh(g / p.gcap) * p.gcap * (1.0f / (1.0f + metal::precise::exp(-g)))
                                      * metal::precise::tanh(u / p.ucap) * p.ucap;
                        act[(ulong)mo * p.N + n] = rbf(v);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// down: 128 threads (4 SIMD groups), tile 32 assignments x 128 outputs, K steps of 32. grid (N/128, E).
kernel void moe_downh(device const uint* DW [[buffer(0)]], device const uchar* DS8 [[buffer(1)]],
                      device const ushort* DS [[buffer(2)]], device const ushort* DB [[buffer(3)]],
                      device const float* DG [[buffer(4)]], device const float* act [[buffer(5)]],
                      device const int* off [[buffer(6)]], device const int* list [[buffer(7)]],
                      device const float* wts [[buffer(8)]], device float* dk [[buffer(9)]],
                      constant MoeP& p [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float Xs[32 * 32], Es[4 * 64];
    threadgroup half Ws[128 * 32];
    threadgroup int ra[32];
    const uint e = tg.y, n0 = tg.x * 128;
    const int a0 = off[e], cnt = off[e + 1] - a0;
    if (uint(cnt) <= p.cut) return;
    const uint xr_ = tid / 4, xc_ = (tid % 4) * 8;
    const ulong row = (ulong)e * p.N + n0 + tid;
    const bool rok = n0 + tid < p.N;
    threadgroup float* Ec = Es + sg * 64;
    for (int c0 = 0; c0 < cnt; c0 += 32) {
        if (tid < 32) ra[tid] = c0 + int(tid) < cnt ? list[a0 + c0 + tid] : -1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 c[4][4];
        U_FULL for (uint i = 0; i < 4; ++i) U_FULL for (uint j = 0; j < 4; ++j) c[i][j] = simdgroup_float8x8(0.0f);
        const int my = ra[xr_];
        device const float* xr = act + (ulong)(my < 0 ? 0 : uint(my)) * p.K;
        for (uint k0 = 0; k0 < p.K; k0 += 32) {
            for (uint j = 0; j < 8; ++j) Xs[xr_ * 32 + xc_ + j] = my < 0 ? 0.0f : xr[k0 + xc_ + j];
            if (rok) {
                for (uint h = 0; h < 4; ++h) deq8h(DW, DS8, row, p.K, k0 + h * 8, Ws + tid * 32 + h * 8);
            } else {
                for (uint j = 0; j < 32; ++j) Ws[tid * 32 + j] = 0.0h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            U_FULL for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_float8x8 a[4];
                U_FULL for (uint i = 0; i < 4; ++i) simdgroup_load(a[i], Xs + (i * 8) * 32 + kk, 32);
                U_FULL for (uint j = 0; j < 4; ++j) {
                    simdgroup_float8x8 b;
                    HLOAD_T(b, Ws + (sg * 32 + j * 8) * 32 + kk, 32);
                    U_FULL for (uint i = 0; i < 4; ++i) simdgroup_multiply_accumulate(c[i][j], a[i], b, c[i][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        U_FULL for (uint i = 0; i < 4; ++i)
            U_FULL for (uint j = 0; j < 4; ++j) {
                simdgroup_store(c[i][j], Ec, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint q = 0; q < 2; ++q) {
                    const uint idx = lane * 2 + q, r = idx / 8, cc = idx % 8;
                    const int mo = ra[i * 8 + r];
                    const uint n = n0 + sg * 32 + j * 8 + cc;
                    if (mo >= 0 && n < p.N) {
                        const uint t = uint(mo) / p.topk, kx = uint(mo) % p.topk;
                        dk[(ulong)mo * p.N + n] = rbf(Ec[idx] * DG[e]) * wts[t * 16 + kx];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#undef HLOAD_T
