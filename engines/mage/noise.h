// bihaba-mage — initial noise of Mage-Flow, identical to the official pipeline (mage_flow/models/modules/mage_latent.py
// encode_noise): Gaussian-Shading watermark. Created by Boy Barley (Bihaba — Team Pasai Aceh)
//
//   msg[256]  = bits of SHA-256("MageFlow:<counter>"), least significant bit of each byte first
//   pad, pos  = numpy.random.default_rng(key): integers(0, 2, n) then integers(0, 256, n)
//               (SeedSequence -> PCG64 XSL-RR; bounded 32-bit Lemire draws from buffered 32-bit halves)
//   u         = torch.rand(n, float64, Generator(cpu).manual_seed(seed & 0x7FFFFFFF))
//               (mt19937; random64 = (first << 32) | second; low 53 bits * 2^-53)
//   z         = ndtri(clamp((msg[pos] ^ pad + u) / 2, 1e-6, 1 - 1e-6)), shape [C][H][W], then bf16
// Portable C++ (no Metal): the engine and the Linux test use the same code.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace mage {

// ---------------------------------------------------------------- numpy SeedSequence + PCG64
struct SeedSeq {
    static constexpr uint32_t INIT_A = 0x43b0d7e5u, MULT_A = 0x931e8875u, INIT_B = 0x8b51f9ddu, MULT_B = 0x58f38dedu,
                              MIX_L = 0xca01f9ddu, MIX_R = 0x4973f715u;
    uint32_t pool[4];
    explicit SeedSeq(const std::vector<uint32_t>& ent) {
        uint32_t hc = INIT_A;
        auto hashmix = [&](uint32_t v) { v ^= hc; hc *= MULT_A; v *= hc; v ^= v >> 16; return v; };
        auto mix = [](uint32_t x, uint32_t y) { uint32_t r = MIX_L * x - MIX_R * y; r ^= r >> 16; return r; };
        for (int i = 0; i < 4; ++i) pool[i] = hashmix(i < int(ent.size()) ? ent[i] : 0u);
        for (int s = 0; s < 4; ++s)
            for (int d = 0; d < 4; ++d)
                if (s != d) pool[d] = mix(pool[d], hashmix(pool[s]));
        for (size_t s = 4; s < ent.size(); ++s)
            for (int d = 0; d < 4; ++d) pool[d] = mix(pool[d], hashmix(ent[s]));
    }
    std::vector<uint32_t> state32(size_t n) const {
        std::vector<uint32_t> o(n);
        uint32_t hc = INIT_B;
        for (size_t i = 0; i < n; ++i) {
            uint32_t v = pool[i % 4];
            v ^= hc; hc *= MULT_B; v *= hc; v ^= v >> 16;
            o[i] = v;
        }
        return o;
    }
};

struct Pcg64 {
    unsigned __int128 state = 0, inc = 0;
    bool has32 = false; uint32_t buf32 = 0;
    static unsigned __int128 mult() {
        return (unsigned __int128)(0x2360ED051FC65DA4ULL) << 64 | 0x4385DF649FCCF645ULL;
    }
    void step() { state = state * mult() + inc; }
    explicit Pcg64(const SeedSeq& ss) {
        const std::vector<uint32_t> s = ss.state32(8);
        uint64_t v[4];
        for (int i = 0; i < 4; ++i) v[i] = uint64_t(s[2 * i]) | uint64_t(s[2 * i + 1]) << 32;
        const unsigned __int128 initstate = (unsigned __int128)v[0] << 64 | v[1];
        const unsigned __int128 initseq = (unsigned __int128)v[2] << 64 | v[3];
        state = 0; inc = (initseq << 1) | 1;
        step(); state += initstate; step();
    }
    uint64_t next64() {
        step();
        const uint64_t x = uint64_t(state >> 64) ^ uint64_t(state);
        const unsigned rot = unsigned(state >> 122);
        return (x >> rot) | (x << ((64 - rot) & 63));
    }
    uint32_t next32() {
        if (has32) { has32 = false; return buf32; }
        const uint64_t n = next64();
        has32 = true; buf32 = uint32_t(n >> 32);
        return uint32_t(n);
    }
    // numpy integers(0, rng + 1) for rng < 2^32 - 1: buffered bounded Lemire on 32-bit draws
    uint32_t bounded(uint32_t rng) {
        const uint32_t excl = rng + 1;
        uint64_t m = uint64_t(next32()) * excl;
        uint32_t left = uint32_t(m);
        if (left < excl) {
            const uint32_t thr = (0xFFFFFFFFu - rng) % excl;
            while (left < thr) { m = uint64_t(next32()) * excl; left = uint32_t(m); }
        }
        return uint32_t(m >> 32);
    }
};

// ---------------------------------------------------------------- inverse normal CDF (double)
// Acklam's rational approximation, then two Halley steps with erfc: accurate to a few ulp, far below the bf16
// rounding the noise goes through.
inline double ndtri_lower(double p);
// p > 0.5 is solved as -ndtri(1 - p): 1 - p is exact there (Sterbenz), and the Newton residual in the lower tail keeps
// full relative precision (in the upper tail Phi(x) - p cancels and loses ~1e-11 of x)
inline double ndtri(double p) { return p > 0.5 ? -ndtri_lower(1.0 - p) : ndtri_lower(p); }
inline double ndtri_lower(double p) {
    static const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
                               1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00};
    static const double b[] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                               6.680131188771972e+01, -1.328068155288572e+01};
    static const double c[] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                               -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00};
    static const double d[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00};
    double x;
    if (p < 0.02425) {
        const double q = std::sqrt(-2 * std::log(p));
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
    } else if (p > 1 - 0.02425) {
        const double q = std::sqrt(-2 * std::log(1 - p));
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
    } else {
        const double q = p - 0.5, r = q * q;
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
    }
    for (int i = 0; i < 2; ++i) {                      // Halley on f(x) = Phi(x) - p
        const double e = 0.5 * std::erfc(-x / std::sqrt(2.0)) - p;
        const double u = e * std::sqrt(2 * M_PI) * std::exp(x * x / 2);
        x = x - u / (1 + x * u / 2);
    }
    return x;
}

inline float bf16_round(float v) {
    uint32_t u; std::memcpy(&u, &v, 4);
    u += 0x7FFFu + ((u >> 16) & 1u); u &= 0xFFFF0000u;
    std::memcpy(&v, &u, 4);
    return v;
}

// double -> bf16 with ONE correct rounding (as torch's float64 -> bfloat16 copy). Rounding through float32 first is
// wrong when float32 lands exactly on a bf16 midpoint (about 1 value in 65536): the intermediate is rounded to odd
// (truncate, then set the last bit if inexact), which makes the second rounding exact.
inline float bf16_from_double(double z) {
    float t = float(z);
    if (std::fabs(double(t)) > std::fabs(z)) t = std::nextafter(t, 0.0f);      // truncate toward zero
    if (double(t) != z) { uint32_t u; std::memcpy(&u, &t, 4); u |= 1u; std::memcpy(&t, &u, 4); }
    return bf16_round(t);
}

// key as resolve_gs_key normalizes it: a non-negative integer of any size, as little-endian 32-bit words
inline std::vector<uint32_t> key_words_from_u64(uint64_t k) {
    std::vector<uint32_t> w;
    while (k) { w.push_back(uint32_t(k)); k >>= 32; }
    if (w.empty()) w.push_back(0);
    return w;
}
inline std::vector<uint32_t> key_words_from_be_bytes(const uint8_t* b, size_t n) {   // int.from_bytes(b, "big")
    std::vector<uint32_t> w;
    for (size_t i = n; i >= 4; i -= 4) w.push_back(uint32_t(b[i - 4]) << 24 | uint32_t(b[i - 3]) << 16 | uint32_t(b[i - 2]) << 8 | b[i - 1]);
    while (w.size() > 1 && w.back() == 0) w.pop_back();
    return w;
}

// msg: 256 bits from SHA-256("MageFlow:<i>") (sha: a callable sha(const std::string&, uint8_t out[32]))
template <class Sha>
std::vector<uint8_t> message_bits(Sha sha, const std::string& awalan = "MageFlow:") {
    std::vector<uint8_t> out;
    for (int counter = 0; out.size() < 256; ++counter) {
        uint8_t d[32];
        sha(awalan + std::to_string(counter), d);
        for (int i = 0; i < 32; ++i)
            for (int k = 0; k < 8; ++k) out.push_back((d[i] >> k) & 1);
    }
    out.resize(256);
    return out;
}

// initial latent tokens [H*W][C] (bf16 values as float), from z[C][H][W]
struct RawNoise { size_t i; double arg, z; };
template <class Sha>
std::vector<float> encode_noise(int C, int H, int W, const std::vector<uint32_t>& key, uint32_t seed, Sha sha,
                                std::vector<RawNoise>* dbg_raw = nullptr, const std::string& awalan = "MageFlow:") {
    const size_t n = size_t(C) * H * W;
    const std::vector<uint8_t> msg = message_bits(sha, awalan);
    Pcg64 g{SeedSeq(key)};
    std::vector<uint8_t> pad(n);
    std::vector<uint16_t> pos(n);
    for (size_t i = 0; i < n; ++i) pad[i] = uint8_t(g.bounded(1));
    for (size_t i = 0; i < n; ++i) pos[i] = uint16_t(g.bounded(255));
    std::mt19937 mt(seed & 0x7FFFFFFFu);
    std::vector<float> tok(n);
    for (size_t i = 0; i < n; ++i) {
        const uint64_t hi = mt(), lo = mt();
        const double u = double(((hi << 32) | lo) & ((1ULL << 53) - 1)) * std::ldexp(1.0, -53);
        const double half = double(msg[pos[i]] ^ pad[i]);
        double arg = (half + u) / 2.0;
        arg = std::min(std::max(arg, 1e-6), 1.0 - 1e-6);
        const size_t c = i / (size_t(H) * W), yx = i % (size_t(H) * W);
        tok[yx * C + c] = bf16_from_double(ndtri(arg));
        if (dbg_raw) dbg_raw->push_back({i, arg, ndtri(arg)});
    }
    return tok;
}

// FlowMatchEulerDiscreteScheduler(shift) with set_timesteps(sigmas = linspace(1, 1/steps, steps)): float32 sigmas
// shift * s / (1 + (shift - 1) * s), then a terminal 0
inline std::vector<float> sigmas(int steps, float shift = 6.0f) {
    std::vector<float> s;
    for (int i = 0; i < steps; ++i) {
        const float b = steps == 1 ? 1.0f : float(1.0 + (1.0 / steps - 1.0) * i / (steps - 1));
        s.push_back(shift * b / (1.0f + (shift - 1.0f) * b));
    }
    s.push_back(0.0f);
    return s;
}

}  // namespace mage
