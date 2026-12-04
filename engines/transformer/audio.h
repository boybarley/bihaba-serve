// bihaba-serve — encoder audio Qwen3-ASR (AuT) untuk engine transformer (Created by Boy Barley, Bihaba — Team Pasai Aceh)
//
// Tahap A1: fitur mel (CPU, Accelerate) + encoder (Metal) → embedding audio [N, 2048] untuk decoder Qwen3.
// Spesifikasi (terverifikasi numpy vs mlx-audio, cos 1.000000 — scripts/cek_asr_encoder.py):
//   mel gaya Whisper: 128 mel, n_fft 400, hop 160, Hann periodik, filter Slaney, log10, potong (maks − 8), (x + 4) / 4
//   fitur dipotong per 100 frame; tiap potongan: conv2d 3×3 s2 p1 ×3 (+GELU, 1 → 480 → 480 → 480) → 13 × (480·16)
//   → conv_out (7680 → 1024, tanpa bias) + posisi sinusoidal 0..12 per potongan; token valid = N pertama
//   24 layer pra-LN (eps 1e-5): atensi 16 × 64 block-diagonal per jendela 104 token, FFN GELU-erf 4096
//   ln_post → GELU(proj1) → proj2 (→ 2048)
// Komponen terpisah: dipanggil hanya untuk model ASR; jalur teks tidak berubah.
#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <Accelerate/Accelerate.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>

// ─── WAV (PCM 16-bit / float32, mono atau rata-rata kanal, harus 16 kHz) ─────────────────────────────────────
inline bool audio_read_wav(const std::string& path, std::vector<float>& out, int& sr, std::string& err) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { err = "tidak bisa membuka " + path; return false; }
    std::vector<uint8_t> d; uint8_t buf[1 << 16]; size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) d.insert(d.end(), buf, buf + n);
    fclose(f);
    if (d.size() < 12 || memcmp(d.data(), "RIFF", 4) || memcmp(d.data() + 8, "WAVE", 4)) { err = "bukan WAV RIFF"; return false; }
    int fmt = 0, ch = 0, bits = 0; sr = 0;
    size_t p = 12;
    while (p + 8 <= d.size()) {
        uint32_t sz; memcpy(&sz, d.data() + p + 4, 4);
        const uint8_t* c = d.data() + p + 8;
        if (!memcmp(d.data() + p, "fmt ", 4) && sz >= 16) {
            uint16_t a, b, bb; uint32_t r;
            memcpy(&a, c, 2); memcpy(&b, c + 2, 2); memcpy(&r, c + 4, 4); memcpy(&bb, c + 14, 2);
            fmt = a; ch = b; sr = int(r); bits = bb;
            if (fmt == 0xFFFE && sz >= 26) { uint16_t sub; memcpy(&sub, c + 24, 2); fmt = sub; }
        } else if (!memcmp(d.data() + p, "data", 4)) {
            if (!ch) { err = "chunk fmt tidak ada sebelum data"; return false; }
            const size_t avail = std::min<size_t>(sz, d.size() - p - 8);
            if (fmt == 1 && bits == 16) {
                const size_t fr = avail / (2 * size_t(ch));
                out.assign(fr, 0.0f);
                const int16_t* s = (const int16_t*)c;
                for (size_t i = 0; i < fr; ++i) { float a = 0; for (int k = 0; k < ch; ++k) a += s[i * ch + k] / 32768.0f; out[i] = a / ch; }
            } else if (fmt == 3 && bits == 32) {
                const size_t fr = avail / (4 * size_t(ch));
                out.assign(fr, 0.0f);
                const float* s = (const float*)c;
                for (size_t i = 0; i < fr; ++i) { float a = 0; for (int k = 0; k < ch; ++k) a += s[i * ch + k]; out[i] = a / ch; }
            } else { err = "format WAV belum didukung (PCM16 / float32)"; return false; }
            return true;
        }
        p += 8 + sz + (sz & 1);
    }
    err = "chunk data tidak ada"; return false;
}

// ─── fitur mel (CPU) ──────────────────────────────────────────────────────────────────────────────────────────
struct AudioMel {
    static constexpr int SR = 16000, NFFT = 400, HOP = 160, NMEL = 128, NB = NFFT / 2 + 1;
    std::vector<float> basis;    // [NFFT, 2·NB] (cos | −sin), jendela Hann sudah dikalikan
    std::vector<float> fbank;    // [NMEL, NB]
    AudioMel() {
        basis.assign(size_t(NFFT) * 2 * NB, 0.0f);
        for (int n = 0; n < NFFT; ++n) {
            const double w = 0.5 - 0.5 * std::cos(2.0 * M_PI * n / NFFT);
            for (int k = 0; k < NB; ++k) {
                const double a = 2.0 * M_PI * double(n) * double(k) / NFFT;
                basis[size_t(n) * 2 * NB + k] = float(w * std::cos(a));
                basis[size_t(n) * 2 * NB + NB + k] = float(-w * std::sin(a));
            }
        }
        auto hz2mel = [](double f) { const double ls = std::log(6.4) / 27.0; return f >= 1000.0 ? 15.0 + std::log(f / 1000.0) / ls : f / (200.0 / 3); };
        auto mel2hz = [](double m) { const double ls = std::log(6.4) / 27.0; return m >= 15.0 ? 1000.0 * std::exp(ls * (m - 15.0)) : m * (200.0 / 3); };
        std::vector<double> hz(NMEL + 2);
        const double m0 = hz2mel(0.0), m1 = hz2mel(SR / 2.0);
        for (int i = 0; i < NMEL + 2; ++i) hz[size_t(i)] = mel2hz(m0 + (m1 - m0) * i / (NMEL + 1));
        fbank.assign(size_t(NMEL) * NB, 0.0f);
        for (int i = 0; i < NMEL; ++i) {
            const double en = 2.0 / (hz[size_t(i) + 2] - hz[size_t(i)]);
            for (int k = 0; k < NB; ++k) {
                const double f = double(k) * (SR / 2.0) / (NB - 1);
                const double lo = (f - hz[size_t(i)]) / (hz[size_t(i) + 1] - hz[size_t(i)]);
                const double up = (hz[size_t(i) + 2] - f) / (hz[size_t(i) + 2] - hz[size_t(i) + 1]);
                fbank[size_t(i) * NB + k] = float(std::max(0.0, std::min(lo, up)) * en);
            }
        }
    }
    // wav → mel [NMEL, T] (T = len / HOP), sama dengan WhisperFeatureExtractor tanpa bantalan 30 s.
    void compute(const std::vector<float>& wav, std::vector<float>& mel, int& T) const {
        const int L = int(wav.size()), pad = NFFT / 2;
        T = L / HOP;
        std::vector<float> x(size_t(L) + 2 * pad);
        for (int i = 0; i < L + 2 * pad; ++i) {
            int j = i - pad;
            if (j < 0) j = -j;
            if (j >= L) j = 2 * (L - 1) - j;
            x[size_t(i)] = wav[size_t(std::min(std::max(j, 0), L - 1))];
        }
        std::vector<float> fr(size_t(T) * NFFT), spec(size_t(T) * 2 * NB), pw(size_t(T) * NB), m(size_t(NMEL) * T);
        for (int t = 0; t < T; ++t) memcpy(fr.data() + size_t(t) * NFFT, x.data() + size_t(t) * HOP, NFFT * sizeof(float));
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, T, 2 * NB, NFFT, 1.0f, fr.data(), NFFT, basis.data(), 2 * NB,
                    0.0f, spec.data(), 2 * NB);
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < NB; ++k) {
                const float re = spec[size_t(t) * 2 * NB + k], im = spec[size_t(t) * 2 * NB + NB + k];
                pw[size_t(t) * NB + k] = re * re + im * im;
            }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, NMEL, T, NB, 1.0f, fbank.data(), NB, pw.data(), NB, 0.0f, m.data(), T);
        float mx = -1e30f;
        for (auto& v : m) { v = std::log10(std::max(v, 1e-10f)); mx = std::max(mx, v); }
        for (auto& v : m) v = (std::max(v, mx - 8.0f) + 4.0f) / 4.0f;
        mel.swap(m);
    }
};

// ─── encoder (Metal) ─────────────────────────────────────────────────────────────────────────────────────────
struct AudioTower {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    std::string err, dir, pfx;
    int layers = 0, D = 0, heads = 0, ffn = 0, out_dim = 0, nmel = 128, C = 480, n_window = 50, n_window_infer = 800;
    int maxpos = 1500;
    double load_ms = 0.0;
    id<MTLComputePipelineState> pso_gk16[4] = {nil, nil, nil, nil}, pso_conv1 = nil, pso_im2col = nil, pso_ln = nil, pso_attn = nil;
    struct Lyr { id<MTLBuffer> qkv_w, qkv_b, o_w, o_b, fc1_w, fc1_b, fc2_w, fc2_b, n1_w, n1_b, n2_w, n2_b; };
    std::vector<Lyr> lyr;
    id<MTLBuffer> c1_w = nil, c1_b = nil, c2_w = nil, c2_b = nil, c3_w = nil, c3_b = nil, co_w = nil;
    id<MTLBuffer> lnp_w = nil, lnp_b = nil, p1_w = nil, p1_b = nil, p2_w = nil, p2_b = nil;
    std::vector<float> pos;     // [maxpos, D]

    struct Shard { void* map = nullptr; size_t len = 0; uint64_t data_off = 0; NSDictionary* header = nil; };
    std::vector<Shard> shards;
    std::unordered_map<std::string, int> shard_of;
    NSDictionary* wmap = nil;
    ~AudioTower() { for (auto& s : shards) if (s.map) munmap(s.map, s.len); }

    static std::string find_shader(const char* name) {
        auto exists = [](const std::string& p) { struct stat st; return stat(p.c_str(), &st) == 0; };
        if (const char* e = getenv("BIHABA_SHADER_DIR")) { const std::string p = std::string(e) + "/" + name; if (exists(p)) return p; }
        NSString* exe = [[NSBundle mainBundle] executablePath];
        if (exe) {
            const std::string d = [[exe stringByDeletingLastPathComponent] UTF8String];
            for (const std::string& p : {d + "/" + name, d + "/../share/bihaba-serve/" + name}) if (exists(p)) return p;
        }
        return "";
    }
    int open_shard(const std::string& fn) {
        auto it = shard_of.find(fn);
        if (it != shard_of.end()) return it->second;
        const std::string path = dir + "/" + fn;
        const int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) { err = "tidak bisa membuka " + path; return -1; }
        struct stat st; fstat(fd, &st);
        Shard s; s.len = size_t(st.st_size);
        s.map = mmap(nullptr, s.len, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (s.map == MAP_FAILED) { s.map = nullptr; err = "mmap gagal: " + path; return -1; }
        uint64_t hl = 0; memcpy(&hl, s.map, 8);
        s.data_off = 8 + hl;
        NSData* hd = [NSData dataWithBytesNoCopy:(uint8_t*)s.map + 8 length:hl freeWhenDone:NO];
        s.header = [NSJSONSerialization JSONObjectWithData:hd options:0 error:nil];
        if (!s.header) { err = "header safetensors rusak: " + path; return -1; }
        shards.push_back(s); shard_of[fn] = int(shards.size()) - 1;
        return int(shards.size()) - 1;
    }
    bool has(const std::string& k) const { return wmap[[NSString stringWithUTF8String:k.c_str()]] != nil; }
    bool read_f32(const std::string& key, std::vector<float>& out, std::vector<int64_t>& shape) {
        NSString* nk = [NSString stringWithUTF8String:(pfx + key).c_str()];
        NSString* fn = wmap[nk];
        if (!fn) { err = "tensor tidak ada: " + pfx + key; return false; }
        const int si = open_shard([fn UTF8String]);
        if (si < 0) return false;
        NSDictionary* info = shards[size_t(si)].header[nk];
        NSArray* offs = info[@"data_offsets"];
        const uint8_t* p = (const uint8_t*)shards[size_t(si)].map + shards[size_t(si)].data_off + [offs[0] unsignedLongLongValue];
        shape.clear(); size_t n = 1;
        for (NSNumber* d in info[@"shape"]) { shape.push_back([d longLongValue]); n *= size_t([d longLongValue]); }
        const std::string dt = [info[@"dtype"] UTF8String];
        out.resize(n);
        if (dt == "BF16") { const uint16_t* q = (const uint16_t*)p; for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(q[i]); }
        else if (dt == "F16") { const uint16_t* q = (const uint16_t*)p; for (size_t i = 0; i < n; ++i) { __fp16 h; memcpy(&h, &q[i], 2); out[i] = float(h); } }
        else if (dt == "F32") memcpy(out.data(), p, n * 4);
        else { err = "dtype " + dt + " belum didukung untuk " + key; return false; }
        return true;
    }
    id<MTLBuffer> half_buf(const std::vector<float>& v) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(v.size() * 2, 16) options:MTLResourceStorageModeShared];
        uint16_t* h = (uint16_t*)[b contents];
        for (size_t i = 0; i < v.size(); ++i) h[i] = f32_to_f16_bits(v[i]);
        return b;
    }
    id<MTLBuffer> load_half(const std::string& key, size_t expect) {
        std::vector<float> v; std::vector<int64_t> sh;
        if (!read_f32(key, v, sh)) return nil;
        if (expect && v.size() != expect) { err = key + ": ukuran tidak sesuai"; return nil; }
        return half_buf(v);
    }
    // conv: [Cout, Cin, 3, 3] (PyTorch) atau [Cout, 3, 3, Cin] (MLX) → [Cout, 3, 3, Cin]
    id<MTLBuffer> load_conv(const std::string& key, int cin) {
        std::vector<float> v; std::vector<int64_t> sh;
        if (!read_f32(key, v, sh)) return nil;
        if (sh.size() != 4 || sh[0] != C) { err = key + ": bentuk conv tak terduga"; return nil; }
        if (sh[1] == 3 && sh[3] == cin && sh[1] != cin) return half_buf(v);   // sudah [Cout, 3, 3, Cin] (MLX)
        std::vector<float> o(v.size());
        for (int co = 0; co < C; ++co) for (int ci = 0; ci < cin; ++ci) for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j)
            o[((size_t(co) * 3 + i) * 3 + j) * cin + ci] = v[((size_t(co) * cin + ci) * 3 + i) * 3 + j];
        return half_buf(o);
    }

    bool load(const std::string& model_dir, id<MTLDevice> d) {
        auto t0 = std::chrono::high_resolution_clock::now();
        dev = d; dir = model_dir; queue = [dev newCommandQueue];
        @autoreleasepool {
            NSData* cd = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:(dir + "/config.json").c_str()]];
            NSDictionary* cfg = cd ? [NSJSONSerialization JSONObjectWithData:cd options:0 error:nil] : nil;
            NSDictionary* ac = cfg[@"thinker_config"][@"audio_config"] ?: cfg[@"audio_config"];
            if (!ac) { err = "model tidak punya audio_config"; return false; }
            layers = [ac[@"encoder_layers"] intValue]; D = [ac[@"d_model"] intValue]; heads = [ac[@"encoder_attention_heads"] intValue];
            ffn = [ac[@"encoder_ffn_dim"] intValue]; out_dim = [ac[@"output_dim"] intValue];
            if (ac[@"num_mel_bins"]) nmel = [ac[@"num_mel_bins"] intValue];
            if (ac[@"downsample_hidden_size"]) C = [ac[@"downsample_hidden_size"] intValue];
            if (ac[@"n_window"]) n_window = [ac[@"n_window"] intValue];
            if (ac[@"n_window_infer"]) n_window_infer = [ac[@"n_window_infer"] intValue];
            if (ac[@"max_source_positions"]) maxpos = [ac[@"max_source_positions"] intValue];
            if (D / heads != 64 || nmel != 128 || n_window * 2 != 100 || C % 4) { err = "konfigurasi encoder audio di luar yang didukung"; return false; }

            NSData* id_ = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:(dir + "/model.safetensors.index.json").c_str()]];
            NSDictionary* idx = id_ ? [NSJSONSerialization JSONObjectWithData:id_ options:0 error:nil] : nil;
            if (idx) wmap = idx[@"weight_map"];
            else {
                if (open_shard("model.safetensors") < 0) return false;
                NSMutableDictionary* m = [NSMutableDictionary new];
                for (NSString* k in shards[0].header) if (![k isEqualToString:@"__metadata__"]) m[k] = @"model.safetensors";
                wmap = m;
            }
            for (const char* cand : {"thinker.audio_tower.", "audio_tower.", "model.audio_tower."})
                if (has(std::string(cand) + "conv2d1.weight")) { pfx = cand; break; }
            if (pfx.empty()) { err = "bobot audio_tower tidak ditemukan"; return false; }

            // ── kernel: GEMM dari qwen35_vision.metal + kernel audio ──
            const std::string vs = find_shader("qwen35_vision.metal"), as = find_shader("transformer_audio.metal");
            if (vs.empty() || as.empty()) { err = "qwen35_vision.metal / transformer_audio.metal tidak ditemukan (BIHABA_SHADER_DIR)"; return false; }
            NSError* e = nil;
            auto compile = [&](const std::string& path) -> id<MTLLibrary> {
                NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()] encoding:NSUTF8StringEncoding error:nil];
                id<MTLLibrary> lib = [dev newLibraryWithSource:src options:[MTLCompileOptions new] error:&e];
                if (!lib) err = "kompilasi " + path + " gagal: " + [[e localizedDescription] UTF8String];
                return lib;
            };
            id<MTLLibrary> vlib = compile(vs), alib = vlib ? compile(as) : nil;
            if (!alib) return false;
            const int gpf = 1;
            for (int ep = 0; ep < 4; ++ep) {
                MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
                [fc setConstantValue:&ep type:MTLDataTypeInt atIndex:0];
                [fc setConstantValue:&gpf type:MTLDataTypeInt atIndex:1];
                id<MTLFunction> f = [vlib newFunctionWithName:@"vis_gemm_k16" constantValues:fc error:&e];
                pso_gk16[ep] = f ? [dev newComputePipelineStateWithFunction:f error:&e] : nil;
                if (!pso_gk16[ep]) { err = "PSO vis_gemm_k16 gagal"; return false; }
            }
            auto mk = [&](NSString* n) -> id<MTLComputePipelineState> {
                id<MTLFunction> f = [alib newFunctionWithName:n];
                return f ? [dev newComputePipelineStateWithFunction:f error:nil] : nil;
            };
            pso_conv1 = mk(@"au_conv1"); pso_im2col = mk(@"au_im2col"); pso_ln = mk(@"au_layernorm"); pso_attn = mk(@"au_attn_win");
            if (!pso_conv1 || !pso_im2col || !pso_ln || !pso_attn) { err = "PSO kernel audio gagal"; return false; }

            // ── bobot ──
            const int F3 = ((((nmel + 1) / 2) + 1) / 2 + 1) / 2;                     // 128 → 16
            if (!(c1_w = load_conv("conv2d1.weight", 1)) || !(c1_b = load_half("conv2d1.bias", size_t(C))) ||
                !(c2_w = load_conv("conv2d2.weight", C)) || !(c2_b = load_half("conv2d2.bias", size_t(C))) ||
                !(c3_w = load_conv("conv2d3.weight", C)) || !(c3_b = load_half("conv2d3.bias", size_t(C)))) return false;
            {   // conv_out [D, C·F3] kolom (c·F3 + f) → (f·C + c), sesuai baris im2col conv3 (ch, t, f)
                std::vector<float> v; std::vector<int64_t> sh;
                if (!read_f32("conv_out.weight", v, sh)) return false;
                if (v.size() != size_t(D) * C * F3) { err = "conv_out.weight: ukuran tidak sesuai"; return false; }
                std::vector<float> o(v.size());
                for (int r = 0; r < D; ++r) for (int c = 0; c < C; ++c) for (int f = 0; f < F3; ++f)
                    o[size_t(r) * C * F3 + size_t(f) * C + c] = v[size_t(r) * C * F3 + size_t(c) * F3 + f];
                co_w = half_buf(o);
            }
            lyr.resize(size_t(layers));
            for (int l = 0; l < layers; ++l) {
                const std::string b = "layers." + std::to_string(l) + ".";
                Lyr& k = lyr[size_t(l)];
                std::vector<float> w3, b3;
                for (const char* x : {"q", "k", "v"}) {   // gabung q|k|v → satu GEMM [3D, D]
                    std::vector<float> w, bb; std::vector<int64_t> sh;
                    if (!read_f32(b + "self_attn." + x + "_proj.weight", w, sh) || !read_f32(b + "self_attn." + x + "_proj.bias", bb, sh)) return false;
                    w3.insert(w3.end(), w.begin(), w.end()); b3.insert(b3.end(), bb.begin(), bb.end());
                }
                if (w3.size() != size_t(3) * D * D) { err = "q/k/v: ukuran tidak sesuai"; return false; }
                k.qkv_w = half_buf(w3); k.qkv_b = half_buf(b3);
                if (!(k.o_w = load_half(b + "self_attn.out_proj.weight", size_t(D) * D)) || !(k.o_b = load_half(b + "self_attn.out_proj.bias", size_t(D))) ||
                    !(k.fc1_w = load_half(b + "fc1.weight", size_t(ffn) * D)) || !(k.fc1_b = load_half(b + "fc1.bias", size_t(ffn))) ||
                    !(k.fc2_w = load_half(b + "fc2.weight", size_t(D) * ffn)) || !(k.fc2_b = load_half(b + "fc2.bias", size_t(D))) ||
                    !(k.n1_w = load_half(b + "self_attn_layer_norm.weight", size_t(D))) || !(k.n1_b = load_half(b + "self_attn_layer_norm.bias", size_t(D))) ||
                    !(k.n2_w = load_half(b + "final_layer_norm.weight", size_t(D))) || !(k.n2_b = load_half(b + "final_layer_norm.bias", size_t(D)))) return false;
            }
            if (!(lnp_w = load_half("ln_post.weight", size_t(D))) || !(lnp_b = load_half("ln_post.bias", size_t(D))) ||
                !(p1_w = load_half("proj1.weight", size_t(D) * D)) || !(p1_b = load_half("proj1.bias", size_t(D))) ||
                !(p2_w = load_half("proj2.weight", size_t(out_dim) * D)) || !(p2_b = load_half("proj2.bias", size_t(out_dim)))) return false;
            // posisi sinusoidal [maxpos, D] (sin | cos)
            pos.assign(size_t(maxpos) * D, 0.0f);
            const double inc = std::log(10000.0) / double(D / 2 - 1);
            for (int t = 0; t < maxpos; ++t)
                for (int i = 0; i < D / 2; ++i) {
                    const float a = float(t) * float(std::exp(-inc * i));
                    pos[size_t(t) * D + i] = std::sin(a); pos[size_t(t) * D + D / 2 + i] = std::cos(a);
                }
        }
        load_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        return true;
    }

    static int tokens_for_frames(int n) {   // _get_feat_extract_output_lengths
        const int r = n % 100, f = (r - 1) / 2 + 1;
        return ((f - 1) / 2 + 1 - 1) / 2 + 1 + (n / 100) * 13;
    }

    struct GemmP { int M, N, K, lda, ldw, ldc; long sA, sW, sC; float alpha; int has_bias; };
    // EPI 0: Cf = acc + bias | 2: Ch = gelu_erf(acc + bias) | 3: Cf += acc + bias  (vis_gemm_k16)
    void gemm(id<MTLComputeCommandEncoder> e, int epi, id<MTLBuffer> A, id<MTLBuffer> W, id<MTLBuffer> bias, id<MTLBuffer> Cb,
              int M, int N, int K) {
        GemmP p{M, N, K, K, K, N, 0, 0, 0, 1.0f, bias ? 1 : 0};
        const int vec = (K % 4 == 0) ? 1 : 0;
        [e setComputePipelineState:pso_gk16[epi]];
        [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:W offset:0 atIndex:1];
        [e setBuffer:(bias ? bias : A) offset:0 atIndex:2];
        [e setBuffer:Cb offset:0 atIndex:3]; [e setBuffer:Cb offset:0 atIndex:4];
        [e setBytes:&p length:sizeof(p) atIndex:5]; [e setBytes:&vec length:sizeof(vec) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(NSUInteger((N + 63) / 64), NSUInteger((M + 63) / 64), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    void layernorm(id<MTLComputeCommandEncoder> e, id<MTLBuffer> x, id<MTLBuffer> w, id<MTLBuffer> b, id<MTLBuffer> y, int rows) {
        const float eps = 1e-5f;
        [e setComputePipelineState:pso_ln];
        [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:w offset:0 atIndex:1]; [e setBuffer:b offset:0 atIndex:2];
        [e setBuffer:y offset:0 atIndex:3]; [e setBytes:&D length:sizeof(D) atIndex:4]; [e setBytes:&eps length:sizeof(eps) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(NSUInteger(rows), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // mel [nmel, T] → out [N, out_dim] float (N = tokens_for_frames(T)).
    bool run(const std::vector<float>& mel, int T, std::vector<float>& out, int& N, double* gpu_ms = nullptr) {
        struct ConvP { int nch, F, T, C, Fo, To, Cout, order; };
        const int cs = n_window * 2, nch = (T + cs - 1) / cs;
        const int F1 = (nmel + 1) / 2, T1 = (cs + 1) / 2, F2 = (F1 + 1) / 2, T2 = (T1 + 1) / 2, F3 = (F2 + 1) / 2, T3 = (T2 + 1) / 2;
        N = tokens_for_frames(T);
        const int win = T3 * (n_window_infer / cs);                                  // 13 · 8 = 104
        if (T3 > maxpos || win > 112) { err = "jendela atensi di luar batas kernel"; return false; }
        auto hbuf = [&](size_t n) { return [dev newBufferWithLength:std::max<size_t>(n * 2, 16) options:MTLResourceStorageModeShared]; };
        auto fbuf = [&](size_t n) { return [dev newBufferWithLength:std::max<size_t>(n * 4, 16) options:MTLResourceStorageModeShared]; };
        const size_t R2 = size_t(nch) * F2 * T2, R3 = size_t(nch) * T3 * F3, NT = size_t(nch) * T3;
        id<MTLBuffer> b_mel = hbuf(size_t(nch) * nmel * cs), b_c1 = hbuf(size_t(nch) * F1 * T1 * C);
        id<MTLBuffer> b_cols = hbuf(R2 * 9 * C), b_c2 = hbuf(R2 * C), b_c3 = hbuf(R3 * C);
        id<MTLBuffer> b_h = fbuf(NT * D), b_ln = hbuf(NT * D), b_qkv = fbuf(size_t(N) * 3 * D), b_o = hbuf(size_t(N) * D);
        id<MTLBuffer> b_f = hbuf(size_t(N) * ffn), b_p1 = hbuf(size_t(N) * D), b_out = fbuf(size_t(N) * out_dim);
        {   // mel → potongan [nch, nmel, cs] half, ujung terakhir diisi nol
            uint16_t* h = (uint16_t*)[b_mel contents];
            memset(h, 0, [b_mel length]);
            for (int c = 0; c < nch; ++c) for (int f = 0; f < nmel; ++f) for (int t = 0; t < cs && c * cs + t < T; ++t)
                h[(size_t(c) * nmel + f) * cs + t] = f32_to_f16_bits(mel[size_t(f) * T + size_t(c) * cs + t]);
            float* hs = (float*)[b_h contents];   // posisi 0..T3−1 per potongan; conv_out ditambahkan di atasnya (EPI 3)
            for (size_t r = 0; r < NT; ++r) memcpy(hs + r * D, pos.data() + (r % size_t(T3)) * D, size_t(D) * 4);
        }
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        {   ConvP p{nch, nmel, cs, 1, F1, T1, C, 0};
            [e setComputePipelineState:pso_conv1];
            [e setBuffer:b_mel offset:0 atIndex:0]; [e setBuffer:c1_w offset:0 atIndex:1]; [e setBuffer:c1_b offset:0 atIndex:2];
            [e setBuffer:b_c1 offset:0 atIndex:3]; [e setBytes:&p length:sizeof(p) atIndex:4];
            [e dispatchThreads:MTLSizeMake(NSUInteger(C), NSUInteger(F1 * T1), NSUInteger(nch)) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)]; }
        auto im2col = [&](id<MTLBuffer> in, int F, int Tt, int Fo, int To, int order, size_t rows) {
            ConvP p{nch, F, Tt, C, Fo, To, C, order};
            [e setComputePipelineState:pso_im2col];
            [e setBuffer:in offset:0 atIndex:0]; [e setBuffer:b_cols offset:0 atIndex:1]; [e setBytes:&p length:sizeof(p) atIndex:2];
            [e dispatchThreads:MTLSizeMake(NSUInteger(9 * C / 4), NSUInteger(rows), 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        };
        im2col(b_c1, F1, T1, F2, T2, 0, R2);
        gemm(e, 2, b_cols, c2_w, c2_b, b_c2, int(R2), C, 9 * C);
        im2col(b_c2, F2, T2, F3, T3, 1, R3);
        gemm(e, 2, b_cols, c3_w, c3_b, b_c3, int(R3), C, 9 * C);
        gemm(e, 3, b_c3, co_w, nil, b_h, int(NT), D, C * F3);                 // [nch·T3, F3·C] → h (+ posisi)
        struct { int N, win, D; float scale; } ap{N, win, D, 0.125f};
        for (int l = 0; l < layers; ++l) {
            const Lyr& k = lyr[size_t(l)];
            layernorm(e, b_h, k.n1_w, k.n1_b, b_ln, N);
            gemm(e, 0, b_ln, k.qkv_w, k.qkv_b, b_qkv, N, 3 * D, D);
            [e setComputePipelineState:pso_attn];
            [e setBuffer:b_qkv offset:0 atIndex:0]; [e setBuffer:b_o offset:0 atIndex:1]; [e setBytes:&ap length:sizeof(ap) atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(NSUInteger((N + win - 1) / win), NSUInteger(heads), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            gemm(e, 3, b_o, k.o_w, k.o_b, b_h, N, D, D);
            layernorm(e, b_h, k.n2_w, k.n2_b, b_ln, N);
            gemm(e, 2, b_ln, k.fc1_w, k.fc1_b, b_f, N, ffn, D);
            gemm(e, 3, b_f, k.fc2_w, k.fc2_b, b_h, N, D, ffn);
        }
        layernorm(e, b_h, lnp_w, lnp_b, b_ln, N);
        gemm(e, 2, b_ln, p1_w, p1_b, b_p1, N, D, D);
        gemm(e, 0, b_p1, p2_w, p2_b, b_out, N, out_dim, D);
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) { err = std::string("GPU: ") + [[cb.error localizedDescription] UTF8String]; return false; }
        if (gpu_ms) *gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        out.assign((const float*)[b_out contents], (const float*)[b_out contents] + size_t(N) * out_dim);
        return true;
    }
};

// ─── uji encoder (tanpa decoder): --audio-enc-test WAV [--oracle DIR berisi mel.npy, enc.npy] ─────────────────
inline bool audio_read_npy(const std::string& path, std::vector<float>& v, std::vector<long>& shape) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[8]; if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "\x93NUMPY", 6)) { fclose(f); return false; }
    uint32_t hl = 0;
    if (magic[6] == 1) { uint16_t h16; if (fread(&h16, 2, 1, f) != 1) { fclose(f); return false; } hl = h16; }
    else if (fread(&hl, 4, 1, f) != 1) { fclose(f); return false; }
    std::string hdr(hl, ' '); if (fread(&hdr[0], 1, hl, f) != hl) { fclose(f); return false; }
    if (hdr.find("'<f4'") == std::string::npos || hdr.find("'fortran_order': False") == std::string::npos) { fclose(f); return false; }
    const size_t a = hdr.find('(', hdr.find("shape")), b = hdr.find(')', a);
    shape.clear(); size_t n = 1;
    std::string s = hdr.substr(a + 1, b - a - 1);
    for (size_t p = 0; p < s.size();) {
        while (p < s.size() && !isdigit(s[p])) ++p;
        if (p >= s.size()) break;
        long x = 0; while (p < s.size() && isdigit(s[p])) x = x * 10 + (s[p++] - '0');
        shape.push_back(x); n *= size_t(x);
    }
    v.resize(n);
    const bool ok = fread(v.data(), 4, n, f) == n;
    fclose(f);
    return ok;
}

inline int audio_enc_test(const std::string& model_dir, const std::string& wav_path, const std::string& oracle) {
    std::string err; int sr = 0; std::vector<float> wav;
    if (!audio_read_wav(wav_path, wav, sr, err)) { fprintf(stderr, "audio: %s\n", err.c_str()); return 1; }
    if (sr != 16000) { fprintf(stderr, "audio: sample rate %d (harus 16000)\n", sr); return 1; }
    AudioMel melx; std::vector<float> mel; int T = 0;
    double mel_ms = 1e30;
    for (int r = 0; r < 3; ++r) {
        auto t0 = std::chrono::high_resolution_clock::now();
        melx.compute(wav, mel, T);
        mel_ms = std::min(mel_ms, std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count());
    }
    AudioTower at;
    if (!at.load(model_dir, MTLCreateSystemDefaultDevice())) { fprintf(stderr, "audio: %s\n", at.err.c_str()); return 1; }
    std::vector<float> out; int N = 0; double gpu = 0, best = 1e30, wall = 1e30;
    for (int r = 0; r < 4; ++r) {   // 1 pemanasan + 3
        auto t0 = std::chrono::high_resolution_clock::now();
        if (!at.run(mel, T, out, N, &gpu)) { fprintf(stderr, "audio: %s\n", at.err.c_str()); return 1; }
        const double w = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        if (r > 0) { best = std::min(best, gpu); wall = std::min(wall, w); }
    }
    printf("▸ audio %.2f s | mel %d frame (%.1f ms CPU) | token %d | muat encoder %.0f ms | encoder GPU %.1f ms, dinding %.1f ms\n",
           wav.size() / 16000.0, T, mel_ms, N, at.load_ms, best, wall);
    if (oracle.empty()) return 0;
    auto cmp = [](const char* nama, const float* a, const float* b, size_t rows, size_t cols) {
        double ab = 0, aa = 0, bb = 0, mx = 0, rmin = 1.0;
        for (size_t r = 0; r < rows; ++r) {
            double rab = 0, raa = 0, rbb = 0;
            for (size_t c = 0; c < cols; ++c) {
                const double x = a[r * cols + c], y = b[r * cols + c];
                rab += x * y; raa += x * x; rbb += y * y; mx = std::max(mx, std::fabs(x - y));
            }
            ab += rab; aa += raa; bb += rbb;
            rmin = std::min(rmin, rab / (std::sqrt(raa * rbb) + 1e-30));
        }
        printf("   %-8s cos total %.6f | cos baris min %.6f | maks |Δ| %.4f\n", nama, ab / (std::sqrt(aa * bb) + 1e-30), rmin, mx);
    };
    std::vector<float> om, oe; std::vector<long> sm, se;
    if (audio_read_npy(oracle + "/mel.npy", om, sm) && sm.size() == 2 && sm[0] == 128 && sm[1] == T) {
        // mel [128, T] dibandingkan per frame (baris = frame)
        std::vector<float> a(mel.size()), b(om.size());
        for (int f = 0; f < 128; ++f) for (int t = 0; t < T; ++t) { a[size_t(t) * 128 + f] = mel[size_t(f) * T + t]; b[size_t(t) * 128 + f] = om[size_t(f) * T + t]; }
        cmp("mel", a.data(), b.data(), size_t(T), 128);
    } else printf("   mel.npy tidak cocok bentuknya / tidak ada\n");
    if (audio_read_npy(oracle + "/enc.npy", oe, se) && se.size() == 2 && se[0] == N && se[1] == at.out_dim)
        cmp("encoder", out.data(), oe.data(), size_t(N), size_t(at.out_dim));
    else printf("   enc.npy tidak cocok bentuknya / tidak ada\n");
    return 0;
}
