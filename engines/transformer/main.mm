// ============================================================================
// bihaba-serve — Native Apple Silicon Metal Engine (Standard GQA Transformers)
// Powered by Bihaba-Metal Engine | Created by Boy Barley from Bihaba (Team Pasai Aceh)
//
// Supports: Qwen2.5 (0.5B-7B), Qwen3 (0.6B-8B, Bihaba-1.7B), Llama-3.2 (1B-3B), MNN-Pocket (0.3B)
//   • Direct Zero-Copy .safetensors Multi-Shard Loader (2b/3b/4b/6b/8b, Native BF16/FP16)
//   • Optional QKV Biases (Qwen2.5) + Optional Per-Head QK-Norm (Qwen3) + hd=64/128/256
//   • BM=8 Hardware MMA (M=4..8) + Adaptive Suffix Speculative Decoding (k=0..7)
//   • 2-Level Baked Prefix KV-Cache State (.tstate) + Exact GPU Top-64 Sampling
//
// Compile (~1s, 0 external deps):
//   clang++ -O3 -std=c++17 -fobjc-arc engines/transformer/main.mm \
//     -framework Metal -framework Foundation -o build/bihaba-transformer
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../residency.h"
#include "lora.h"

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <mach-o/dyld.h>
#include <libgen.h>

#include <algorithm>
#include <atomic>
#include <csignal>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

// SIGUSR1 dari daemon Python = hentikan generasi saat ini (stop sequence cocok / klien putus).
// Handler hanya menyetel flag atomik; loop generasi memeriksanya tiap langkah.
static std::atomic<bool> g_cancel{false};
static void on_sigusr1(int) { g_cancel.store(true, std::memory_order_relaxed); }

struct NormParams      { int32_t dim; float eps; };
struct QMVParams       { int32_t K, N, gs_shift; };
struct QMVMultiParams  { int32_t M, K, N, gs_shift; };
struct TrRopeParams    { int32_t M, n_heads, n_kv_heads, head_dim, pos, max_seq, has_qkv_bias, has_qk_norm; float eps; };
struct TrGQAParams     { int32_t M, n_heads, n_kv_heads, pos, max_seq; };
struct AttnSplitParams  { int32_t M, n_heads, n_kv_heads, pos, max_seq, n_blk; };
// Repetition penalty PER BARIS (lihat build_rep_rows). setBytes ≤ 4 KB: 8 baris × 65 int = 2.1 KB.
constexpr int REP_WIN = 64, REP_STRIDE = REP_WIN + 1;
struct RepRowsParams   { int32_t M, K_len, stride; float penalty; int32_t rows[8 * REP_STRIDE]; };

struct BufSlice { id<MTLBuffer> buf = nil; uint64_t off = 0; };

struct QTensor {
    id<MTLBuffer> w_buf = nil, s_buf = nil, b_buf = nil;
    uint64_t w = 0, s = 0, b = 0;
    int bits = 4, gs = 64, gs_shift = 6, N = 0, K = 0;
};

struct LayerMeta {
    BufSlice in_norm, post_norm;
    QTensor q, k, v, o;
    BufSlice q_norm, k_norm;
    BufSlice q_bias, k_bias, v_bias;
    bool has_qkv_bias = false;
    bool has_qk_norm  = false;
    QTensor gate, up, down;
};

struct MappedFile {
    int fd = -1;
    void* mapped = nullptr;
    size_t fsize = 0, map_len = 0;
    id<MTLBuffer> mtl_buf = nil;
    uint64_t data_off = 0;
    NSDictionary* header = nil;
};

struct SamplingConfig {
    float temperature = 0.0f;
    float top_p       = 0.95f;
    int   top_k       = 40;
    float min_p       = 0.05f;
    float rep_pen     = 1.0f;
    uint32_t seed     = 0;
};

struct StateSnapshot {
    std::vector<int32_t> ids;
    int pos = 0;
    std::vector<std::vector<uint8_t>> k_data;
    std::vector<std::vector<uint8_t>> v_data;

    bool valid() const { return pos > 0 && !ids.empty(); }
    size_t bytes() const {
        size_t s = 0;
        for (const auto& v : k_data) s += v.size();
        for (const auto& v : v_data) s += v.size();
        return s;
    }
};

static inline float bf16_to_f32(uint16_t u) {
    uint32_t x = uint32_t(u) << 16; float f = 0.0f; memcpy(&f, &x, 4); return f;
}
static inline uint16_t f32_to_f16_bits(float f) {
    __fp16 h = (__fp16)f; uint16_t u = 0; memcpy(&u, &h, 2); return u;
}

struct FastSuffixSpeculator {
    std::vector<int32_t> toks;
    std::unordered_map<uint64_t, std::vector<int32_t>> idx2, idx3, idx4;

    static uint64_t h2(int32_t a, int32_t b) { return (uint64_t(uint32_t(a)) << 32) | uint32_t(b); }
    static uint64_t h3(int32_t a, int32_t b, int32_t c) {
        return (uint64_t(uint32_t(a)) * 1315423911ULL) ^ (uint64_t(uint32_t(b)) * 2654435761ULL) ^ uint32_t(c);
    }
    static uint64_t h4(int32_t a, int32_t b, int32_t c, int32_t d) {
        return h3(a, b, c) * 1099511628211ULL ^ uint32_t(d);
    }
    void push(int32_t t) {
        toks.push_back(t);
        int n = int(toks.size());
        auto add = [](std::unordered_map<uint64_t, std::vector<int32_t>>& mp, uint64_t k, int pos) {
            auto& v = mp[k]; v.push_back(pos);
            if (v.size() > 12) v.erase(v.begin());
        };
        if (n >= 2) add(idx2, h2(toks[n-2], toks[n-1]), n);
        if (n >= 3) add(idx3, h3(toks[n-3], toks[n-2], toks[n-1]), n);
        if (n >= 4) add(idx4, h4(toks[n-4], toks[n-3], toks[n-2], toks[n-1]), n);
    }
    // Orde n-gram tertinggi yang punya kecocokan valid (= orde yang dipakai propose); 0 = tidak ada.
    int match_order() const {
        const int n = int(toks.size());
        auto has = [&](const std::unordered_map<uint64_t, std::vector<int32_t>>& mp, uint64_t k, int order) {
            auto it = mp.find(k);
            if (it == mp.end()) return false;
            for (int pos : it->second) {
                if (pos >= n) continue;
                bool ok = true;
                for (int j = 0; j < order; ++j) if (toks[pos - order + j] != toks[n - order + j]) { ok = false; break; }
                if (ok) return true;
            }
            return false;
        };
        if (n >= 4 && has(idx4, h4(toks[n-4], toks[n-3], toks[n-2], toks[n-1]), 4)) return 4;
        if (n >= 3 && has(idx3, h3(toks[n-3], toks[n-2], toks[n-1]), 3)) return 3;
        if (n >= 2 && has(idx2, h2(toks[n-2], toks[n-1]), 2)) return 2;
        return 0;
    }

    std::vector<int32_t> propose(int max_len) const {
        std::vector<int32_t> out;
        int n = int(toks.size());
        if (max_len <= 0 || n < 2) return out;
        auto scan = [&](const std::unordered_map<uint64_t, std::vector<int32_t>>& mp, uint64_t k, int order) -> bool {
            auto it = mp.find(k);
            if (it == mp.end()) return false;
            const auto& v = it->second;
            for (int i = int(v.size()) - 1; i >= 0; --i) {
                int pos = v[i];
                if (pos >= n) continue;
                bool ok = true;
                for (int j = 0; j < order; ++j)
                    if (toks[pos - order + j] != toks[n - order + j]) { ok = false; break; }
                if (!ok) continue;
                int take = std::min(max_len, n - pos);
                if (take > 0) { out.assign(toks.begin() + pos, toks.begin() + pos + take); return true; }
            }
            return false;
        };
        if (n >= 4 && scan(idx4, h4(toks[n-4], toks[n-3], toks[n-2], toks[n-1]), 4)) return out;
        if (n >= 3 && scan(idx3, h3(toks[n-3], toks[n-2], toks[n-1]), 3)) return out;
        if (n >= 2 && scan(idx2, h2(toks[n-2], toks[n-1]), 2)) return out;
        return out;
    }
};

// ─── Fase 0b: kelompok kernel untuk atribusi waktu (dari nama fungsi Metal, dicatat di make_pso) ───
enum { G_NORM, G_PROJ, G_FFN, G_ROPE, G_ATTN, G_DN, G_ROUTER, G_EXPERT, G_COMBINE, G_HEAD, G_OTHER, G_N };
static const char* const G_NAMES[G_N] = {"norm", "proyeksi qmv", "ffn swiglu", "qknorm/rope", "attention",
                                         "deltanet", "moe router", "moe expert", "moe combine", "lm_head", "lainnya"};
static std::unordered_map<const void*, int> g_pso_grp;
static int kernel_group(const char* fn) {
    auto pre = [&](const char* p) { return strncmp(fn, p, strlen(p)) == 0; };
    if (pre("rms_norm")) return G_NORM;
    if (pre("dense_swiglu")) return G_FFN;
    if (pre("qmv_") || pre("qmm_") || pre("q35_qkv_proj") || pre("deltanet_in_proj")) return G_PROJ;
    if (pre("q35_qknorm_rope") || pre("tr_qknorm_rope")) return G_ROPE;
    if (pre("gqa_attention") || pre("attn_split") || pre("attn_merge") || pre("tr_attn_pf")) return G_ATTN;   // attn_split_g*
    if (pre("deltanet_")) return G_DN;
    if (pre("moe_router") || pre("moe_topk")) return G_ROUTER;
    if (pre("moe_swiglu") || pre("moe_down")) return G_EXPERT;
    if (pre("moe_combine")) return G_COMBINE;
    return G_OTHER;
}

static id<MTLComputePipelineState> make_pso(
    id<MTLDevice> dev, id<MTLLibrary> lib, const char* fn, bool add_res = false, bool is_bf16 = false)
{
    NSError* err = nil;
    MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
    [fc setConstantValue:&add_res type:MTLDataTypeBool atIndex:0];
    [fc setConstantValue:&is_bf16 type:MTLDataTypeBool atIndex:1];
    id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:fn] constantValues:fc error:&err];
    if (!f) { fprintf(stderr, "Missing/invalid Metal fn %s: %s\n", fn, [[err localizedDescription] UTF8String]); exit(1); }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:f error:&err];
    if (!pso) { fprintf(stderr, "PSO error %s: %s\n", fn, [[err localizedDescription] UTF8String]); exit(1); }
    g_pso_grp[(__bridge const void*)pso] = kernel_group(fn);
    return pso;
}

// Baris m memverifikasi token SETELAH (riwayat + draft 1..m). Himpunan penalty-nya = REP_WIN token
// terakhir dari (hist ++ batch[1..m]), unik. Dengan himpunan yang SAMA untuk semua baris (versi lama),
// spekulasi + penalty ≠ decode berurutan + penalty. penalty = 1 → tidak aktif.
static RepRowsParams build_rep_rows(const std::vector<int32_t>& hist, const int32_t* batch, int M, int vocab, float pen) {
    RepRowsParams rp{};
    rp.M = M; rp.K_len = vocab; rp.stride = REP_STRIDE; rp.penalty = pen;
    if (!(pen > 0.0f && (pen > 1.0001f || pen < 0.9999f))) return rp;
    for (int m = 0; m < M; ++m) {
        int32_t* row = rp.rows + m * REP_STRIDE;
        const int total = int(hist.size()) + m;
        int n = 0;
        for (int i = std::max(0, total - REP_WIN); i < total; ++i) {
            const int32_t t = (i < int(hist.size())) ? hist[size_t(i)] : batch[1 + i - int(hist.size())];
            if (t < 0 || t >= vocab) continue;
            bool dup = false;
            for (int j = 0; j < n; ++j) if (row[1 + j] == t) { dup = true; break; }
            if (!dup) row[1 + n++] = t;
        }
        row[0] = n;
    }
    return rp;
}
static inline bool rep_active(const RepRowsParams& rp) { return rp.penalty > 0.0f && (rp.penalty > 1.0001f || rp.penalty < 0.9999f); }

// Peluang draft diterima per token, PER ORDE n-gram, sebagai proses geometrik:
//   α = token diterima / (token diterima + penolakan).
// Estimator lama (EMA dari acc/(M−1)) mencatat 5/7 sebagai 0.71 padahal draft ke-6 yang ditolak berarti
// peluang per token ≈ 5/6, dan satu penolakan langsung memangkas k. Di hardcore-on-mac perbaikan ini
// menaikkan mode adaptif 609 → 780 tok/s (Qwen2.5 1.5B, edit).
struct OrderAlpha {
    double A[5] = {0, 0, 0, 0, 0}, R[5] = {0, 0, 0, 0, 0};
    static double prior(int o) { return o <= 1 ? 0.4 : (o == 2 ? 0.6 : 0.85); }
    double alpha(int o) const {
        const double a = (A[o] + 4.0 * prior(o)) / (A[o] + R[o] + 4.0);
        return std::min(0.995, std::max(0.05, a));
    }
    void update(int o, int acc, bool rejected) { A[o] = 0.9 * A[o] + acc; R[o] = 0.9 * R[o] + (rejected ? 1.0 : 0.0); }
    void forget(double f) { for (int o = 0; o < 5; ++o) { A[o] *= f; R[o] *= f; } }
};
// 1.8.4.dev2: estimasi penerimaan dibawa antar-permintaan daemon (lihat engine qwen35 / CATATAN §37).
static OrderAlpha g_daemon_oa;
// 1.8.6.dev1: request dengan "seed" memakai estimasi SEGAR (seperti bench) → jawaban tidak bergantung pada request
// sebelumnya (k draf menentukan ukuran batch verifikasi → urutan penjumlahan float → token nyaris-seri bisa terbalik).
// Tanpa seed: tetap dibawa antar-request demi kecepatan (§37).
static bool g_req_fresh_oa = false;

static inline uint64_t fnv1a(uint64_t h, const void* data, size_t n) {
    const uint8_t* p = (const uint8_t*)data;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

// Kernel mengasumsikan grup kuantisasi 32/64 dan K kelipatan 16 (3-bit: 32). Model di luar itu akan
// menghasilkan teks rusak tanpa error, jadi tolak sejak load.
// Ambang M untuk jalur MMA. 4/2-bit: dekuantisasi bit-trick murah → MMA menang mulai M=4.
// 3/6/8-bit: dekuantisasi generik lebih mahal, biayanya ~tetap per M (M1 Max: 6-bit n4=23.1ms MMA vs 18.6ms qmv,
// n6=22.8ms vs 25.3ms) → MMA baru menang mulai M=6.
static inline int mma_min_m(int bits) { return (bits == 4 || bits == 2) ? 4 : 6; }

static void check_qtensor(const char* name, int bits, int gs, int K, int N) {
    const bool ok = (gs == 32 || gs == 64) && K > 0 && N > 0 && (K % gs) == 0 && (K % (bits == 3 ? 32 : 16)) == 0;
    if (!ok) {
        fprintf(stderr, "✗ Tensor %s tidak didukung (bits=%d gs=%d K=%d N=%d): butuh gs 32/64 dan K kelipatan 16\n",
                name, bits, gs, K, N);
        exit(1);
    }
}

struct TransformerEngine {
    static constexpr int MAX_M = 8;     // batas verifikasi spekulatif (draft ≤ 7)
    // batas chunk prefill: 1.7.3.dev3 128 → 512; 1.8.2.dev19 512 → 2048 (1.7B @8k chunk 128/256/512 = 940/982/1065 tok/s,
    // belum jenuh; mlx prefill_step_size 2048). Hanya buffer yang berskala MAX_P.
    static constexpr int MAX_P = 2048;
    int prefill_chunk = 128;            // --prefill-chunk (1..512); 8 = perilaku lama
    uint64_t model_fp = 0;              // sidik jari model untuk validasi .tstate

    std::vector<MappedFile> mapped_files;
    std::vector<id<MTLBuffer>> fallback_bufs;
    size_t total_mapped_bytes = 0;
    bool scales_bf16 = false;

    int n_layers=0, dim=0, vocab=0, n_heads=0, n_kv_heads=0, head_dim=128, dense_inter=0, max_seq=4096;
    int q_full_dim=0, kv_full_dim=0;
    float rms_eps = 1e-6f;
    std::vector<int32_t> eos_ids;
    std::string arch_name, model_dir;

    QTensor embed, lm_head;
    id<MTLComputePipelineState> pso_bw = nil;
    // Attention decode split-sequence: dipakai bila konteks ≥ attn_split_min (env BIHABA_ATTN_SPLIT=0 → mati)
    id<MTLComputePipelineState> pso_attn_split = nil, pso_attn_merge = nil;
    // 1.8.2.dev10: split decode berbagi K/V antar GT head query (GQA), identik bit; BIHABA_SPLIT_G=0 → per head
    id<MTLComputePipelineState> pso_attn_split_g = nil;
    int split_gt = 0;
    bool split_g = true;
    // 1.8.2.dev6: attention prefill flash kausal (M > MAX_M, pos + M ≥ pf_min). BIHABA_PF_FLASH=0/1, BIHABA_PF_FLASH_MIN.
    id<MTLComputePipelineState> pso_pf_flash = nil;
    id<MTLComputePipelineState> pso_pf_flash_w = nil; bool pf_w = true;   // 1.8.4.dev24: 64 query/TG, HD penuh (hd 64/128); BIHABA_PF_W=0
    bool pf_flash = false;
    // 1.8.4.dev21: ambang 2048 → 1 (semua chunk prefill M > MAX_M). 0.3B (hd64) 512 tok: attention 28.9 → 6.4 ms,
    // prefill 5365 → 7042 tok/s; 1.7B (hd128) 1386 → 1489; ambang 512/128/1 sama; greedy 32/32 identik.
    int pf_min = 1;
    id<MTLBuffer> b_part_ml = nil, b_part_o = nil;
    int attn_split_min = 1024;
    static constexpr int ATTN_MAX_BLK = 32;
    double last_gpu_ms = 0.0;           // durasi GPU command buffer run_step terakhir
    // ─── 1.8.4.dev18: decode greedy berpipa (M = 1). Token tetap di GPU: embedding membaca keluaran argmax langkah
    // sebelumnya dari b_ring; langkah N+1 dikirim sebelum langkah N selesai → celah CPU–GPU (0.3B: 0.42 ms dari 2.70)
    // tertutup. Aman di engine ini: satu-satunya state adalah KV per posisi; langkah ekstra saat berhenti hanya menulis
    // KV di luar panjang valid (cached_ids tidak dicatat) dan tertimpa nanti. BIHABA_PIPE=0 mematikan.
    id<MTLBuffer> b_ring = nil;                  // 2 slot token (offset 0 dan 256)
    id<MTLCommandBuffer> pipe_cb[2] = {nil, nil};
    bool pipe = true, pipe_in = false, pipe_out = false, pipe_nowait = false;
    NSUInteger pipe_in_off = 0, pipe_out_off = 0;
    int pipe_last_slot = 0;
    // Kirim satu langkah greedy M=1: token masuk dari CPU (cpu_tok != nullptr) atau dari slot in_slot; keluaran ke out_slot.
    void pipe_submit(const int32_t* cpu_tok, int in_slot, int pos, int out_slot) {
        static const RepRowsParams rp0{};
        int32_t dummy = 0;
        pipe_in = (cpu_tok == nullptr); pipe_in_off = NSUInteger(in_slot) * 256;
        pipe_out = true; pipe_out_off = NSUInteger(out_slot) * 256; pipe_nowait = true; pipe_last_slot = out_slot;
        run_step_m(cpu_tok ? cpu_tok : &dummy, 1, pos, nullptr, true, rp0);
        pipe_in = pipe_out = pipe_nowait = false;
    }
    int32_t pipe_wait(int slot) {
        id<MTLCommandBuffer> cb = pipe_cb[slot];
        if (cb) {
            if (spin_wait) { while ([cb status] < MTLCommandBufferStatusCompleted) { __asm__ __volatile__("yield"); } }
            else [cb waitUntilCompleted];
            last_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            pipe_cb[slot] = nil;
        }
        return ((const int32_t*)((const char*)[b_ring contents] + size_t(slot) * 256))[0];
    }

    // ─── Fase 0: instrumen overhead (ovh_mode=0 di luar bench_overhead → jalur produksi tidak berubah) ───
    //   ovh_mode 1: semua kernel diganti null_kernel (grid, buffer, barrier sama) → sisa = biaya dispatch+barrier
    //   ovh_mode 2: seperti 1 tetapi barrier dilewati → sisa = biaya dispatch saja
    int ovh_mode = 0;
    id<MTLComputePipelineState> pso_null = nil;
    long n_disp = 0, n_bar = 0;         // penghitung kumulatif (dibaca oleh bench_overhead)
    double last_enc_ms = 0.0;           // waktu CPU: awal run_step_m → tepat sebelum commit
    //   ovh_mode 3: kernel ASLI tanpa barrier (output salah; hanya waktu) → a−e = biaya barrier nyata termasuk drain
    //   ovh_mode 4: hanya kelompok ovh_grp yang dikosongkan → a−f = biaya kelompok itu
    int ovh_grp = -1;
    bool ovh_count = false, cur_head = false;
    long n_disp_grp[G_N] = {0};
    inline void set_pso(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p) {
        ++n_disp;
        if (ovh_mode == 0 && !ovh_count) { [e setComputePipelineState:p]; return; }   // jalur produksi
        int g = G_OTHER;
        if (cur_head) g = G_HEAD;
        else { auto it = g_pso_grp.find((__bridge const void*)p); if (it != g_pso_grp.end()) g = it->second; }
        ++n_disp_grp[g];
        const bool nul = ovh_mode == 1 || ovh_mode == 2 || (ovh_mode == 4 && g == ovh_grp);
        [e setComputePipelineState:(nul ? pso_null : p)];
    }

    // ─── Roofline: byte yang WAJIB dibaca per token decode vs bandwidth memori terukur ───
    static double qt_bytes(const QTensor& q) {
        if (q.N <= 0 || q.K <= 0) return 0.0;
        return double(q.N) * double(q.K) * q.bits / 8.0 + 2.0 * double(q.N) * double(q.K >> q.gs_shift) * 2.0;
    }
    double probe_bandwidth_gbs() {
        if (!pso_bw) return 0.0;
        const NSUInteger bytes = NSUInteger(1) << 30;            // 1 GiB: jauh lebih besar dari SLC
        id<MTLBuffer> src = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        const uint32_t threads = 64 * 1024;
        id<MTLBuffer> out = [dev newBufferWithLength:threads * sizeof(float) options:MTLResourceStorageModePrivate];
        if (!src || !out) return 0.0;
        const uint32_t n4 = uint32_t(bytes / 16);
        double best = 1e30;
        for (int it = 0; it < 6; ++it) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pso_bw];
            [e setBuffer:src offset:0 atIndex:0];
            [e setBuffer:out offset:0 atIndex:1];
            [e setBytes:&n4 length:sizeof(n4) atIndex:2];
            [e dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e endEncoding];
            [cb commit]; [cb waitUntilCompleted];
            const double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            if (it > 0 && ms > 0 && ms < best) best = ms;           // iterasi 0 = pemanasan
        }
        return best < 1e29 ? double(bytes) / (best * 1e6) : 0.0;
    }

    double decode_bytes_per_token(int pos) const {
        double b = qt_bytes(lm_head);
        for (int l = 0; l < n_layers; ++l) {
            const LayerMeta& L = layers[size_t(l)];
            b += qt_bytes(L.q) + qt_bytes(L.k) + qt_bytes(L.v) + qt_bytes(L.o);
            b += qt_bytes(L.gate) + qt_bytes(L.up) + qt_bytes(L.down);
            b += double(pos) * n_kv_heads * head_dim * 2.0 * 2.0;
        }
        return b;
    }
    BufSlice cos_s, sin_s, fnorm_s, zero_dummy;
    std::vector<LayerMeta> layers;

    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;

    id<MTLComputePipelineState> pso_embed=nil, pso_rms=nil, pso_rep=nil, pso_argmax=nil, pso_topk64=nil;
    // 1.8.5.dev5: injeksi embedding audio (Qwen3-ASR): baris pids [audio_p0, audio_p0 + audio_n) diganti b_audio saat prefill
    id<MTLComputePipelineState> pso_copy_h = nil; id<MTLBuffer> b_audio = nil; int audio_p0 = -1, audio_n = 0;
    // 1.8.5.dev6: bobot BF16 polos (bits = 16)
    bool has_dense = false;
    id<MTLComputePipelineState> pso_dmv[4][2] = {{nil, nil}, {nil, nil}, {nil, nil}, {nil, nil}}, pso_dmm[2] = {nil, nil};
    id<MTLComputePipelineState> pso_embed_bf16 = nil, pso_silu_mul = nil;
    // 1.8.6.dev2: kartu Bihaba Modular (lora.h). Kartu dimuat dengan --card; tanpa kartu, jalur ini tidak tersentuh.
    id<MTLComputePipelineState> pso_lora_down = nil, pso_lora_up = nil;
    std::vector<LoraCard> cards;
    // Kartu aktif untuk request ini (field "cards"). mult = scale·α. lora_sig = sidik set aktif (0 = tanpa kartu):
    // KV live (live_sig) dan ram_snap (snap_sig) hanya dipakai ulang bila dihitung dengan set kartu yang SAMA.
    struct LoraActive { int card; float mult; };
    std::vector<LoraActive> lora_act;
    std::vector<uint8_t> lora_layer_on;
    uint64_t lora_sig = 0, live_sig = 0, snap_sig = 0;
    id<MTLBuffer> b_lora_t = nil;  // MAX_P × lora_lt float
    int lora_lt = 0, lora_rsum = 0;
    std::vector<id<MTLBuffer>> merged_bufs;
    // P4 (terfusi, decode M ≤ MAX_M, base bf16): A transposed + B gabungan semua kartu termuat per layer; kartu tidak
    // aktif → mult 0. BIHABA_LORA_FUSE=0 → jalur P3 (tidak terfusi) untuk banding.
    struct LoraFused { id<MTLBuffer> At_qkv = nil, At_o = nil, At_gu = nil, At_d = nil; id<MTLBuffer> B[LK_N] = {}; bool ok = false; };
    std::vector<LoraFused> lora_fused;
    std::vector<float> lora_mult;      // panjang lora_rsum: scale·α kartu aktif, 0 untuk yang tidak aktif
    bool lora_fuse = true;
    id<MTLComputePipelineState> pso_rms_lora = nil, pso_silu_lora = nil, pso_down_t = nil, pso_dmv_lora[4][2] = {};
    id<MTLBuffer> b_dg = nil, b_du = nil;
    id<MTLComputePipelineState> pso_qmv1[9], pso_qmv1_add[9];
    id<MTLComputePipelineState> pso_qmvm[9], pso_qmvm_add[9], pso_sw[9];
    id<MTLComputePipelineState> pso_sw1[9] = {nil};   // 1.7.0.dev6: SwiGLU M=1 skalar (env BIHABA_SW1=0 → kernel lama)
    bool use_sw1 = true;
    id<MTLComputePipelineState> pso_qmm4_mma8=nil, pso_qmm4_mma8_add=nil, pso_qmm2_mma8=nil, pso_qmm2_mma8_add=nil;
    id<MTLComputePipelineState> pso_sw4_mma8=nil, pso_sw2_mma8=nil;
    // MMA generik per bit-width: [bits][0=mma8,1=mmaP][add_res] dan swiglu [bits][mma8/mmaP]. nil = tidak ada.
    id<MTLComputePipelineState> pso_mm[9][2][2] = {}, pso_swm[9][2] = {};
    // 1.7.3.dev6: GEMM prefill tile 64 token (4-bit & 6-bit, dari qwen35 1.7.3.dev5); env BIHABA_GEMM64=0 → kernel lama
    id<MTLComputePipelineState> pso_mm64[9][2] = {}, pso_swm64[9] = {};
    bool gemm64 = true;
    // 1.7.5: tunggu command buffer dengan spin (sama dengan engine qwen35); env BIHABA_SPIN_WAIT=0 → waitUntilCompleted
    bool spin_wait = true;
    id<MTLComputePipelineState> pso_qmm4_mmaP=nil, pso_qmm4_mmaP_add=nil, pso_qmm2_mmaP=nil, pso_qmm2_mmaP_add=nil;
    id<MTLComputePipelineState> pso_sw4_mmaP=nil, pso_sw2_mmaP=nil;
    id<MTLComputePipelineState> pso_qk_rope=nil, pso_gqa=nil;

    id<MTLBuffer> b_tok=nil, b_x=nil, b_xn=nil;
    id<MTLBuffer> b_q=nil, b_k=nil, b_v=nil, b_att=nil, b_dense_h=nil;
    id<MTLBuffer> b_logits=nil, b_out_tok=nil, b_top64_ids=nil, b_top64_vals=nil, b_top64_flag=nil;
    // 1.8.4.dev15: argmax dua tahap (BIHABA_ARGMAX2=0 → argmax_full satu threadgroup)
    id<MTLComputePipelineState> pso_am1=nil, pso_am2=nil; id<MTLBuffer> b_am_v=nil, b_am_i=nil; int am_chunks = 0; bool argmax2 = true;
    // 1.8.4.dev16: top-64 dua tahap untuk sampling (BIHABA_TOPK2=0 → topk_logits_64 satu threadgroup)
    id<MTLComputePipelineState> pso_tk1=nil, pso_tk2=nil; id<MTLBuffer> b_tk_v=nil, b_tk_i=nil, b_tk_ev=nil; int tk_chunks = 0; bool topk2 = true;

    std::vector<id<MTLBuffer>> k_caches, v_caches;
    std::vector<int32_t> cached_ids;
    StateSnapshot ram_snap;

    bool is_eos(int32_t t) const {
        for (int32_t e : eos_ids) if (t == e) return true;
        return false;
    }

    ~TransformerEngine() {
        for (auto& mf : mapped_files) {
            if (mf.mapped && mf.mapped != MAP_FAILED) munmap(mf.mapped, mf.fsize);
            if (mf.fd >= 0) close(mf.fd);
        }
    }

    bool mmap_file_mtl(const std::string& fpath, bool willneed, MappedFile& out_mf) {
        out_mf.fd = open(fpath.c_str(), O_RDONLY);
        if (out_mf.fd < 0) { perror(("open " + fpath).c_str()); return false; }
        struct stat st; fstat(out_mf.fd, &st);
        out_mf.fsize = size_t(st.st_size);
        size_t pg = size_t(getpagesize());
        out_mf.map_len = (out_mf.fsize + pg - 1) & ~(pg - 1);
        out_mf.mapped = mmap(nullptr, out_mf.fsize, PROT_READ, MAP_PRIVATE, out_mf.fd, 0);
        if (out_mf.mapped == MAP_FAILED) { perror(("mmap " + fpath).c_str()); return false; }
        madvise(out_mf.mapped, out_mf.fsize, willneed ? MADV_WILLNEED : MADV_NORMAL);
        out_mf.mtl_buf = [dev newBufferWithBytesNoCopy:out_mf.mapped length:out_mf.map_len
                                              options:MTLResourceStorageModeShared deallocator:nil];
        if (!out_mf.mtl_buf) { fprintf(stderr, "newBufferWithBytesNoCopy failed on %s\n", fpath.c_str()); return false; }
        total_mapped_bytes += out_mf.fsize;
        return true;
    }

    bool load(const std::string& dir_path, bool force_willneed = false, int req_max_seq = 4096) {
        auto t0 = std::chrono::high_resolution_clock::now();
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        model_dir = dir_path;
        max_seq = req_max_seq;

        auto read_json = [&](const std::string& rel) -> NSDictionary* {
            NSString* p = [NSString stringWithUTF8String:(dir_path + "/" + rel).c_str()];
            NSData* d = [NSData dataWithContentsOfFile:p];
            if (!d) return nil;
            return [NSJSONSerialization JSONObjectWithData:d options:0 error:nil];
        };

        NSDictionary* cfg = read_json("config.json");
        if (NSData* cfg_raw = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:(dir_path + "/config.json").c_str()]])
            model_fp = fnv1a(1469598103934665603ULL, [cfg_raw bytes], [cfg_raw length]);
        if (!cfg) { fprintf(stderr, "Cannot read %s/config.json\n", dir_path.c_str()); return false; }
        NSDictionary* tc = cfg[@"text_config"] ?: (cfg[@"thinker_config"][@"text_config"] ?: cfg);   // 1.8.5: Qwen3-ASR (thinker)

        arch_name   = tc[@"model_type"] ? [tc[@"model_type"] UTF8String] : "transformer";
        n_layers    = [tc[@"num_hidden_layers"] intValue];
        dim         = [tc[@"hidden_size"] intValue];
        vocab       = [tc[@"vocab_size"] intValue];
        rms_eps     = tc[@"rms_norm_eps"] ? [tc[@"rms_norm_eps"] floatValue] : 1e-6f;
        n_heads     = [tc[@"num_attention_heads"] intValue];
        n_kv_heads  = tc[@"num_key_value_heads"] ? [tc[@"num_key_value_heads"] intValue] : n_heads;
        head_dim    = tc[@"head_dim"] ? [tc[@"head_dim"] intValue] : (dim / n_heads);
        {   // Konteks di atas panjang latih model (tanpa rope_scaling) → output rusak tanpa error. Batasi di sini;
            // daemon lalu menolak percakapan yang terlalu panjang dengan pesan jelas. Override: BIHABA_IGNORE_MAX_POS=1
            const int mpe = tc[@"max_position_embeddings"] ? [tc[@"max_position_embeddings"] intValue] : 0;
            const bool scaled = [tc[@"rope_scaling"] isKindOfClass:[NSDictionary class]];
            if (mpe >= 64 && !scaled && max_seq > mpe && !getenv("BIHABA_IGNORE_MAX_POS")) {
                fprintf(stderr, "  [note] --max-seq %d > panjang latih model (max_position_embeddings=%d) → dibatasi ke %d\n",
                        max_seq, mpe, mpe);
                max_seq = mpe;
            }
        }
        dense_inter = [tc[@"intermediate_size"] intValue];
        q_full_dim  = n_heads * head_dim;
        kv_full_dim = n_kv_heads * head_dim;

        if (head_dim != 64 && head_dim != 128 && head_dim != 256) {
            fprintf(stderr, "Unsupported head_dim=%d (supported: 64, 128, 256)\n", head_dim);
            return false;
        }

        auto add_eos = [&](id val) {
            if ([val isKindOfClass:[NSArray class]]) {
                for (NSNumber* n in (NSArray*)val) {
                    int32_t v = [n intValue];
                    if (std::find(eos_ids.begin(), eos_ids.end(), v) == eos_ids.end()) eos_ids.push_back(v);
                }
            } else if ([val isKindOfClass:[NSNumber class]]) {
                int32_t v = [(NSNumber*)val intValue];
                if (std::find(eos_ids.begin(), eos_ids.end(), v) == eos_ids.end()) eos_ids.push_back(v);
            }
        };
        add_eos(cfg[@"eos_token_id"]); add_eos(tc[@"eos_token_id"]);
        if (NSDictionary* gc = read_json("generation_config.json")) add_eos(gc[@"eos_token_id"]);
        if (NSDictionary* tj = read_json("tokenizer.json")) {
            for (NSDictionary* at in tj[@"added_tokens"]) {
                NSString* c = at[@"content"];
                if ([c isEqualToString:@"<|im_end|>"] || [c isEqualToString:@"<|endoftext|>"] || [c isEqualToString:@"<|eot_id|>"])
                    add_eos(at[@"id"]);
            }
        }
        if (eos_ids.empty()) eos_ids = {151645, 151643, 128009};

        NSDictionary* idx = read_json("model.safetensors.index.json");
        NSDictionary* wmap = nil;
        std::unordered_map<std::string, int> shard_idx_map;

        auto open_shard = [&](const std::string& fname) -> int {
            auto it = shard_idx_map.find(fname);
            if (it != shard_idx_map.end()) return it->second;
            MappedFile mf;
            if (!mmap_file_mtl(dir_path + "/" + fname, force_willneed, mf)) exit(1);
            uint64_t hlen = 0; memcpy(&hlen, mf.mapped, 8);
            mf.data_off = 8 + hlen;
            NSData* hdata = [NSData dataWithBytesNoCopy:(uint8_t*)mf.mapped + 8 length:hlen freeWhenDone:NO];
            mf.header = [NSJSONSerialization JSONObjectWithData:hdata options:0 error:nil];
            if (!mf.header) { fprintf(stderr, "Bad safetensors header in %s\n", fname.c_str()); exit(1); }
            int id_i = int(mapped_files.size());
            mapped_files.push_back(mf);
            shard_idx_map[fname] = id_i;
            return id_i;
        };

        if (idx && idx[@"weight_map"]) {
            wmap = idx[@"weight_map"];
        } else {
            int s0 = open_shard("model.safetensors");
            NSMutableDictionary* m = [NSMutableDictionary new];
            for (NSString* k in mapped_files[s0].header) {
                if (![k isEqualToString:@"__metadata__"]) m[k] = @"model.safetensors";
            }
            wmap = m;
        }

        auto has_key = [&](const std::string& k) -> bool {
            return wmap[[NSString stringWithUTF8String:k.c_str()]] != nil;
        };
        std::string pfx = has_key("language_model.model.norm.weight") ? "language_model."
                        : (has_key("thinker.model.norm.weight") ? "thinker." : "");   // 1.8.5: Qwen3-ASR resmi
        // Awalan bobot model bahasa. Qwen3-VL (mis. text encoder Mage-Flow, MLX): "model.language_model.*", lm_head di akar.
        // Krea 2 (MLX Qwen3VLModel): "language_model.*" tanpa ".model." di tengah.
        const std::string mpx = has_key("model.language_model.norm.weight") ? "model.language_model."
                              : (pfx.empty() && has_key("language_model.norm.weight")) ? "language_model." : pfx + "model.";

        struct RawRef { int shard; uint64_t off, len; std::string dtype; std::vector<int64_t> shape; };
        auto find_tensor = [&](const std::string& k) -> RawRef {
            NSString* nk = [NSString stringWithUTF8String:k.c_str()];
            NSString* fn = wmap[nk];
            if (!fn) { fprintf(stderr, "Missing safetensors key: %s\n", k.c_str()); exit(1); }
            int si = open_shard([fn UTF8String]);
            NSDictionary* info = mapped_files[si].header[nk];
            NSArray* offs = info[@"data_offsets"];
            uint64_t s = [offs[0] unsignedLongLongValue], e = [offs[1] unsignedLongLongValue];
            RawRef r{si, mapped_files[si].data_off + s, e - s, [info[@"dtype"] UTF8String], {}};
            for (NSNumber* d in info[@"shape"]) r.shape.push_back([d longLongValue]);
            return r;
        };

        std::vector<uint8_t> small_blob(256, 0);  // offset 0 = 256-byte zero dummy!
        auto append_small = [&](const void* src, size_t nbytes) -> uint64_t {
            size_t cur = (small_blob.size() + 255) & ~size_t(255);
            small_blob.resize(cur + nbytes);
            memcpy(small_blob.data() + cur, src, nbytes);
            return uint64_t(cur);
        };

        auto load_small_f16 = [&](const std::string& k) -> uint64_t {
            RawRef r = find_tensor(k);
            const uint8_t* ptr = (const uint8_t*)mapped_files[r.shard].mapped + r.off;
            size_t n = 1; for (auto d : r.shape) n *= size_t(d);
            std::vector<uint16_t> out(n);
            if (r.dtype == "F16") memcpy(out.data(), ptr, n * 2);
            else if (r.dtype == "BF16") {
                const uint16_t* p16 = (const uint16_t*)ptr;
                for (size_t i = 0; i < n; ++i) out[i] = f32_to_f16_bits(bf16_to_f32(p16[i]));
            } else {
                const float* pf = (const float*)ptr;
                for (size_t i = 0; i < n; ++i) out[i] = f32_to_f16_bits(pf[i]);
            }
            return append_small(out.data(), n * 2);
        };

        // Full Split-Half RoPE (supports Standard, Llama-3 frequency scaling, and YaRN!)
        double theta = tc[@"rope_theta"] ? [tc[@"rope_theta"] doubleValue] : 1000000.0;
        // transformers >= 4.57 menulis rope_theta di dalam "rope_parameters" (mis. text encoder Krea 2)
        if (!tc[@"rope_theta"] && [tc[@"rope_parameters"] isKindOfClass:[NSDictionary class]] && tc[@"rope_parameters"][@"rope_theta"])
            theta = [tc[@"rope_parameters"][@"rope_theta"] doubleValue];
        int half_r = head_dim / 2;
        std::vector<double> inv_freq(half_r);
        for (int i = 0; i < half_r; ++i) inv_freq[i] = 1.0 / std::pow(theta, double(2 * i) / double(head_dim));
        double mscale = 1.0;

        NSDictionary* rs_cfg = tc[@"rope_scaling"];
        if (rs_cfg && [rs_cfg isKindOfClass:[NSDictionary class]]) {
            NSString* rtype = rs_cfg[@"rope_type"] ?: rs_cfg[@"type"];
            if (rtype && [rtype isEqualToString:@"llama3"]) {
                double factor = rs_cfg[@"factor"] ? [rs_cfg[@"factor"] doubleValue] : 8.0;
                double low_f  = rs_cfg[@"low_freq_factor"]  ? [rs_cfg[@"low_freq_factor"] doubleValue]  : 1.0;
                double high_f = rs_cfg[@"high_freq_factor"] ? [rs_cfg[@"high_freq_factor"] doubleValue] : 4.0;
                double old_ctx = rs_cfg[@"original_max_position_embeddings"] ? [rs_cfg[@"original_max_position_embeddings"] doubleValue] : 8192.0;
                double low_w = old_ctx / low_f, high_w = old_ctx / high_f;
                for (int i = 0; i < half_r; ++i) {
                    double wlen = 2.0 * M_PI / inv_freq[i];
                    if (wlen > low_w) inv_freq[i] /= factor;
                    else if (wlen >= high_w) {
                        double sm = (old_ctx / wlen - low_f) / (high_f - low_f);
                        inv_freq[i] = (1.0 - sm) * inv_freq[i] / factor + sm * inv_freq[i];
                    }
                }
            }
        }
        std::vector<uint16_t> cos_f16(size_t(max_seq) * half_r), sin_f16(size_t(max_seq) * half_r);
        for (int p_i = 0; p_i < max_seq; ++p_i) {
            for (int j = 0; j < half_r; ++j) {
                double f = double(p_i) * inv_freq[j];
                cos_f16[size_t(p_i) * half_r + j] = f32_to_f16_bits(float(std::cos(f) * mscale));
                sin_f16[size_t(p_i) * half_r + j] = f32_to_f16_bits(float(std::sin(f) * mscale));
            }
        }
        uint64_t cos_off_sm = append_small(cos_f16.data(), cos_f16.size() * 2);
        uint64_t sin_off_sm = append_small(sin_f16.data(), sin_f16.size() * 2);
        uint64_t fn_off_sm  = load_small_f16(mpx + "norm.weight");

        int misaligned_copies = 0;
        auto bind_zero_copy = [&](const RawRef& r, size_t req_align) -> BufSlice {
            if ((r.off % req_align) == 0) return {mapped_files[r.shard].mtl_buf, r.off};
            misaligned_copies++;
            id<MTLBuffer> fb = [dev newBufferWithBytes:(const uint8_t*)mapped_files[r.shard].mapped + r.off
                                                length:r.len options:MTLResourceStorageModeShared];
            fallback_bufs.push_back(fb);
            return {fb, 0};
        };

        bool dtype_detected = false;
        auto qt_from_st = [&](const std::string& st_pfx, int K_expect) -> QTensor {
            if (!has_key(st_pfx + ".scales")) {   // 1.8.5.dev6: bobot BF16 polos (zero-copy), bits = 16
                RawRef rw = find_tensor(st_pfx + ".weight");
                if (rw.dtype != "BF16" || rw.shape.size() != 2 || int(rw.shape[1]) != K_expect) {
                    fprintf(stderr, "Tensor dense %s: harus BF16 [N, %d] (dapat %s)\n", st_pfx.c_str(), K_expect, rw.dtype.c_str()); exit(1);
                }
                BufSlice sw = bind_zero_copy(rw, 16);
                has_dense = true;
                return QTensor{sw.buf, sw.buf, sw.buf, sw.off, sw.off, sw.off, 16, 0, 31, int(rw.shape[0]), K_expect};
            }
            RawRef rw = find_tensor(st_pfx + ".weight");
            RawRef rs = find_tensor(st_pfx + ".scales");
            RawRef rb = find_tensor(st_pfx + ".biases");
            if (!dtype_detected) { scales_bf16 = (rs.dtype == "BF16"); dtype_detected = true; }
            int kw = int(rw.shape.back()), kg = int(rs.shape.back());
            int N  = int(rw.shape[rw.shape.size() - 2]);
            int gs = (kg > 0) ? K_expect / kg : 0;
            int bits = (kw * 32) / K_expect;
            check_qtensor(st_pfx.c_str(), bits, (kg > 0 && K_expect % kg == 0) ? gs : 0, K_expect, N);
            if (bits != 2 && bits != 3 && bits != 4 && bits != 6 && bits != 8) {
                fprintf(stderr, "Unsupported bits=%d for %s\n", bits, st_pfx.c_str()); exit(1);
            }
            BufSlice sw = bind_zero_copy(rw, 4), ss = bind_zero_copy(rs, 2), sb = bind_zero_copy(rb, 2);
            return QTensor{sw.buf, ss.buf, sb.buf, sw.off, ss.off, sb.off, bits, gs, (gs == 32) ? 5 : 6, N, K_expect};
        };

        embed   = qt_from_st(mpx + "embed_tokens", dim);
        lm_head = has_key(pfx + "lm_head.weight") ? qt_from_st(pfx + "lm_head", dim) : embed;

        struct SmallRef { BufSlice* dst; uint64_t off; };
        std::vector<SmallRef> small_refs;
        small_refs.push_back({&zero_dummy, 0});
        small_refs.push_back({&cos_s, cos_off_sm});
        small_refs.push_back({&sin_s, sin_off_sm});
        small_refs.push_back({&fnorm_s, fn_off_sm});

        layers.resize(n_layers);
        for (int i = 0; i < n_layers; ++i) {
            std::string sp = mpx + "layers." + std::to_string(i);
            std::string sa = sp + ".self_attn", mp = sp + ".mlp";
            auto& L = layers[i];
            small_refs.push_back({&L.in_norm,   load_small_f16(sp + ".input_layernorm.weight")});
            small_refs.push_back({&L.post_norm, load_small_f16(sp + ".post_attention_layernorm.weight")});
            L.q = qt_from_st(sa + ".q_proj", dim);
            L.k = qt_from_st(sa + ".k_proj", dim);
            L.v = qt_from_st(sa + ".v_proj", dim);
            L.o = qt_from_st(sa + ".o_proj", q_full_dim);

            L.has_qk_norm = has_key(sa + ".q_norm.weight") && has_key(sa + ".k_norm.weight");
            small_refs.push_back({&L.q_norm, L.has_qk_norm ? load_small_f16(sa + ".q_norm.weight") : 0});
            small_refs.push_back({&L.k_norm, L.has_qk_norm ? load_small_f16(sa + ".k_norm.weight") : 0});

            L.has_qkv_bias = has_key(sa + ".q_proj.bias") && has_key(sa + ".k_proj.bias") && has_key(sa + ".v_proj.bias");
            small_refs.push_back({&L.q_bias, L.has_qkv_bias ? load_small_f16(sa + ".q_proj.bias") : 0});
            small_refs.push_back({&L.k_bias, L.has_qkv_bias ? load_small_f16(sa + ".k_proj.bias") : 0});
            small_refs.push_back({&L.v_bias, L.has_qkv_bias ? load_small_f16(sa + ".v_proj.bias") : 0});

            L.gate = qt_from_st(mp + ".gate_proj", dim);
            L.up   = qt_from_st(mp + ".up_proj",   dim);
            L.down = qt_from_st(mp + ".down_proj", dense_inter);
        }

        id<MTLBuffer> small_buf = [dev newBufferWithBytes:small_blob.data() length:small_blob.size() options:MTLResourceStorageModeShared];
        fallback_bufs.push_back(small_buf);
        for (auto& sr : small_refs) { sr.dst->buf = small_buf; sr.dst->off = sr.off; }

        if (misaligned_copies > 0) {
            fprintf(stderr, "  [note] %d tensors copied for alignment (run `bihaba-serve align` for instant ~50ms boot)\n", misaligned_copies);
        }

        // Locate transformer kernels.metal relative to binary or BIHABA_SHADER_DIR
        auto try_read = [](const std::string& p) -> NSString* {
            if (p.empty()) return nil;
            return [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:p.c_str()] encoding:NSUTF8StringEncoding error:nil];
        };
        NSString* shaderSrc = nil;
        if (const char* env_dir = getenv("BIHABA_SHADER_DIR")) {
            shaderSrc = try_read(std::string(env_dir) + "/transformer_kernels.metal");
            if (!shaderSrc) shaderSrc = try_read(std::string(env_dir) + "/kernels.metal");
        }
        if (!shaderSrc) {
            char exe_buf[4096]; uint32_t exe_sz = sizeof(exe_buf);
            if (_NSGetExecutablePath(exe_buf, &exe_sz) == 0) {
                char real_buf[4096];
                const char* resolved = realpath(exe_buf, real_buf) ? real_buf : exe_buf;
                std::string exe_dir = dirname(const_cast<char*>(resolved));
                shaderSrc = try_read(exe_dir + "/transformer_kernels.metal");
                if (!shaderSrc) shaderSrc = try_read(exe_dir + "/../engines/transformer/kernels.metal");
                if (!shaderSrc) shaderSrc = try_read(exe_dir + "/../share/bihaba-serve/transformer_kernels.metal");
            }
        }
        if (!shaderSrc) shaderSrc = try_read("engines/transformer/kernels.metal");
        if (!shaderSrc) { fprintf(stderr, "Cannot locate transformer kernels.metal\n"); return false; }

        NSError* serr = nil;
        MTLCompileOptions* opts = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) { opts.mathMode = MTLMathModeFast; }
        id<MTLLibrary> lib = [dev newLibraryWithSource:shaderSrc options:opts error:&serr];
        if (!lib) { fprintf(stderr, "Shader compile error:\n%s\n", [[serr localizedDescription] UTF8String]); return false; }

        if (head_dim != 64 && head_dim != 128 && head_dim != 256) { fprintf(stderr, "✗ head_dim %d tidak didukung (64/128/256)\n", head_dim); return false; }
        if (n_kv_heads <= 0 || n_heads % n_kv_heads) { fprintf(stderr, "✗ num_attention_heads harus kelipatan num_key_value_heads\n"); return false; }
        if (dim % 16) { fprintf(stderr, "✗ hidden_size harus kelipatan 16\n"); return false; }

        const bool bf = scales_bf16;
        pso_embed         = make_pso(dev, lib, "embed_lookup_q",          false, bf);
        pso_copy_h        = make_pso(dev, lib, "copy_half",               false, bf);
        if (has_dense) {
            const char* mmn[4] = {"1", "2", "4", "8"};
            for (int i = 0; i < 4; ++i) {
                pso_dmv[i][0] = make_pso(dev, lib, (std::string("dmv_bf16_") + mmn[i]).c_str(), false, bf);
                pso_dmv[i][1] = make_pso(dev, lib, (std::string("dmv_bf16_") + mmn[i] + "_add").c_str(), false, bf);
            }
            pso_dmm[0] = make_pso(dev, lib, "dmm_bf16", false, bf); pso_dmm[1] = make_pso(dev, lib, "dmm_bf16_add", false, bf);
            pso_embed_bf16 = make_pso(dev, lib, "embed_lookup_bf16", false, bf);
        }
        pso_silu_mul      = make_pso(dev, lib, "silu_mul", false, bf);   // juga jalur kartu pada base terkuantisasi
        pso_rms           = make_pso(dev, lib, "rms_norm",                false, bf);
        pso_lora_down     = make_pso(dev, lib, "lora_down",               false, bf);
        pso_lora_up       = make_pso(dev, lib, "lora_up_add",             false, bf);
        pso_rms_lora      = make_pso(dev, lib, "rms_norm_lora",           false, bf);
        pso_silu_lora     = make_pso(dev, lib, "silu_mul_lora",           false, bf);
        pso_down_t        = make_pso(dev, lib, "lora_down_t",             false, bf);
        {   const char* mmn[4] = {"1", "2", "4", "8"};
            for (int i = 0; i < 4; ++i) {
                pso_dmv_lora[i][0] = make_pso(dev, lib, (std::string("dmv_bf16_lora_") + mmn[i]).c_str(), false, bf);
                pso_dmv_lora[i][1] = make_pso(dev, lib, (std::string("dmv_bf16_lora_") + mmn[i] + "_add").c_str(), false, bf);
            }
        }
        pso_null          = make_pso(dev, lib, "null_kernel",             false, bf);
        pso_rep           = make_pso(dev, lib, "apply_rep_penalty_rows",  false, bf);
        pso_qmm4_mmaP     = make_pso(dev, lib, "qmm_4b_mmaP",             false, bf);
        pso_qmm4_mmaP_add = make_pso(dev, lib, "qmm_4b_mmaP",             true,  bf);
        pso_qmm2_mmaP     = make_pso(dev, lib, "qmm_2b_mmaP",             false, bf);
        pso_qmm2_mmaP_add = make_pso(dev, lib, "qmm_2b_mmaP",             true,  bf);
        pso_sw4_mmaP      = make_pso(dev, lib, "dense_swiglu_4b_mmaP",    false, bf);
        pso_sw2_mmaP      = make_pso(dev, lib, "dense_swiglu_2b_mmaP",    false, bf);
        pso_argmax        = make_pso(dev, lib, "argmax_full",             false, bf);
        pso_am1           = make_pso(dev, lib, "argmax_p1",               false, bf);
        pso_am2           = make_pso(dev, lib, "argmax_p2",               false, bf);
        if (const char* av = getenv("BIHABA_ARGMAX2")) argmax2 = atoi(av) != 0;
        pso_tk1           = make_pso(dev, lib, "topk64_p1",               false, bf);
        pso_tk2           = make_pso(dev, lib, "topk64_p2",               false, bf);
        if (const char* tv = getenv("BIHABA_TOPK2")) topk2 = atoi(tv) != 0;
        pso_bw            = make_pso(dev, lib, "bw_probe",                false, bf);
        {
            const char* sn = head_dim == 64 ? "attn_split_64" : (head_dim == 128 ? "attn_split_128" : "attn_split_256");
            const char* mn = head_dim == 64 ? "attn_merge_64" : (head_dim == 128 ? "attn_merge_128" : "attn_merge_256");
            pso_attn_split = make_pso(dev, lib, sn, false, bf);
            pso_attn_merge = make_pso(dev, lib, mn, false, bf);
            {
                const int G = n_kv_heads > 0 ? n_heads / n_kv_heads : 1;
                split_gt = (head_dim <= 128 && G % 4 == 0) ? 4 : (G % 2 == 0 ? 2 : 0);
                if (split_gt) {
                    char nm[64]; snprintf(nm, sizeof(nm), "attn_split_g%d_%d", split_gt, head_dim);
                    pso_attn_split_g = make_pso(dev, lib, nm, false, bf);
                }
                if (const char* sg = getenv("BIHABA_SPLIT_G")) split_g = atoi(sg) != 0;
                if (!pso_attn_split_g) split_g = false;
            }
            const char* fn = head_dim == 64 ? "tr_attn_pf_flash_64" : (head_dim == 128 ? "tr_attn_pf_flash_128" : "tr_attn_pf_flash_256");
            pso_pf_flash = make_pso(dev, lib, fn, false, bf);
            pf_flash = pso_pf_flash != nil;
            // dev25: hanya hd64. Terukur 8k: 0.3B (hd64) 4533 → 4950 tok/s; 1.7B (hd128) 1153 → 1016 (rugi) → hd128 kernel lama.
            if (head_dim == 64) pso_pf_flash_w = make_pso(dev, lib, "tr_attn_pf_flash_w_64", false, bf);
            if (const char* pw = getenv("BIHABA_PF_W")) pf_w = atoi(pw) != 0;
            if (!pso_pf_flash_w) pf_w = false;
            if (const char* pf = getenv("BIHABA_PF_FLASH")) pf_flash = atoi(pf) != 0 && pso_pf_flash;
            if (const char* pm = getenv("BIHABA_PF_FLASH_MIN")) pf_min = std::max(0, atoi(pm));
        }
        if (const char* sv = getenv("BIHABA_SW1")) use_sw1 = atoi(sv) != 0;
        if (const char* av = getenv("BIHABA_ATTN_SPLIT")) { const int v = atoi(av); attn_split_min = v <= 0 ? (1 << 30) : v; }
        pso_topk64        = make_pso(dev, lib, "topk_logits_64",          false, bf);
        pso_qmm4_mma8     = make_pso(dev, lib, "qmm_4b_mma8",             false, bf);
        pso_qmm4_mma8_add = make_pso(dev, lib, "qmm_4b_mma8",             true,  bf);
        pso_qmm2_mma8     = make_pso(dev, lib, "qmm_2b_mma8",             false, bf);
        pso_qmm2_mma8_add = make_pso(dev, lib, "qmm_2b_mma8",             true,  bf);
        pso_sw4_mma8      = make_pso(dev, lib, "dense_swiglu_4b_mma8",    false, bf);
        pso_sw2_mma8      = make_pso(dev, lib, "dense_swiglu_2b_mma8",    false, bf);
        for (int bb : {2, 3, 4, 6, 8}) {
            for (int P = 0; P < 2; ++P) {
                char qn[48], sn[48];
                // P=1 (prefill, M>8): kernel GEMM 32×64; P=0 (verifikasi, M≤8): MMA 8 token
                snprintf(qn, sizeof(qn), "qmm_%db_%s", bb, P ? "gemm" : "mma8");
                snprintf(sn, sizeof(sn), "dense_swiglu_%db_%s", bb, P ? "gemm" : "mma8");
                pso_mm[bb][P][0] = make_pso(dev, lib, qn, false, bf);
                pso_mm[bb][P][1] = make_pso(dev, lib, qn, true,  bf);
                pso_swm[bb][P]   = make_pso(dev, lib, sn, false, bf);
            }
        }
        for (int bb : {4, 6}) {
            char qn[48], sn[48];
            snprintf(qn, sizeof(qn), "qmm_%db_gemm64", bb);
            snprintf(sn, sizeof(sn), "dense_swiglu_%db_gemm64", bb);
            pso_mm64[bb][0] = make_pso(dev, lib, qn, false, bf);
            pso_mm64[bb][1] = make_pso(dev, lib, qn, true,  bf);
            pso_swm64[bb]   = make_pso(dev, lib, sn, false, bf);
        }
        if (const char* gv = getenv("BIHABA_GEMM64")) gemm64 = atoi(gv) != 0;
        if (const char* sv = getenv("BIHABA_SPIN_WAIT")) spin_wait = atoi(sv) != 0;
        pso_qk_rope       = make_pso(dev, lib, "tr_qknorm_rope_kv",       false, bf);
        pso_gqa           = make_pso(dev, lib, (head_dim == 64 ? "gqa_attention_64" : (head_dim == 128 ? "gqa_attention_128" : "gqa_attention_256")), false, bf);

        const int bvals[5] = {2, 3, 4, 6, 8};
        const char* q1_n[5] = {"qmv_2b", "qmv_3b", "qmv_4b", "qmv_6b", "qmv_8b"};
        const char* qm_n[5] = {"qmv_2b_m", "qmv_3b_m", "qmv_4b_m", "qmv_6b_m", "qmv_8b_m"};
        const char* sw_n[5] = {"dense_swiglu_2b", "dense_swiglu_3b", "dense_swiglu_4b", "dense_swiglu_6b", "dense_swiglu_8b"};
        for (int i = 0; i < 5; ++i) {
            int b = bvals[i];
            pso_qmv1[b]     = make_pso(dev, lib, q1_n[i], false, bf);
            pso_qmv1_add[b] = make_pso(dev, lib, q1_n[i], true,  bf);
            pso_qmvm[b]     = make_pso(dev, lib, qm_n[i], false, bf);
            pso_qmvm_add[b] = make_pso(dev, lib, qm_n[i], true,  bf);
            pso_sw[b]       = make_pso(dev, lib, sw_n[i], false, bf);
            pso_sw1[b]      = make_pso(dev, lib, (std::string(sw_n[i]) + "_m1").c_str(), false, bf);
        }

        auto mkbuf = [&](size_t bytes) -> id<MTLBuffer> {
            return [dev newBufferWithLength:std::max<size_t>(bytes, 256) options:MTLResourceStorageModeShared];
        };
        b_tok        = mkbuf(MAX_P * sizeof(int32_t));
        b_x          = mkbuf(MAX_P * dim * 2);
        b_xn         = mkbuf(MAX_P * dim * 2);
        b_q          = mkbuf(MAX_P * q_full_dim * 2);
        b_k          = mkbuf(MAX_P * kv_full_dim * 2);
        b_v          = mkbuf(MAX_P * kv_full_dim * 2);
        b_att        = mkbuf(MAX_P * q_full_dim * 2);
        b_dense_h    = mkbuf(MAX_P * dense_inter * 2);
        if (has_dense) { b_dg = mkbuf(MAX_P * dense_inter * 2); b_du = mkbuf(MAX_P * dense_inter * 2); }
        b_logits     = mkbuf(MAX_M * vocab * 2);
        b_out_tok    = mkbuf(MAX_M * sizeof(int32_t));
        b_ring       = mkbuf(512);
        if (const char* pv = getenv("BIHABA_PIPE")) pipe = atoi(pv) != 0;
        am_chunks    = (vocab + 4095) / 4096;   // = ARGMAX_CH di kernels.metal
        b_am_v       = mkbuf(size_t(MAX_M) * size_t(am_chunks) * 256 * sizeof(float));
        b_am_i       = mkbuf(size_t(MAX_M) * size_t(am_chunks) * 256 * sizeof(int32_t));
        tk_chunks    = (vocab + 8191) / 8192;   // = TOPK_CH di kernels.metal
        b_tk_v       = mkbuf(size_t(MAX_M) * size_t(tk_chunks) * 8 * 256 * sizeof(float));
        b_tk_i       = mkbuf(size_t(MAX_M) * size_t(tk_chunks) * 8 * 256 * sizeof(int32_t));
        b_tk_ev      = mkbuf(size_t(MAX_M) * size_t(tk_chunks) * 256 * sizeof(float));
        b_top64_ids  = mkbuf(MAX_M * 64 * sizeof(int32_t));
        b_top64_vals = mkbuf(MAX_M * 64 * sizeof(float));
        b_top64_flag = mkbuf(MAX_M * sizeof(int32_t));
        b_part_ml    = mkbuf(size_t(MAX_M) * n_heads * ATTN_MAX_BLK * 2 * sizeof(float));
        b_part_o     = mkbuf(size_t(MAX_M) * n_heads * ATTN_MAX_BLK * head_dim * sizeof(float));

        model_fp = fnv1a(model_fp, &head_dim, sizeof(head_dim));
        k_caches.resize(n_layers, nil); v_caches.resize(n_layers, nil);
        size_t kv_bytes = size_t(n_kv_heads) * size_t(max_seq) * size_t(head_dim) * 2;
        for (int i = 0; i < n_layers; ++i) { k_caches[i] = mkbuf(kv_bytes); v_caches[i] = mkbuf(kv_bytes); }

        double load_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        fprintf(stderr, "▸ bihaba-serve [Bihaba-Metal Transformer v1.0] (%s, Direct 0-Dup) Ready on %s (cold: %.1f ms | %.2f GB)\n",
                scales_bf16 ? "Native-BF16" : "FP16", [[dev name] UTF8String], load_ms, total_mapped_bytes / 1e9);
        fprintf(stderr, "  arch=%s | %dL dim=%d heads=%d/%d hd=%d inter=%d | vocab=%d | qk_norm=%d qkv_bias=%d\n",
                arch_name.c_str(), n_layers, dim, n_heads, n_kv_heads, head_dim, dense_inter, vocab,
                layers[0].has_qk_norm ? 1 : 0, layers[0].has_qkv_bias ? 1 : 0);
        return true;
    }

    void reset_states() { cached_ids.clear(); }
    inline void bar(id<MTLComputeCommandEncoder> e) {
        ++n_bar;
        if (ovh_mode == 2 || ovh_mode == 3) return;
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    void capture_snapshot(StateSnapshot& snap, const std::vector<int32_t>& ids, int pos) {
        snap.ids = ids; snap.pos = pos;
        snap.k_data.assign(n_layers, {}); snap.v_data.assign(n_layers, {});
        const size_t head_stride_bytes = size_t(max_seq) * size_t(head_dim) * 2;
        const size_t pos_bytes = size_t(pos) * size_t(head_dim) * 2;
        for (int l = 0; l < n_layers; ++l) {
            snap.k_data[l].resize(size_t(n_kv_heads) * pos_bytes);
            snap.v_data[l].resize(size_t(n_kv_heads) * pos_bytes);
            const uint8_t* kp = (const uint8_t*)[k_caches[l] contents];
            const uint8_t* vp = (const uint8_t*)[v_caches[l] contents];
            for (int h = 0; h < n_kv_heads; ++h) {
                memcpy(snap.k_data[l].data() + size_t(h) * pos_bytes, kp + size_t(h) * head_stride_bytes, pos_bytes);
                memcpy(snap.v_data[l].data() + size_t(h) * pos_bytes, vp + size_t(h) * head_stride_bytes, pos_bytes);
            }
        }
    }

    void restore_snapshot(const StateSnapshot& snap) {
        cached_ids = snap.ids;
        const size_t head_stride_bytes = size_t(max_seq) * size_t(head_dim) * 2;
        const size_t pos_bytes = size_t(snap.pos) * size_t(head_dim) * 2;
        for (int l = 0; l < n_layers; ++l) {
            uint8_t* kp = (uint8_t*)[k_caches[l] contents];
            uint8_t* vp = (uint8_t*)[v_caches[l] contents];
            for (int h = 0; h < n_kv_heads; ++h) {
                memcpy(kp + size_t(h) * head_stride_bytes, snap.k_data[l].data() + size_t(h) * pos_bytes, pos_bytes);
                memcpy(vp + size_t(h) * head_stride_bytes, snap.v_data[l].data() + size_t(h) * pos_bytes, pos_bytes);
            }
        }
    }

    // Format .tstate v2 (transformer): "TSTATET2" | int32[6] {n_layers, dim, n_kv_heads, head_dim, pos, n_ids}
    //   | int32 vocab | uint64 model_fp | ids | per layer uint64[2] + K/V. Setiap ukuran divalidasi saat load.
    bool save_snapshot_file(const StateSnapshot& snap, const std::string& path) const {
        const std::string tmp = path + ".tmp";
        FILE* f = fopen(tmp.c_str(), "wb");
        if (!f) { perror(("save " + path).c_str()); return false; }
        const char magic[8] = {'T','S','T','A','T','E','T','2'};
        int32_t hdr[7] = {n_layers, dim, n_kv_heads, head_dim, snap.pos, int32_t(snap.ids.size()), vocab};
        bool ok = fwrite(magic, 1, 8, f) == 8 && fwrite(hdr, sizeof(int32_t), 7, f) == 7 &&
                  fwrite(&model_fp, sizeof(model_fp), 1, f) == 1 &&
                  fwrite(snap.ids.data(), sizeof(int32_t), snap.ids.size(), f) == snap.ids.size();
        for (int l = 0; ok && l < n_layers; ++l) {
            uint64_t sz[2] = {snap.k_data[l].size(), snap.v_data[l].size()};
            ok = fwrite(sz, sizeof(uint64_t), 2, f) == 2 && fwrite(snap.k_data[l].data(), 1, sz[0], f) == sz[0] &&
                 fwrite(snap.v_data[l].data(), 1, sz[1], f) == sz[1];
        }
        ok = (fclose(f) == 0) && ok;
        if (ok) ok = rename(tmp.c_str(), path.c_str()) == 0;
        if (!ok) { remove(tmp.c_str()); fprintf(stderr, "✗ Gagal menulis %s\n", path.c_str()); }
        return ok;
    }

    bool load_snapshot_file(StateSnapshot& snap, const std::string& path) const {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) { perror(("open " + path).c_str()); return false; }
        auto fail = [&](const char* why) { fprintf(stderr, "✗ .tstate ditolak (%s): %s\n", path.c_str(), why); fclose(f); return false; };
        char magic[8] = {0}; int32_t hdr[7] = {0}; uint64_t fp = 0;
        if (fread(magic, 1, 8, f) != 8) return fail("file terlalu pendek");
        if (memcmp(magic, "TSTATET1", 8) == 0) return fail("format lama TSTATET1 tanpa validasi — bake ulang");
        if (memcmp(magic, "TSTATET2", 8) != 0) return fail("bukan file .tstate engine transformer");
        if (fread(hdr, sizeof(int32_t), 7, f) != 7 || fread(&fp, sizeof(fp), 1, f) != 1) return fail("header terpotong");
        if (fp != model_fp) return fail("dibuat dari model lain (sidik jari berbeda)");
        if (hdr[0] != n_layers || hdr[1] != dim || hdr[2] != n_kv_heads || hdr[3] != head_dim || hdr[6] != vocab)
            return fail("arsitektur berbeda");
        const int pos = hdr[4], n_ids = hdr[5];
        if (pos <= 0 || pos + 9 > max_seq || n_ids != pos) return fail("panjang prefix tidak valid untuk --max-seq ini");
        snap.pos = pos; snap.ids.resize(size_t(n_ids));
        if (fread(snap.ids.data(), sizeof(int32_t), snap.ids.size(), f) != snap.ids.size()) return fail("token terpotong");
        for (int32_t t : snap.ids) if (t < 0 || t >= vocab) return fail("token di luar vocab");
        const uint64_t kv_bytes = uint64_t(n_kv_heads) * uint64_t(pos) * uint64_t(head_dim) * 2;
        snap.k_data.assign(n_layers, {}); snap.v_data.assign(n_layers, {});
        for (int l = 0; l < n_layers; ++l) {
            uint64_t sz[2] = {0, 0};
            if (fread(sz, sizeof(uint64_t), 2, f) != 2) return fail("data layer terpotong");
            if (sz[0] != kv_bytes || sz[1] != kv_bytes) return fail("ukuran KV layer tidak cocok");
            snap.k_data[l].resize(size_t(sz[0])); snap.v_data[l].resize(size_t(sz[1]));
            if (fread(snap.k_data[l].data(), 1, sz[0], f) != sz[0] || fread(snap.v_data[l].data(), 1, sz[1], f) != sz[1])
                return fail("data layer terpotong");
        }
        fclose(f); return true;
    }

    // Proyeksi terkuantisasi untuk M baris (M ≤ MAX_P). in_row/out_row = offset dalam BARIS (stride K / N).
    //   M=1        : qmv dual-row (decode)
    //   M=4..8     : MMA 1 tile   (verifikasi spekulatif)
    //   M=9..128   : GEMM 32×64   (prefill) — tile bobot dipakai ulang untuk 32 token, grid y = M/32
    //   lainnya    : qmv multi-token; M>8 tanpa MMA (3/8-bit) dipecah per 8 baris (kernelnya hanya 8 akumulator)
    // 1.8.5.dev6: proyeksi dense BF16 — M ≤ 8: dmv_bf16 (MM = 1/2/4/8 ≥ M), M > 8: dmm_bf16 (MMA)
    void enc_dense(id<MTLComputeCommandEncoder> e, int M, id<MTLBuffer> inp, const QTensor& qt, id<MTLBuffer> outp,
                   bool add_res, int in_row, int out_row) {
        const NSUInteger ioff = NSUInteger(in_row) * NSUInteger(qt.K) * 2;
        const NSUInteger ooff = NSUInteger(out_row) * NSUInteger(qt.N) * 2;
        if (M <= MAX_M) {
            const int mi = M <= 1 ? 0 : M <= 2 ? 1 : M <= 4 ? 2 : 3;
            set_pso(e, pso_dmv[mi][add_res ? 1 : 0]);
            QMVMultiParams p{M, qt.K, qt.N, 0};
            [e setBuffer:inp offset:ioff atIndex:0]; [e setBuffer:qt.w_buf offset:qt.w atIndex:1];
            [e setBuffer:outp offset:ooff atIndex:4]; [e setBytes:&p length:sizeof(p) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(NSUInteger((qt.N + 7) / 8), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            set_pso(e, pso_dmm[add_res ? 1 : 0]);
            struct { int M, N, K; } p{M, qt.N, qt.K};
            [e setBuffer:inp offset:ioff atIndex:0]; [e setBuffer:qt.w_buf offset:qt.w atIndex:1];
            [e setBuffer:outp offset:ooff atIndex:4]; [e setBytes:&p length:sizeof(p) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(NSUInteger((qt.N + 63) / 64), NSUInteger((M + 63) / 64), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    // ─── kartu (LoRA): t = mult·(x·A) lalu out += t·B. Struktur sama dengan LoraParams di kernels.metal. ───
    struct LoraParamsH { int M, K, R, N, t_stride, t_off; float mult; };
    void enc_lora_down(id<MTLComputeCommandEncoder> e, int M, id<MTLBuffer> x, NSUInteger x_off, int K,
                       id<MTLBuffer> A, int R, id<MTLBuffer> t, int t_stride, int t_off, float mult) {
        LoraParamsH p{M, K, R, 0, t_stride, t_off, mult};
        set_pso(e, pso_lora_down);
        [e setBuffer:x offset:x_off atIndex:0]; [e setBuffer:A offset:0 atIndex:1];
        [e setBuffer:t offset:0 atIndex:2]; [e setBytes:&p length:sizeof(p) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(NSUInteger((R + 7) / 8), NSUInteger(M), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    void enc_lora_up(id<MTLComputeCommandEncoder> e, int M, id<MTLBuffer> t, int t_stride, int t_off,
                     id<MTLBuffer> B, int R, int N, id<MTLBuffer> out, NSUInteger out_off) {
        LoraParamsH p{M, 0, R, N, t_stride, t_off, 1.0f};
        set_pso(e, pso_lora_up);
        [e setBuffer:t offset:0 atIndex:0]; [e setBuffer:B offset:0 atIndex:1];
        [e setBuffer:out offset:out_off atIndex:2]; [e setBytes:&p length:sizeof(p) atIndex:3];
        [e dispatchThreads:MTLSizeMake(NSUInteger(N), NSUInteger(M), 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    const QTensor* lora_target(int l, int key) const {
        const auto& L = layers[size_t(l)];
        switch (key) {
            case LK_Q: return &L.q;   case LK_K: return &L.k;   case LK_V: return &L.v;   case LK_O: return &L.o;
            case LK_GATE: return &L.gate; case LK_UP: return &L.up; case LK_DOWN: return &L.down;
        }
        return nullptr;
    }
    // Kartu harus cocok dengan bentuk bobot base: din = K, dout = N untuk setiap modul yang disentuh.
    bool add_card(LoraCard&& c, std::string& err) {
        for (int l = 0; l < n_layers; ++l)
            for (int k = 0; k < LK_N; ++k) {
                const LoraMod& m = c.L[size_t(l)][size_t(k)];
                if (!m.a) continue;
                const QTensor* q = lora_target(l, k);
                if (!q || m.din != q->K || m.dout != q->N) {
                    err = "kartu " + c.name + ": layer " + std::to_string(l) + " " + LORA_KEY_NAMES[k] + " berbentuk (" +
                          std::to_string(m.din) + "→" + std::to_string(m.dout) + "), base (" + std::to_string(q ? q->K : -1) +
                          "→" + std::to_string(q ? q->N : -1) + ")";
                    return false;
                }
            }
        cards.push_back(std::move(c));
        return true;
    }
    // Setelah semua kartu dimuat: buffer t (satu blok kolom per kunci × Σ rank) dan buffer gate/up terpisah.
    void lora_finalize() {
        if (cards.empty()) return;
        lora_rsum = 0;
        for (auto& c : cards) { c.roff = lora_rsum; lora_rsum += c.rank; }
        lora_lt = LK_N * lora_rsum;
        b_lora_t = [dev newBufferWithLength:size_t(MAX_P) * size_t(lora_lt) * sizeof(float) options:MTLResourceStorageModeShared];
        if (!b_dg) b_dg = [dev newBufferWithLength:size_t(MAX_P) * size_t(dense_inter) * 2 options:MTLResourceStorageModeShared];
        if (!b_du) b_du = [dev newBufferWithLength:size_t(MAX_P) * size_t(dense_inter) * 2 options:MTLResourceStorageModeShared];
        lora_layer_on.assign(size_t(n_layers), 0);
        lora_mult.assign(size_t(lora_rsum), 0.0f);
        // P4: buffer terfusi per layer (hanya bila semua target bf16 dan dimensi muat di memori threadgroup kernel)
        if (const char* fv = getenv("BIHABA_LORA_FUSE")) lora_fuse = atoi(fv) != 0;
        lora_fused.assign(size_t(n_layers), {});
        if (!lora_fuse || dim > 8192 || dense_inter > 12288) return;   // = LORA_MAX_DIM / LORA_MAX_INTER di kernels.metal
        const int R = lora_rsum;
        auto mkf = [&](size_t n) { id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(n * 4, 16) options:MTLResourceStorageModeShared];
                                   memset([b contents], 0, std::max<size_t>(n * 4, 16)); return b; };
        for (int l = 0; l < n_layers; ++l) {
            bool any = false, bf16 = true;
            for (const auto& c : cards) for (int k = 0; k < LK_N; ++k) if (c.L[size_t(l)][size_t(k)].a) any = true;
            if (!any) continue;
            for (int k = 0; k < LK_N; ++k) if (lora_target(l, k)->bits != 16) bf16 = false;
            if (!bf16 || (dim & 3) || (layers[size_t(l)].o.K & 3) || (dense_inter & 3)) continue;   // bacaan float4 di kernel turun
            LoraFused& F = lora_fused[size_t(l)];
            const auto& L = layers[size_t(l)];
            // At_site (baris = kolom t: kunci lokal × R + offset kartu + r; kolom = indeks input k)
            auto fillAt = [&](id<MTLBuffer> At, int K, std::initializer_list<int> keys) {
                float* dst = (float*)[At contents];
                int kl = 0;
                for (int key : keys) {
                    for (const auto& c : cards) {
                        const LoraMod& m = c.L[size_t(l)][size_t(key)];
                        if (!m.a) continue;
                        const float* A = (const float*)[m.a contents];           // K × r (row-major)
                        for (int r = 0; r < m.rank; ++r)
                            for (int k = 0; k < K; ++k) dst[size_t(kl * R + c.roff + r) * size_t(K) + size_t(k)] = A[size_t(k) * size_t(m.rank) + size_t(r)];
                    }
                    ++kl;
                }
            };
            F.At_qkv = mkf(size_t(3 * R) * size_t(dim));      fillAt(F.At_qkv, dim, {LK_Q, LK_K, LK_V});
            F.At_o   = mkf(size_t(R) * size_t(L.o.K));        fillAt(F.At_o, L.o.K, {LK_O});
            F.At_gu  = mkf(size_t(2 * R) * size_t(dim));      fillAt(F.At_gu, dim, {LK_GATE, LK_UP});
            F.At_d   = mkf(size_t(R) * size_t(L.down.K));     fillAt(F.At_d, L.down.K, {LK_DOWN});
            for (int k = 0; k < LK_N; ++k) {                  // B gabungan transposed: N × R (kolom = offset kartu + r)
                const int N = lora_target(l, k)->N;
                F.B[k] = mkf(size_t(R) * size_t(N));
                float* dst = (float*)[F.B[k] contents];
                for (const auto& c : cards) {
                    const LoraMod& m = c.L[size_t(l)][size_t(k)];
                    if (!m.a) continue;
                    const float* Bs = (const float*)[m.b contents];          // r × N (row-major)
                    for (int r = 0; r < m.rank; ++r)
                        for (int n = 0; n < N; ++n) dst[size_t(n) * size_t(R) + size_t(c.roff + r)] = Bs[size_t(r) * size_t(N) + size_t(n)];
                }
            }
            F.ok = true;
        }
    }
    // Encoder P4 (lihat kernels.metal: struktur di bawah = struct Lora*Params di sana).
    struct LoraNormParamsH { int dim; float eps; int C, rsum, t_stride, t_off; };
    struct LoraSiluParamsH { int inter, C, rsum, t_stride, t_off; };
    struct LoraDownTParamsH { int M, K, C, rsum, t_stride, t_off; };
    struct LoraEpiH { int R, t_stride, t_off; };
    void enc_rms_lora(id<MTLComputeCommandEncoder> e, int M, const BufSlice& w, id<MTLBuffer> At, int C, int t_off) {
        LoraNormParamsH p{dim, rms_eps, C, lora_rsum, lora_lt, t_off};
        set_pso(e, pso_rms_lora);
        [e setBuffer:b_x offset:0 atIndex:0]; [e setBuffer:w.buf offset:w.off atIndex:1];
        [e setBuffer:b_xn offset:0 atIndex:2]; [e setBytes:&p length:sizeof(p) atIndex:3];
        [e setBuffer:At offset:0 atIndex:4]; [e setBuffer:b_lora_t offset:0 atIndex:5];
        [e setBytes:lora_mult.data() length:lora_mult.size() * sizeof(float) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(NSUInteger((C + 7) / 8), NSUInteger(M), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    void enc_silu_lora(id<MTLComputeCommandEncoder> e, int M, int inter, id<MTLBuffer> At, int t_off) {
        LoraSiluParamsH p{inter, lora_rsum, lora_rsum, lora_lt, t_off};
        set_pso(e, pso_silu_lora);
        [e setBuffer:b_dg offset:0 atIndex:0]; [e setBuffer:b_du offset:0 atIndex:1];
        [e setBuffer:b_dense_h offset:0 atIndex:2]; [e setBytes:&p length:sizeof(p) atIndex:3];
        [e setBuffer:At offset:0 atIndex:4]; [e setBuffer:b_lora_t offset:0 atIndex:5];
        [e setBytes:lora_mult.data() length:lora_mult.size() * sizeof(float) atIndex:6];
        // 128 thread = 4 simdgroup = 4 kolom t per threadgroup (rank 16 → 4 threadgroup); silu half4 5 iterasi/thread
        [e dispatchThreadgroups:MTLSizeMake(NSUInteger((lora_rsum + 3) / 4), NSUInteger(M), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    void enc_down_t(id<MTLComputeCommandEncoder> e, int M, id<MTLBuffer> x, int K, id<MTLBuffer> At, int t_off) {
        LoraDownTParamsH p{M, K, lora_rsum, lora_rsum, lora_lt, t_off};
        set_pso(e, pso_down_t);
        [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:At offset:0 atIndex:1];
        [e setBuffer:b_lora_t offset:0 atIndex:2]; [e setBytes:&p length:sizeof(p) atIndex:3];
        [e setBytes:lora_mult.data() length:lora_mult.size() * sizeof(float) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(NSUInteger((lora_rsum + 1) / 2), NSUInteger(M), 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    void enc_dense_lora(id<MTLComputeCommandEncoder> e, int M, id<MTLBuffer> inp, const QTensor& qt, id<MTLBuffer> outp,
                        bool add_res, id<MTLBuffer> B, int t_off) {
        const int mi = M <= 1 ? 0 : M <= 2 ? 1 : M <= 4 ? 2 : 3;
        set_pso(e, pso_dmv_lora[mi][add_res ? 1 : 0]);
        QMVMultiParams p{M, qt.K, qt.N, 0};
        LoraEpiH le{lora_rsum, lora_lt, t_off};
        [e setBuffer:inp offset:0 atIndex:0]; [e setBuffer:qt.w_buf offset:qt.w atIndex:1];
        [e setBuffer:outp offset:0 atIndex:4]; [e setBytes:&p length:sizeof(p) atIndex:5];
        [e setBuffer:b_lora_t offset:0 atIndex:6]; [e setBuffer:B offset:0 atIndex:7]; [e setBytes:&le length:sizeof(le) atIndex:8];
        [e dispatchThreadgroups:MTLSizeMake(NSUInteger((qt.N + 7) / 8), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    // Field "cards" request → kartu aktif. Kosong/tidak ada = tanpa kartu (jalur base apa adanya).
    bool set_active_cards(NSDictionary* rc, std::string& err) {
        lora_act.clear();
        uint64_t sig = 0;
        if (rc && ![rc isKindOfClass:[NSDictionary class]]) { err = "cards harus objek {nama: alpha}"; return false; }
        if (rc && [rc count]) {
            for (NSString* k in rc) {
                bool found = false;
                for (auto& c : cards) if (c.name == [k UTF8String]) found = true;
                if (!found) { err = std::string("kartu tidak dimuat di engine ini: ") + [k UTF8String]; return false; }
            }
            for (size_t i = 0; i < cards.size(); ++i) {
                LoraCard& c = cards[i];
                NSNumber* a = rc[[NSString stringWithUTF8String:c.name.c_str()]];
                if (!a) continue;
                const float alpha = [a floatValue];
                if (!std::isfinite(alpha)) { err = "alpha tidak sah untuk " + c.name; return false; }
                if (c.merged) {
                    if (std::fabs(alpha - c.merged_alpha) > 1e-6f) {
                        err = "kartu " + c.name + " sudah dilebur dengan alpha " + std::to_string(c.merged_alpha) +
                              "; varian lebur tidak bisa mengubahnya";
                        return false;
                    }
                    continue;
                }
                if (alpha == 0.0f) continue;
                lora_act.push_back({int(i), c.scale * alpha});
                uint32_t ab = 0; memcpy(&ab, &alpha, 4);
                sig = fnv1a(sig ? sig : 1469598103934665603ULL, &i, sizeof(i));
                sig = fnv1a(sig, &ab, sizeof(ab));
            }
        }
        lora_sig = sig;
        if (!lora_mult.empty()) {
            std::fill(lora_mult.begin(), lora_mult.end(), 0.0f);
            for (const auto& la : lora_act) {
                const LoraCard& c = cards[size_t(la.card)];
                for (int r = 0; r < c.rank; ++r) lora_mult[size_t(c.roff + r)] = la.mult;
            }
        }
        if (!lora_layer_on.empty()) {
            std::fill(lora_layer_on.begin(), lora_layer_on.end(), 0);
            for (const auto& la : lora_act)
                for (int l = 0; l < n_layers; ++l)
                    for (int k = 0; k < LK_N; ++k)
                        if (cards[size_t(la.card)].L[size_t(l)][size_t(k)].a) lora_layer_on[size_t(l)] = 1;
        }
        return true;
    }
    // x·A untuk kunci-kunci yang membaca x yang sama (kolom t berbeda → boleh bersamaan).
    void lora_down_keys(id<MTLComputeCommandEncoder> e, int M, int l, id<MTLBuffer> x, int K, std::initializer_list<int> keys) {
        for (const auto& la : lora_act) {
            const LoraCard& c = cards[size_t(la.card)];
            for (int k : keys) {
                const LoraMod& m = c.L[size_t(l)][size_t(k)];
                if (m.a) enc_lora_down(e, M, x, 0, K, m.a, m.rank, b_lora_t, lora_lt, k * lora_rsum + c.roff, la.mult);
            }
        }
    }
    // out += t·B. Keluaran berbeda per kunci → bersamaan; antar kartu ke keluaran yang sama → barrier (baca-tulis).
    void lora_up_keys(id<MTLComputeCommandEncoder> e, int M, int l, std::initializer_list<std::pair<int, id<MTLBuffer>>> ko) {
        bool first = true;
        for (const auto& la : lora_act) {
            const LoraCard& c = cards[size_t(la.card)];
            bool any = false;
            for (const auto& kv : ko) if (c.L[size_t(l)][size_t(kv.first)].a) any = true;
            if (!any) continue;
            if (!first) bar(e);
            first = false;
            for (const auto& kv : ko) {
                const LoraMod& m = c.L[size_t(l)][size_t(kv.first)];
                if (m.a) enc_lora_up(e, M, b_lora_t, lora_lt, kv.first * lora_rsum + c.roff, m.b, m.rank, m.dout, kv.second, 0);
            }
        }
    }
    // Mode lebur (--merge): W' = bf16(W + scale·α·(A·B)ᵀ) sekali saat start (CARD_FORMAT §3), hanya base bf16 untuk saat
    // ini (base terkuantisasi butuh kuantisasi ulang → galat; diukur dulu). Bobot base asli (mmap) tidak diubah:
    // modul yang dilebur menunjuk ke buffer baru. Engine ini lalu menjadi "varian lebur" (alias model terpisah).
    bool merge_card(const std::string& nm, float alpha, std::string& err) {
        LoraCard* c = nullptr;
        for (auto& x : cards) if (x.name == nm) c = &x;
        if (!c) { err = "kartu untuk --merge tidak dimuat: " + nm; return false; }
        for (int l = 0; l < n_layers; ++l) {
            auto& Lm = layers[size_t(l)];
            QTensor* targets[LK_N] = {&Lm.q, &Lm.k, &Lm.v, &Lm.o, &Lm.gate, &Lm.up, &Lm.down};
            for (int k = 0; k < LK_N; ++k) {
                const LoraMod& m = c->L[size_t(l)][size_t(k)];
                if (!m.a) continue;
                QTensor* q = targets[k];
                if (q->bits != 16) { err = "lebur saat ini hanya untuk base bf16 (layer " + std::to_string(l) + " " +
                                           LORA_KEY_NAMES[k] + " " + std::to_string(q->bits) + "-bit)"; return false; }
                const int N = q->N, K = q->K, R = m.rank;
                std::vector<float> D(size_t(N) * size_t(K));          // D = (A·B)ᵀ = Bᵀ·Aᵀ, N×K row-major
                cblas_sgemm(CblasRowMajor, CblasTrans, CblasTrans, N, K, R, 1.0f,
                            (const float*)[m.b contents], N, (const float*)[m.a contents], R, 0.0f, D.data(), K);
                const uint16_t* W = (const uint16_t*)((const char*)[q->w_buf contents] + q->w);
                id<MTLBuffer> nb = [dev newBufferWithLength:size_t(N) * size_t(K) * 2 options:MTLResourceStorageModeShared];
                uint16_t* o = (uint16_t*)[nb contents];
                const float s = c->scale * alpha;
                for (size_t i = 0; i < size_t(N) * size_t(K); ++i) o[i] = lora_f32_to_bf16(bf16_to_f32(W[i]) + s * D[i]);
                q->w_buf = q->s_buf = q->b_buf = nb;
                q->w = q->s = q->b = 0;
                merged_bufs.push_back(nb);
            }
        }
        c->merged = true; c->merged_alpha = alpha;
        // Bobot berubah → sidik model ikut berubah, agar .tstate yang di-bake dari base tidak dimuat ke varian lebur.
        model_fp = fnv1a(model_fp, nm.data(), nm.size());
        model_fp = fnv1a(model_fp, &alpha, sizeof(alpha));
        return true;
    }

    bool lora_has(int l, int k) const {
        for (const auto& la : lora_act) if (cards[size_t(la.card)].L[size_t(l)][size_t(k)].a) return true;
        return false;
    }

    void enc_qmv(id<MTLComputeCommandEncoder> e, int M, id<MTLBuffer> inp, const QTensor& qt, id<MTLBuffer> outp,
                 bool add_res, int in_row = 0, int out_row = 0) {
        if (qt.bits == 16) { enc_dense(e, M, inp, qt, outp, add_res, in_row, out_row); return; }
        const bool mma_ok = qt.bits >= 2 && qt.bits <= 8 && pso_mm[qt.bits][0][0] != nil && (qt.K % 64 == 0);
        if (M > MAX_M && !mma_ok) {
            for (int r0 = 0; r0 < M; r0 += MAX_M)
                enc_qmv(e, std::min(MAX_M, M - r0), inp, qt, outp, add_res, in_row + r0, out_row + r0);
            return;
        }
        const NSUInteger ioff = NSUInteger(in_row) * NSUInteger(qt.K) * 2;
        const NSUInteger ooff = NSUInteger(out_row) * NSUInteger(qt.N) * 2;
        id<MTLComputePipelineState> pso; int rows_per_tg; bool multi = true, g64 = false;
        if (M == 1) {
            pso = add_res ? pso_qmv1_add[qt.bits] : pso_qmv1[qt.bits]; rows_per_tg = 8; multi = false;
        } else if (M >= mma_min_m(qt.bits) && mma_ok) {
            pso = pso_mm[qt.bits][M > MAX_M ? 1 : 0][add_res ? 1 : 0];
            rows_per_tg = (M > MAX_M) ? 64 : 32;
            if (M > MAX_M && gemm64 && pso_mm64[qt.bits][0]) { g64 = true; pso = pso_mm64[qt.bits][add_res ? 1 : 0]; }
        } else {
            pso = add_res ? pso_qmvm_add[qt.bits] : pso_qmvm[qt.bits]; rows_per_tg = 4;
        }
        set_pso(e, pso);
        [e setBuffer:inp offset:ioff atIndex:0];
        [e setBuffer:qt.w_buf offset:qt.w atIndex:1]; [e setBuffer:qt.s_buf offset:qt.s atIndex:2]; [e setBuffer:qt.b_buf offset:qt.b atIndex:3];
        [e setBuffer:outp offset:ooff atIndex:4];
        if (multi) { QMVMultiParams p{M, qt.K, qt.N, qt.gs_shift}; [e setBytes:&p length:sizeof(p) atIndex:5]; }
        else       { QMVParams p{qt.K, qt.N, qt.gs_shift};         [e setBytes:&p length:sizeof(p) atIndex:5]; }
        const NSUInteger gy = g64 ? NSUInteger((M + 63) / 64) : (multi && rows_per_tg == 64) ? NSUInteger((M + 31) / 32) : 1;
        [e dispatchThreadgroups:MTLSizeMake((qt.N + rows_per_tg - 1) / rows_per_tg, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void enc_swiglu(id<MTLComputeCommandEncoder> e, int M, id<MTLBuffer> inp, const QTensor& gp, const QTensor& up, id<MTLBuffer> outp,
                    int row0 = 0) {
        if (gp.bits == 16) {   // 1.8.5.dev6: dense BF16 → gate, up (bersamaan), lalu silu(g)·u
            enc_dense(e, M, inp, gp, b_dg, false, row0, 0);
            enc_dense(e, M, inp, up, b_du, false, row0, 0);
            bar(e);
            const uint32_t n = uint32_t(M) * uint32_t(gp.N);
            set_pso(e, pso_silu_mul);
            [e setBuffer:b_dg offset:0 atIndex:0]; [e setBuffer:b_du offset:0 atIndex:1];
            [e setBuffer:outp offset:NSUInteger(row0) * NSUInteger(gp.N) * 2 atIndex:2]; [e setBytes:&n length:sizeof(n) atIndex:3];
            [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
        const bool mma_ok = gp.bits >= 2 && gp.bits <= 8 && pso_swm[gp.bits][0] != nil && gp.bits == up.bits && (gp.K % 64 == 0);
        if (M > MAX_M && !mma_ok) {
            for (int r0 = 0; r0 < M; r0 += MAX_M) enc_swiglu(e, std::min(MAX_M, M - r0), inp, gp, up, outp, row0 + r0);
            return;
        }
        QMVMultiParams p{M, gp.K, gp.N, gp.gs_shift};
        const bool use_mma = (M >= mma_min_m(gp.bits) && mma_ok);
        id<MTLComputePipelineState> pso = use_mma
            ? pso_swm[gp.bits][M > MAX_M ? 1 : 0]
            : ((M == 1 && use_sw1 && pso_sw1[gp.bits]) ? pso_sw1[gp.bits] : pso_sw[gp.bits]);
        int rows_per_tg = use_mma ? (M > MAX_M ? 64 : 32) : 4;
        const bool g64 = use_mma && M > MAX_M && gemm64 && pso_swm64[gp.bits];
        if (g64) { pso = pso_swm64[gp.bits]; rows_per_tg = 32; }
        set_pso(e, pso);
        [e setBuffer:inp offset:NSUInteger(row0) * NSUInteger(gp.K) * 2 atIndex:0];
        [e setBuffer:gp.w_buf offset:gp.w atIndex:1]; [e setBuffer:gp.s_buf offset:gp.s atIndex:2]; [e setBuffer:gp.b_buf offset:gp.b atIndex:3];
        [e setBuffer:up.w_buf offset:up.w atIndex:4]; [e setBuffer:up.s_buf offset:up.s atIndex:5]; [e setBuffer:up.b_buf offset:up.b atIndex:6];
        [e setBuffer:outp offset:NSUInteger(row0) * NSUInteger(gp.N) * 2 atIndex:7]; [e setBytes:&p length:sizeof(p) atIndex:8];
        const NSUInteger gy = g64 ? NSUInteger((M + 63) / 64) : (rows_per_tg == 64) ? NSUInteger((M + 31) / 32) : 1;
        [e dispatchThreadgroups:MTLSizeMake((gp.N + rows_per_tg - 1) / rows_per_tg, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // ── P6b: best-of-k paralel ─────────────────────────────────────────────────────────────────────────────────
    // k cabang maju bersamaan dari prompt yang sama → di setiap langkah semua cabang ada di posisi yang SAMA. Baris i
    // batch = cabang br_row[i]: cabang 0 memakai cache utama, cabang 1..k−1 buffer sendiri ([n_kv][br_len][hd], prompt
    // disalin sekali). RoPE + attention di-dispatch per baris (M=1, offset cabang, max_seq = stride) memakai kernel
    // yang sudah ada; matvec/norm/kartu tetap M = k baris — di situ keuntungannya (biaya langkah M=4 ≈ M=1).
    int br_n = 0, br_len = 0, br_row[MAX_M] = {0};
    std::vector<id<MTLBuffer>> br_kc, br_vc;
    size_t br_bytes = 0;
    static constexpr size_t BR_MAX_BYTES = size_t(1) << 30;   // batas memori cabang (K+V semua layer); lebih → berurutan

    size_t br_per() const { return size_t(n_kv_heads) * size_t(br_len) * size_t(head_dim) * 2; }
    bool br_begin(int k, int P, int len) {
        if (k < 2 || k > MAX_M || P < 1) return false;
        len = std::min(len, max_seq);
        const size_t per = size_t(n_kv_heads) * size_t(len) * size_t(head_dim) * 2, need = per * size_t(k - 1);
        if (need * 2 * size_t(n_layers) > BR_MAX_BYTES) return false;
        if (br_kc.empty() || br_bytes < need) {
            br_kc.assign(size_t(n_layers), nil); br_vc.assign(size_t(n_layers), nil);
            for (int l = 0; l < n_layers; ++l) {
                br_kc[size_t(l)] = [dev newBufferWithLength:need options:MTLResourceStorageModePrivate];
                br_vc[size_t(l)] = [dev newBufferWithLength:need options:MTLResourceStorageModePrivate];
                if (!br_kc[size_t(l)] || !br_vc[size_t(l)]) { br_kc.clear(); br_vc.clear(); br_bytes = 0; return false; }
            }
            br_bytes = need;
        }
        br_len = len;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            const size_t row = size_t(P) * size_t(head_dim) * 2;
            for (int l = 0; l < n_layers; ++l)
                for (int b = 1; b < k; ++b)
                    for (int h = 0; h < n_kv_heads; ++h) {
                        const size_t src = size_t(h) * size_t(max_seq) * size_t(head_dim) * 2;
                        const size_t dst = size_t(b - 1) * per + size_t(h) * size_t(len) * size_t(head_dim) * 2;
                        [bl copyFromBuffer:k_caches[size_t(l)] sourceOffset:src toBuffer:br_kc[size_t(l)] destinationOffset:dst size:row];
                        [bl copyFromBuffer:v_caches[size_t(l)] sourceOffset:src toBuffer:br_vc[size_t(l)] destinationOffset:dst size:row];
                    }
            [bl endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        br_n = k;
        return true;
    }

    // RoPE + tulis K/V untuk M baris mulai baris row0 (q/k/v baris row0.. di b_q/b_k/b_v), ke cache kc/vc (offset koff,
    // stride baris-sekuens `stride`). Mode biasa: row0 0, koff 0, stride max_seq → dispatch identik dengan sebelumnya.
    void enc_rope(id<MTLComputeCommandEncoder> e, int M, int l, int pos, int row0, id<MTLBuffer> kc, id<MTLBuffer> vc,
                  size_t koff, int stride) {
        const auto& L = layers[size_t(l)];
        TrRopeParams rp{M, n_heads, n_kv_heads, head_dim, pos, stride, L.has_qkv_bias ? 1 : 0, L.has_qk_norm ? 1 : 0, rms_eps};
        const size_t qo = size_t(row0) * size_t(n_heads) * size_t(head_dim) * 2, ko = size_t(row0) * size_t(n_kv_heads) * size_t(head_dim) * 2;
        set_pso(e, pso_qk_rope);
        [e setBuffer:b_q offset:qo atIndex:0]; [e setBuffer:b_k offset:ko atIndex:1]; [e setBuffer:b_v offset:ko atIndex:2];
        [e setBuffer:kc offset:koff atIndex:3]; [e setBuffer:vc offset:koff atIndex:4];
        [e setBuffer:cos_s.buf offset:cos_s.off atIndex:5]; [e setBuffer:sin_s.buf offset:sin_s.off atIndex:6];
        [e setBuffer:L.q_norm.buf offset:L.q_norm.off atIndex:7]; [e setBuffer:L.k_norm.buf offset:L.k_norm.off atIndex:8];
        [e setBuffer:L.q_bias.buf offset:L.q_bias.off atIndex:9]; [e setBuffer:L.k_bias.buf offset:L.k_bias.off atIndex:10];
        [e setBuffer:L.v_bias.buf offset:L.v_bias.off atIndex:11];
        [e setBytes:&rp length:sizeof(rp) atIndex:12];
        [e dispatchThreadgroups:MTLSizeMake(n_heads, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    // Attention M baris mulai row0 (q di b_q, keluaran di b_att, parsial split di baris row0..). phase 0 = lengkap
    // (split → barrier → merge, seperti dulu); 1 = tahap pertama saja; 2 = merge saja (no-op bila bukan split).
    // Pemanggil memasang barrier sesudahnya.
    bool attn_is_split(int M, int pos) const { return M <= MAX_M && pos + M >= attn_split_min && pso_attn_split; }
    void enc_attn(id<MTLComputeCommandEncoder> e, int M, int l, int pos, int row0, id<MTLBuffer> kc, id<MTLBuffer> vc,
                  size_t koff, int stride, int phase) {
        const size_t qo = size_t(row0) * size_t(n_heads) * size_t(head_dim) * 2;
        const size_t mlo = size_t(row0) * size_t(n_heads) * ATTN_MAX_BLK * 2 * sizeof(float);
        const size_t poo = size_t(row0) * size_t(n_heads) * ATTN_MAX_BLK * size_t(head_dim) * sizeof(float);
        if (attn_is_split(M, pos)) {
            // Konteks panjang: bagi sekuens ke n_blk threadgroup per head (≈256 token per blok), lalu gabungkan.
            const int nblk = std::min(int(ATTN_MAX_BLK), (pos + M + 255) / 256);
            AttnSplitParams ap{M, n_heads, n_kv_heads, pos, stride, nblk};
            if (phase != 2) {
                set_pso(e, split_g ? pso_attn_split_g : pso_attn_split);
                [e setBuffer:b_q offset:qo atIndex:0]; [e setBuffer:kc offset:koff atIndex:1]; [e setBuffer:vc offset:koff atIndex:2];
                [e setBuffer:b_part_ml offset:mlo atIndex:3]; [e setBuffer:b_part_o offset:poo atIndex:4]; [e setBytes:&ap length:sizeof(ap) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(split_g ? NSUInteger(n_heads / split_gt) : NSUInteger(n_heads), nblk, M)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (phase == 0) bar(e);
            if (phase != 1) {
                set_pso(e, pso_attn_merge);
                [e setBuffer:b_part_ml offset:mlo atIndex:0]; [e setBuffer:b_part_o offset:poo atIndex:1]; [e setBuffer:b_q offset:qo atIndex:2];
                [e setBuffer:b_att offset:qo atIndex:3]; [e setBytes:&ap length:sizeof(ap) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(n_heads, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
        } else if (phase == 2) {
            return;
        } else if (pf_flash && M > MAX_M && pos + M >= pf_min) {
            TrGQAParams gp{M, n_heads, n_kv_heads, pos, stride};
            set_pso(e, pf_w ? pso_pf_flash_w : pso_pf_flash);
            [e setBuffer:b_q offset:qo atIndex:0]; [e setBuffer:kc offset:koff atIndex:1];
            [e setBuffer:vc offset:koff atIndex:2]; [e setBuffer:b_att offset:qo atIndex:3];
            [e setBytes:&gp length:sizeof(gp) atIndex:4];
            const int qtile = pf_w ? 64 : 32;
            [e dispatchThreadgroups:MTLSizeMake((M + qtile - 1) / qtile, n_heads, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            TrGQAParams gp{M, n_heads, n_kv_heads, pos, stride};
            set_pso(e, pso_gqa);
            [e setBuffer:b_q offset:qo atIndex:0]; [e setBuffer:kc offset:koff atIndex:1];
            [e setBuffer:vc offset:koff atIndex:2]; [e setBuffer:b_att offset:qo atIndex:3];
            [e setBytes:&gp length:sizeof(gp) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(n_heads, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }
    void enc_rope_attn(id<MTLComputeCommandEncoder> e, int M, int l, int pos) {
        if (br_n == 0) {                                         // mode biasa: urutan dispatch + barrier persis seperti dulu
            enc_rope(e, M, l, pos, 0, k_caches[size_t(l)], v_caches[size_t(l)], 0, max_seq);
            bar(e);
            enc_attn(e, M, l, pos, 0, k_caches[size_t(l)], v_caches[size_t(l)], 0, max_seq, 0);
            bar(e);
            return;
        }
        // mode cabang: semua baris di posisi `pos`; tiap baris ke cache cabangnya. Dispatch per baris saling lepas
        // (menulis baris & cache berbeda) → tanpa barrier di antaranya.
        auto kv = [&](int i, id<MTLBuffer> __strong& kc, id<MTLBuffer> __strong& vc, size_t& off, int& stride) {   // ARC: __strong& eksplisit
            const int b = br_row[i];
            if (b == 0) { kc = k_caches[size_t(l)]; vc = v_caches[size_t(l)]; off = 0; stride = max_seq; }
            else { kc = br_kc[size_t(l)]; vc = br_vc[size_t(l)]; off = size_t(b - 1) * br_per(); stride = br_len; }
        };
        for (int i = 0; i < M; ++i) { id<MTLBuffer> kc, vc; size_t off; int st; kv(i, kc, vc, off, st); enc_rope(e, 1, l, pos, i, kc, vc, off, st); }
        bar(e);
        for (int i = 0; i < M; ++i) { id<MTLBuffer> kc, vc; size_t off; int st; kv(i, kc, vc, off, st); enc_attn(e, 1, l, pos, i, kc, vc, off, st, 1); }
        bar(e);
        if (attn_is_split(1, pos)) {   // split: semua parsial dulu (di atas), satu barrier, lalu semua merge
            for (int i = 0; i < M; ++i) { id<MTLBuffer> kc, vc; size_t off; int st; kv(i, kc, vc, off, st); enc_attn(e, 1, l, pos, i, kc, vc, off, st, 2); }
            bar(e);
        }
    }

    void enc_layer(id<MTLComputeCommandEncoder> e, int M, int l, int pos) {
        const auto& L = layers[l];
        NormParams np{dim, rms_eps};
        const bool lo = !lora_act.empty() && lora_layer_on[size_t(l)];   // kartu aktif di layer ini (1.8.6.dev2)
        // P4: jalur terfusi (decode, base bf16) — tanpa dispatch/barrier tambahan kecuali satu di titik o.
        const bool fz = lo && lora_fuse && M <= MAX_M && !lora_fused.empty() && lora_fused[size_t(l)].ok;
        const LoraFused* F = fz ? &lora_fused[size_t(l)] : nullptr;
        const int R = lora_rsum;
        if (fz) enc_rms_lora(e, M, L.in_norm, F->At_qkv, 3 * R, LK_Q * R);
        else {
            set_pso(e, pso_rms);
            [e setBuffer:b_x offset:0 atIndex:0]; [e setBuffer:L.in_norm.buf offset:L.in_norm.off atIndex:1];
            [e setBuffer:b_xn offset:0 atIndex:2]; [e setBytes:&np length:sizeof(np) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        bar(e);

        if (fz) {
            enc_dense_lora(e, M, b_xn, L.q, b_q, false, F->B[LK_Q], LK_Q * R);
            enc_dense_lora(e, M, b_xn, L.k, b_k, false, F->B[LK_K], LK_K * R);
            enc_dense_lora(e, M, b_xn, L.v, b_v, false, F->B[LK_V], LK_V * R);
            bar(e);
        } else {
        // Concurrent Q, K, V projections!
        enc_qmv(e, M, b_xn, L.q, b_q, false);
        enc_qmv(e, M, b_xn, L.k, b_k, false);
        enc_qmv(e, M, b_xn, L.v, b_v, false);
        if (lo) lora_down_keys(e, M, l, b_xn, dim, {LK_Q, LK_K, LK_V});
        bar(e);
        if (lo && (lora_has(l, LK_Q) || lora_has(l, LK_K) || lora_has(l, LK_V))) {
            lora_up_keys(e, M, l, {{LK_Q, b_q}, {LK_K, b_k}, {LK_V, b_v}});   // sebelum q/k-norm + RoPE
            bar(e);
        }
        }

        enc_rope_attn(e, M, l, pos);   // P6b: mode cabang best-of-k → per baris (cache & posisi cabang masing-masing)

        if (fz) {
            enc_down_t(e, M, b_att, L.o.K, F->At_o, LK_O * R);
            bar(e);
            enc_dense_lora(e, M, b_att, L.o, b_x, true, F->B[LK_O], LK_O * R);
            bar(e);
        } else {
            enc_qmv(e, M, b_att, L.o, b_x, true);
            if (lo) lora_down_keys(e, M, l, b_att, L.o.K, {LK_O});
            bar(e);
            if (lo && lora_has(l, LK_O)) { lora_up_keys(e, M, l, {{LK_O, b_x}}); bar(e); }
        }

        if (fz) enc_rms_lora(e, M, L.post_norm, F->At_gu, 2 * R, LK_GATE * R);
        else {
            set_pso(e, pso_rms);
            [e setBuffer:b_x offset:0 atIndex:0]; [e setBuffer:L.post_norm.buf offset:L.post_norm.off atIndex:1];
            [e setBuffer:b_xn offset:0 atIndex:2]; [e setBytes:&np length:sizeof(np) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        bar(e);

        if (fz) {
            enc_dense_lora(e, M, b_xn, L.gate, b_dg, false, F->B[LK_GATE], LK_GATE * R);
            enc_dense_lora(e, M, b_xn, L.up, b_du, false, F->B[LK_UP], LK_UP * R);
            bar(e);
            enc_silu_lora(e, M, L.gate.N, F->At_d, LK_DOWN * R);
            bar(e);
            enc_dense_lora(e, M, b_dense_h, L.down, b_x, true, F->B[LK_DOWN], LK_DOWN * R);
            bar(e);
            return;
        }

        if (lo && (lora_has(l, LK_GATE) || lora_has(l, LK_UP))) {
            // Kartu di gate/up: proyeksi terpisah (tanpa swiglu terfusi) agar suku kartu masuk SEBELUM silu.
            enc_qmv(e, M, b_xn, L.gate, b_dg, false);
            enc_qmv(e, M, b_xn, L.up, b_du, false);
            lora_down_keys(e, M, l, b_xn, dim, {LK_GATE, LK_UP});
            bar(e);
            lora_up_keys(e, M, l, {{LK_GATE, b_dg}, {LK_UP, b_du}});
            bar(e);
            const uint32_t n = uint32_t(M) * uint32_t(L.gate.N);
            set_pso(e, pso_silu_mul);
            [e setBuffer:b_dg offset:0 atIndex:0]; [e setBuffer:b_du offset:0 atIndex:1];
            [e setBuffer:b_dense_h offset:0 atIndex:2]; [e setBytes:&n length:sizeof(n) atIndex:3];
            [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            enc_swiglu(e, M, b_xn, L.gate, L.up, b_dense_h);
        }
        bar(e);
        enc_qmv(e, M, b_dense_h, L.down, b_x, true);
        if (lo) lora_down_keys(e, M, l, b_dense_h, L.down.K, {LK_DOWN});
        bar(e);
        if (lo && lora_has(l, LK_DOWN)) { lora_up_keys(e, M, l, {{LK_DOWN, b_x}}); bar(e); }
    }

    // head_last_only: lm_head + argmax/top-64 hanya untuk baris terakhir (prefill). Hasil di indeks 0.
    void run_step_m(const int32_t* ids, int M, int pos, int32_t* out_ids,
                    bool run_head, const RepRowsParams& rp, double* gpu_ms_out = nullptr,
                    bool want_top64 = false, int32_t* top64_ids_out = nullptr, float* top64_vals_out = nullptr,
                    bool prefill = false, bool head_last_only = false) {
        if (M < 1 || M > (prefill ? MAX_P : MAX_M) || pos < 0 || pos + M > max_seq) {
            fprintf(stderr, "✗ run_step di luar batas: pos=%d M=%d max_seq=%d\n", pos, M, max_seq);
            exit(1);
        }
        const auto t_enc0 = std::chrono::steady_clock::now();
        if (!pipe_in) memcpy([b_tok contents], ids, size_t(M) * sizeof(int32_t));
        @autoreleasepool {   // daemon jalan berjam-jam: lepas objek Metal sementara tiap langkah
        id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        QMVParams ep{dim, vocab, embed.gs_shift};
        int ebits = embed.bits;
        set_pso(e, embed.bits == 16 ? pso_embed_bf16 : pso_embed);
        if (pipe_in) [e setBuffer:b_ring offset:pipe_in_off atIndex:0];
        else         [e setBuffer:b_tok offset:0 atIndex:0];
        [e setBuffer:embed.w_buf offset:embed.w atIndex:1]; [e setBuffer:embed.s_buf offset:embed.s atIndex:2]; [e setBuffer:embed.b_buf offset:embed.b atIndex:3];
        [e setBuffer:b_x offset:0 atIndex:4]; [e setBytes:&ep length:sizeof(ep) atIndex:5]; [e setBytes:&ebits length:sizeof(ebits) atIndex:6];
        [e dispatchThreads:MTLSizeMake(dim, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        bar(e);
        if (prefill && b_audio && audio_n > 0 && pso_copy_h) {   // 1.8.5.dev5: injeksi embedding audio
            const int s0 = std::max(pos, audio_p0), s1 = std::min(pos + M, audio_p0 + audio_n);
            if (s0 < s1) {
                const uint32_t n = uint32_t(s1 - s0) * uint32_t(dim);
                set_pso(e, pso_copy_h);
                [e setBuffer:b_audio offset:size_t(s0 - audio_p0) * size_t(dim) * 2 atIndex:0];
                [e setBuffer:b_x offset:size_t(s0 - pos) * size_t(dim) * 2 atIndex:1];
                [e setBytes:&n length:sizeof(n) atIndex:2];
                [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(e);
            }
        }

        for (int l = 0; l < n_layers; ++l) {
            enc_layer(e, M, l, pos);
            const int k = (hidden_mode && l < int(hid_slot.size())) ? hid_slot[l] : -1;
            if (k >= 0) {   // encode_hidden dengan lapis: residual setelah lapis l → b_hid [K][M][dim]
                const uint32_t n = uint32_t(M) * uint32_t(dim);
                bar(e);
                set_pso(e, pso_copy_h);
                [e setBuffer:b_x offset:0 atIndex:0];
                [e setBuffer:b_hid offset:size_t(k) * size_t(M) * size_t(dim) * 2 atIndex:1];
                [e setBytes:&n length:sizeof(n) atIndex:2];
                [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(e);
            }
        }

        const int HM = head_last_only ? 1 : M;
        if (hidden_mode && !run_head) {   // encode_hidden: norm akhir untuk semua M baris → b_xn, tanpa lm_head
            NormParams np{dim, rms_eps};
            set_pso(e, pso_rms);
            [e setBuffer:b_x offset:0 atIndex:0]; [e setBuffer:fnorm_s.buf offset:fnorm_s.off atIndex:1];
            [e setBuffer:b_xn offset:0 atIndex:2]; [e setBytes:&np length:sizeof(np) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (run_head) {
            NormParams np{dim, rms_eps};
            set_pso(e, pso_rms);
            [e setBuffer:b_x offset:(head_last_only ? NSUInteger(M - 1) * NSUInteger(dim) * 2 : 0) atIndex:0];
            [e setBuffer:fnorm_s.buf offset:fnorm_s.off atIndex:1];
            [e setBuffer:b_xn offset:0 atIndex:2]; [e setBytes:&np length:sizeof(np) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(HM, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            bar(e);

            cur_head = true;
            enc_qmv(e, HM, b_xn, lm_head, b_logits, false);
            cur_head = false;
            bar(e);
            if (!head_last_only && rep_active(rp) && rp.M == M) {
                set_pso(e, pso_rep);
                [e setBuffer:b_logits offset:0 atIndex:0]; [e setBytes:&rp length:sizeof(rp) atIndex:1];
                [e dispatchThreads:MTLSizeMake(REP_WIN, M, 1) threadsPerThreadgroup:MTLSizeMake(REP_WIN, 1, 1)];
                bar(e);
            }
            if (want_top64) {
                if (topk2 && pso_tk1 && pso_tk2 && b_tk_v && HM <= MAX_M && tk_chunks > 1) {
                    set_pso(e, pso_tk1);
                    [e setBuffer:b_logits offset:0 atIndex:0]; [e setBuffer:b_tk_v offset:0 atIndex:1];
                    [e setBuffer:b_tk_i offset:0 atIndex:2];   [e setBuffer:b_tk_ev offset:0 atIndex:3];
                    [e setBytes:&vocab length:sizeof(vocab) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(tk_chunks, HM, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    bar(e);
                    set_pso(e, pso_tk2);
                    [e setBuffer:b_tk_v offset:0 atIndex:0]; [e setBuffer:b_tk_i offset:0 atIndex:1]; [e setBuffer:b_tk_ev offset:0 atIndex:2];
                    [e setBuffer:b_top64_ids offset:0 atIndex:3]; [e setBuffer:b_top64_vals offset:0 atIndex:4];
                    [e setBytes:&tk_chunks length:sizeof(tk_chunks) atIndex:5]; [e setBuffer:b_top64_flag offset:0 atIndex:6];
                    [e dispatchThreadgroups:MTLSizeMake(HM, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    set_pso(e, pso_topk64);
                    [e setBuffer:b_logits offset:0 atIndex:0]; [e setBuffer:b_top64_ids offset:0 atIndex:1];
                    [e setBuffer:b_top64_vals offset:0 atIndex:2]; [e setBytes:&vocab length:sizeof(vocab) atIndex:3];
                    [e setBuffer:b_top64_flag offset:0 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(HM, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            } else if (argmax2 && pso_am1 && pso_am2 && b_am_v && HM <= MAX_M && am_chunks > 1) {
                set_pso(e, pso_am1);
                [e setBuffer:b_logits offset:0 atIndex:0]; [e setBuffer:b_am_v offset:0 atIndex:1];
                [e setBuffer:b_am_i offset:0 atIndex:2]; [e setBytes:&vocab length:sizeof(vocab) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(am_chunks, HM, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(e);
                set_pso(e, pso_am2);
                [e setBuffer:b_am_v offset:0 atIndex:0]; [e setBuffer:b_am_i offset:0 atIndex:1];
                [e setBuffer:(pipe_out ? b_ring : b_out_tok) offset:(pipe_out ? pipe_out_off : 0) atIndex:2]; [e setBytes:&am_chunks length:sizeof(am_chunks) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(HM, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                set_pso(e, pso_argmax);
                [e setBuffer:b_logits offset:0 atIndex:0]; [e setBuffer:(pipe_out ? b_ring : b_out_tok) offset:(pipe_out ? pipe_out_off : 0) atIndex:1];
                [e setBytes:&vocab length:sizeof(vocab) atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake(HM, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        [e endEncoding];
        last_enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count();
        [cb commit];
        if (pipe_nowait) { pipe_cb[pipe_last_slot] = cb; return; }
        if (spin_wait) { while ([cb status] < MTLCommandBufferStatusCompleted) { __asm__ __volatile__("yield"); } }
        else [cb waitUntilCompleted];
        if (gpu_ms_out) *gpu_ms_out = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        last_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        if (run_head) {
            if (want_top64) {
                int32_t* ids64 = (int32_t*)[b_top64_ids contents];
                float* vals64  = (float*)[b_top64_vals contents];
                const int32_t* flags = (const int32_t*)[b_top64_flag contents];
                for (int m = 0; m < HM; ++m) if (flags[m]) cpu_top64(m, ids64 + m * 64, vals64 + m * 64);
                if (top64_ids_out)  memcpy(top64_ids_out,  ids64,  size_t(HM) * 64 * sizeof(int32_t));
                if (top64_vals_out) memcpy(top64_vals_out, vals64, size_t(HM) * 64 * sizeof(float));
                if (out_ids) for (int m = 0; m < HM; ++m) out_ids[m] = ids64[m * 64];
            } else if (out_ids) {
                memcpy(out_ids, [b_out_tok contents], size_t(HM) * sizeof(int32_t));
            }
        }
        }
    }


    // ─── Fase 0: biaya dispatch/barrier per token decode M=1 ───
    //   (a) step normal  (b) semua kernel kosong, grid & barrier sama  (c) seperti (b) tanpa barrier
    //   (d) waktu encode CPU per step. b = batas ATAS overhead GPU (di (a) sebagian bisa tumpang-tindih dengan kerja).
    void bench_overhead(int n) {
        if (!pso_null) { printf("▸ Overhead: null_kernel tidak tersedia\n"); return; }
        n = std::max(8, std::min(n, max_seq - 8));
        const RepRowsParams rp{};
        struct R { double wall = 0, gpu = 0, enc = 0; };
        long nd = 0, nb = 0;
        long ng[G_N] = {0};
        {   int32_t t = 9707; reset_states();
            const long d0 = n_disp, b0 = n_bar;
            for (int g = 0; g < G_N; ++g) n_disp_grp[g] = 0;
            ovh_count = true;
            run_step_m(&t, 1, 0, &t, true, rp);
            ovh_count = false;
            for (int g = 0; g < G_N; ++g) ng[g] = n_disp_grp[g];
            nd = n_disp - d0; nb = n_bar - b0; }
        auto run = [&](int mode) {
            R r; int32_t tok = 9707;
            ovh_mode = mode;
            for (int i = 0; i < 4; ++i) run_step_m(&tok, 1, i, &tok, true, rp);   // pemanasan
            reset_states(); tok = 9707;
            for (int i = 0; i < n; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                run_step_m(&tok, 1, i, &tok, true, rp);
                r.wall += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                r.gpu += last_gpu_ms; r.enc += last_enc_ms;
                if (mode) tok = 9707;          // kernel kosong tidak menulis token
            }
            ovh_mode = 0; reset_states();
            r.wall /= n; r.gpu /= n; r.enc /= n;
            return r;
        };
        const R a = run(0), b = run(1), c = run(2);
        printf("▸ Overhead/token [kelas: transformer, %d layer] (decode M=1, %d tok): %ld dispatch, %ld barrier per step\n", n_layers, n, nd, nb);
        printf("   (a) normal        : GPU %.3f ms | encode CPU %.3f ms | total %.3f ms\n", a.gpu, a.enc, a.wall);
        printf("   (b) kernel kosong : GPU %.3f ms -> %.2f us/dispatch (termasuk barrier) | total %.3f ms\n",
               b.gpu, nd ? 1e3 * b.gpu / double(nd) : 0.0, b.wall);
        printf("   (c) tanpa barrier : GPU %.3f ms -> barrier ~ %.2f us/buah, dispatch ~ %.2f us/buah\n",
               c.gpu, nb ? 1e3 * (b.gpu - c.gpu) / double(nb) : 0.0, nd ? 1e3 * c.gpu / double(nd) : 0.0);
        printf("   (d) encode CPU    : %.3f ms/token = %.0f%% dari total | celah total-GPU %.3f ms\n",
               a.enc, a.wall > 0 ? 100.0 * a.enc / a.wall : 0.0, a.wall - a.gpu);
        printf("   => kerja nyata ~ a-b = %.3f ms | overhead GPU (b) = %.0f%% dari GPU normal\n",
               a.gpu - b.gpu, a.gpu > 0 ? 100.0 * b.gpu / a.gpu : 0.0);
        // Fase 0b
        const R ee = run(3);
        printf("   (e) asli tanpa barrier: GPU %.3f ms -> biaya barrier nyata (termasuk drain) a-e = %.3f ms = %.2f us/barrier (%.0f%% dari GPU)\n",
               ee.gpu, a.gpu - ee.gpu, nb ? 1e3 * (a.gpu - ee.gpu) / double(nb) : 0.0,
               a.gpu > 0 ? 100.0 * (a.gpu - ee.gpu) / a.gpu : 0.0);
        printf("   (f) atribusi: kelompok dikosongkan -> GPU yang hilang (a-f), per dispatch\n");
        for (int g = 0; g < G_N; ++g) {
            if (ng[g] == 0) continue;
            ovh_grp = g; const R f = run(4); ovh_grp = -1;
            const double ms = a.gpu - f.gpu;
            printf("       %-13s %4ld disp : %7.3f ms (%3.0f%%) | %.2f us/disp\n", G_NAMES[g], ng[g], ms,
                   a.gpu > 0 ? 100.0 * ms / a.gpu : 0.0, 1e3 * ms / double(ng[g]));
        }
    }

    // Jalur cadangan exact untuk top-64 (dipakai hanya bila kernel menandai kemungkinan kandidat terlewat).
    void cpu_top64(int m, int32_t* ids, float* vals) const {
        const __fp16* row = (const __fp16*)[b_logits contents] + size_t(m) * size_t(vocab);
        std::vector<int32_t> idx(static_cast<size_t>(vocab));
        for (int i = 0; i < vocab; ++i) idx[size_t(i)] = i;
        const int k = std::min(64, vocab);
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int32_t a, int32_t b) {
            const float fa = float(row[a]), fb = float(row[b]);
            return fa > fb || (fa == fb && a < b);
        });
        for (int i = 0; i < 64; ++i) {
            ids[i]  = (i < k) ? idx[size_t(i)] : idx[0];
            vals[i] = (i < k) ? float(row[idx[size_t(i)]]) : -INFINITY;
        }
    }


    // Text encoder (Mage-Flow): hidden state setelah norm akhir untuk SEMUA token, posisi 0..L-1, tanpa lm_head.
    // KV yang terisi bukan percakapan → dibuang; snapshot prefix di RAM (ram_snap) tidak disentuh.
    // layers (opsional): indeks hidden_states gaya HF, 1..n_layers-1 = residual SETELAH lapis (indeks-1), tanpa norm
    // akhir (Krea 2 memakai 12 lapis). Kosong = norm akhir (Mage-Flow). Keluaran [L][K][dim] (K = 1 bila kosong).
    bool hidden_mode = false;
    std::vector<int> hid_slot;          // per lapis: slot keluaran atau -1
    id<MTLBuffer> b_hid = nil;
    size_t b_hid_bytes = 0;
    bool encode_hidden(const std::vector<int32_t>& ids, std::vector<float>& out, const std::vector<int>& layers = {}) {
        if (ids.empty() || int(ids.size()) + 9 > max_seq) return false;
        for (int32_t t : ids) if (t < 0 || t >= vocab) return false;
        for (int h : layers) if (h < 1 || h >= n_layers) return false;
        const int chunk_max = std::max(1, std::min(prefill_chunk, int(MAX_P)));
        const size_t K = layers.empty() ? 1 : layers.size();
        hid_slot.assign(size_t(n_layers), -1);
        for (size_t k = 0; k < layers.size(); ++k) {
            if (hid_slot[size_t(layers[k] - 1)] >= 0) return false;      // duplikat
            hid_slot[size_t(layers[k] - 1)] = int(k);
        }
        if (layers.empty()) hid_slot.clear();
        const size_t need = K * size_t(chunk_max) * size_t(dim) * 2;
        if (!layers.empty() && b_hid_bytes < need) {
            b_hid = [dev newBufferWithLength:need options:MTLResourceStorageModeShared];
            b_hid_bytes = b_hid ? need : 0;
            if (!b_hid) return false;
        }
        reset_states();
        hidden_mode = true;
        const RepRowsParams no_rp{};
        out.assign(ids.size() * K * size_t(dim), 0.0f);
        int pos = 0;
        for (size_t i = 0; i < ids.size(); i += size_t(chunk_max)) {
            const int chunk = int(std::min<size_t>(size_t(chunk_max), ids.size() - i));
            run_step_m(ids.data() + i, chunk, pos, nullptr, false, no_rp, nullptr, false, nullptr, nullptr, /*prefill=*/true, false);
            if (layers.empty()) {
                const __fp16* h = (const __fp16*)[b_xn contents];
                for (size_t j = 0; j < size_t(chunk) * size_t(dim); ++j) out[i * size_t(dim) + j] = float(h[j]);
            } else {
                const __fp16* h = (const __fp16*)[b_hid contents];       // [K][chunk][dim]
                for (size_t k = 0; k < K; ++k)
                    for (int r = 0; r < chunk; ++r)
                        for (int d = 0; d < dim; ++d)
                            out[((i + size_t(r)) * K + k) * size_t(dim) + size_t(d)] =
                                float(h[(k * size_t(chunk) + size_t(r)) * size_t(dim) + size_t(d)]);
            }
            pos += chunk;
        }
        hidden_mode = false;
        hid_slot.clear();
        reset_states();
        return true;
    }

    void prefill_range(const std::vector<int32_t>& pids, size_t start, size_t end, int& pos,
                       bool run_last_head, bool want_top64, int32_t* last_out_id,
                       int32_t* last_top64_ids, float* last_top64_vals) {
        const RepRowsParams no_rp{};
        const int chunk_max = std::max(1, std::min(prefill_chunk, int(MAX_P)));
        int32_t out_id = 0, t64_i[64]; float t64_v[64];
        for (size_t i = start; i < end; i += size_t(chunk_max)) {
            const int chunk = int(std::min<size_t>(size_t(chunk_max), end - i));
            const bool is_last = run_last_head && (i + size_t(chunk) == end);
            run_step_m(pids.data() + i, chunk, pos, &out_id, is_last, no_rp, nullptr,
                       is_last && want_top64, t64_i, t64_v, /*prefill=*/true, /*head_last_only=*/true);
            for (int c = 0; c < chunk; ++c) cached_ids.push_back(pids[i + size_t(c)]);
            pos += chunk;
            if (is_last) {
                if (last_out_id) *last_out_id = out_id;
                if (want_top64 && last_top64_ids && last_top64_vals) {
                    memcpy(last_top64_ids,  t64_i, 64 * sizeof(int32_t));
                    memcpy(last_top64_vals, t64_v, 64 * sizeof(float));
                }
            }
        }
    }

    bool fork_next = false;   // P6: diset per request dari payload "fork"
    int32_t prefill_incremental(const std::vector<int32_t>& pids, int prefix_len, int& pos_out, int& reused_out,
                                bool want_top64 = false, int32_t* last_top64_ids = nullptr, float* last_top64_vals = nullptr) {
        // Pure KV-Cache Transformer supports arbitrary-length LCP reuse directly (no DeltaNet rewind constraint!)
        if (live_sig != lora_sig) cached_ids.clear();   // KV live dihitung dengan set kartu lain → tidak dipakai ulang
        live_sig = lora_sig;
        size_t lcp_live = 0;
        while (lcp_live < cached_ids.size() && lcp_live < pids.size() && cached_ids[lcp_live] == pids[lcp_live]) lcp_live++;
        // P6 (best-of-k, opt-in 'fork'): prompt sama persis dengan awalan KV live → proses ulang token terakhir saja
        // (butuh logitnya). Tanpa flag: perilaku lama (prefill penuh) → regenerate biasa tetap identik bit.
        if (fork_next && lcp_live == pids.size() && lcp_live > 1) lcp_live = pids.size() - 1;
        fork_next = false;
        size_t lcp_snap = 0;
        if (ram_snap.valid() && snap_sig == lora_sig) {
            while (lcp_snap < ram_snap.ids.size() && lcp_snap < pids.size() && ram_snap.ids[lcp_snap] == pids[lcp_snap]) lcp_snap++;
        }
        bool hit_snap = (ram_snap.valid() && snap_sig == lora_sig && lcp_snap == ram_snap.ids.size() && lcp_snap > 0 && lcp_snap < pids.size());

        size_t start = 0;
        if (lcp_live > 0 && lcp_live < pids.size() && (!hit_snap || lcp_live >= lcp_snap)) {
            cached_ids.resize(lcp_live);
            start = lcp_live; reused_out = int(lcp_live);
        } else if (hit_snap) {
            restore_snapshot(ram_snap);
            start = lcp_snap; reused_out = int(lcp_snap);
        } else {
            reset_states(); start = 0; reused_out = 0;
        }

        int pos = int(start);
        int32_t out_tok = 0;
        if (prefix_len > 0 && size_t(prefix_len) < pids.size() && size_t(prefix_len) > start && !hit_snap) {
            prefill_range(pids, start, size_t(prefix_len), pos, false, false, nullptr, nullptr, nullptr);
            std::vector<int32_t> pfx_ids(pids.begin(), pids.begin() + prefix_len);
            capture_snapshot(ram_snap, pfx_ids, pos);
            snap_sig = lora_sig;
            start = size_t(prefix_len);
        }
        prefill_range(pids, start, pids.size(), pos, true, want_top64, &out_tok, last_top64_ids, last_top64_vals);
        pos_out = pos;
        return out_tok;
    }

    void measure_step_costs(double cost[9]) {
        int32_t d_in[8] = {16, 11, 220, 17, 11, 220, 18, 11}, d_out[8];
        const RepRowsParams no_rp{};
        for (int w = 0; w < 2; ++w) run_step_m(d_in, 4, 32, d_out, true, no_rp);
        for (int m : {1, 2, 4, 6, 8}) {
            std::vector<double> ts;
            for (int it = 0; it < 5; ++it) {
                auto a = std::chrono::high_resolution_clock::now();
                run_step_m(d_in, m, 32, d_out, true, no_rp);
                ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - a).count());
            }
            std::sort(ts.begin(), ts.end());
            cost[m] = ts[ts.size() / 2];
        }
        for (int m = 3; m <= 7; m += 2) cost[m] = 0.5 * (cost[m-1] + cost[m+1]);
        reset_states();
    }
};

struct SpecStats {
    std::vector<int32_t> tokens;
    double prefill_ms = 0.0, decode_ms = 0.0;
    int reused = 0, steps = 0, proposed = 0, accepted = 0;
};

static int choose_best_k(double alpha, const double cost[9], int max_k) {
    int best_k = 0; double best_tps = 1.0 / cost[1];
    for (int k = 1; k <= max_k; ++k) {
        double et = (alpha >= 0.999) ? (k + 1.0) : (1.0 - std::pow(alpha, k + 1)) / (1.0 - alpha);
        double tps = et / cost[k + 1];
        if (tps > best_tps) { best_tps = tps; best_k = k; }
    }
    return best_k;
}

static void build_target_probs(const float vals[64], const SamplingConfig& sc, float probs[64]) {
    if (sc.temperature <= 1e-4f) { probs[0] = 1.0f; for (int i = 1; i < 64; ++i) probs[i] = 0.0f; return; }
    const float inv_t = 1.0f / sc.temperature, mx = vals[0];
    float sum = 0.0f;
    for (int i = 0; i < 64; ++i) { float p = (vals[i] > -1e20f) ? std::exp((vals[i] - mx) * inv_t) : 0.0f; probs[i] = p; sum += p; }
    const float inv_s = 1.0f / std::max(sum, 1e-12f);
    for (int i = 0; i < 64; ++i) probs[i] *= inv_s;
    int k_lim = (sc.top_k > 0 && sc.top_k < 64) ? sc.top_k : 64;
    for (int i = k_lim; i < 64; ++i) probs[i] = 0.0f;
    if (sc.min_p > 0.0f) { float th = probs[0] * sc.min_p; for (int i = 1; i < k_lim; ++i) if (probs[i] < th) probs[i] = 0.0f; }
    if (sc.top_p > 0.0f && sc.top_p < 1.0f) {
        float csum = 0.0f; bool cut = false;
        for (int i = 0; i < k_lim; ++i) { if (cut) { probs[i] = 0.0f; continue; } csum += probs[i]; if (csum >= sc.top_p) cut = true; }
    }
    float fsum = 0.0f; for (int i = 0; i < 64; ++i) fsum += probs[i];
    if (fsum <= 1e-12f) { probs[0] = 1.0f; for (int i = 1; i < 64; ++i) probs[i] = 0.0f; }
    else { float inv_f = 1.0f / fsum; for (int i = 0; i < 64; ++i) probs[i] *= inv_f; }
}

static int32_t sample_categorical(const int32_t ids[64], const float probs[64], std::mt19937& rng, int exclude_idx = -1) {
    float total = 0.0f;
    for (int i = 0; i < 64; ++i) if (i != exclude_idx) total += probs[i];
    if (total <= 1e-12f) return ids[0];
    std::uniform_real_distribution<float> dist(0.0f, total);
    float r = dist(rng), acc = 0.0f;
    for (int i = 0; i < 64; ++i) { if (i == exclude_idx) continue; acc += probs[i]; if (r <= acc) return ids[i]; }
    return ids[0];
}

static SpecStats generate_adaptive(
    TransformerEngine& eng, const std::vector<int32_t>& pids, int prefix_len, int max_tokens,
    int max_spec, const SamplingConfig& sc, const double cost[9], bool stream_stdout, bool ignore_eos = false)
{
    SpecStats st;
    const bool do_sample = (sc.temperature > 1e-4f);
    std::mt19937 rng(sc.seed ? sc.seed : uint32_t(std::chrono::high_resolution_clock::now().time_since_epoch().count()));
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    int pos = 0; int32_t t64_ids[8 * 64]; float t64_vals[8 * 64];
    auto tp0 = std::chrono::high_resolution_clock::now();
    int32_t nxt = eng.prefill_incremental(pids, prefix_len, pos, st.reused, do_sample, t64_ids, t64_vals);
    st.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tp0).count();

    if (do_sample) { float probs[64]; build_target_probs(t64_vals, sc, probs); nxt = sample_categorical(t64_ids, probs, rng); }
    FastSuffixSpeculator sfx;
    for (int32_t t : pids) sfx.push(t);
    sfx.push(nxt);
    st.tokens.push_back(nxt);
    if (stream_stdout) { printf("{\"tok\":%d}\n", nxt); fflush(stdout); }

    OrderAlpha oa_local;
    const bool carry_oa = stream_stdout && !g_req_fresh_oa;
    if (carry_oa) g_daemon_oa.forget(0.95);
    OrderAlpha& oa = carry_oa ? g_daemon_oa : oa_local;   // daemon: dibawa antar-permintaan; bench: segar
    int32_t batch[8], out_ids[8];
    auto td0 = std::chrono::high_resolution_clock::now();

    while ((ignore_eos || !eng.is_eos(nxt)) && int(st.tokens.size()) < max_tokens && pos < eng.max_seq - 9 && !g_cancel.load(std::memory_order_relaxed)) {
        int rem = max_tokens - int(st.tokens.size());
        const int ord = (max_spec > 0) ? sfx.match_order() : 0;
        const int kk = ord ? std::min(choose_best_k(oa.alpha(ord), cost, max_spec), rem) : 0;
        auto draft = sfx.propose(kk);
        int M = 1 + int(draft.size());
        batch[0] = nxt;
        for (int i = 0; i < int(draft.size()); ++i) batch[1 + i] = draft[i];
        st.proposed += (M - 1);

        const RepRowsParams rp = build_rep_rows(st.tokens, batch, M, eng.vocab, sc.rep_pen);
        if (eng.pipe && !do_sample && M == 1 && !rep_active(rp) && rem >= 2) {
            // 1.8.4.dev18: rantai greedy berpipa. Tiap langkah = konsumsi nxt di pos → satu token; langkah berikutnya
            // (konsumsi token itu di pos+1) sudah dikirim sebelum token itu dibaca CPU. Keluar ke loop biasa bila
            // spekulasi punya draf, atau berhenti (EOS/max/cancel; langkah yang sedang jalan dibuang, KV-nya di luar pos).
            int slot = 0;
            eng.pipe_submit(&nxt, 0, pos, slot);
            while (true) {
                const bool chain = int(st.tokens.size()) + 1 < max_tokens && pos + 1 < eng.max_seq - 9;
                if (chain) eng.pipe_submit(nullptr, slot, pos + 1, slot ^ 1);
                const int32_t tok = eng.pipe_wait(slot);
                st.steps++;
                eng.cached_ids.push_back(nxt); pos += 1;
                st.tokens.push_back(tok); sfx.push(tok); nxt = tok;
                if (stream_stdout) { printf("{\"tok\":%d}\n", tok); fflush(stdout); }
                if (!chain) break;
                const bool stop = (!ignore_eos && eng.is_eos(tok)) || int(st.tokens.size()) >= max_tokens
                               || g_cancel.load(std::memory_order_relaxed);
                const int ord2 = (!stop && max_spec > 0) ? sfx.match_order() : 0;
                const bool want_draft = ord2 && choose_best_k(oa.alpha(ord2), cost, max_spec) > 0;
                if (stop) { eng.pipe_wait(slot ^ 1); break; }      // hasil dibuang; KV di pos (di luar cached_ids) tertimpa nanti
                slot ^= 1;
                if (want_draft) {                                    // selesaikan langkah yang sedang jalan, lalu ke loop biasa
                    const int32_t t2 = eng.pipe_wait(slot);
                    st.steps++;
                    eng.cached_ids.push_back(nxt); pos += 1;
                    st.tokens.push_back(t2); sfx.push(t2); nxt = t2;
                    if (stream_stdout) { printf("{\"tok\":%d}\n", t2); fflush(stdout); }
                    break;
                }
            }
            continue;
        }
        eng.run_step_m(batch, M, pos, out_ids, true, rp, nullptr, do_sample, t64_ids, t64_vals);
        st.steps++;

        std::vector<int32_t> emitted; int acc = 0; bool was_rejected = false;
        if (!do_sample) {
            while (acc < M - 1 && batch[1 + acc] == out_ids[acc]) { emitted.push_back(out_ids[acc]); acc++; }
            emitted.push_back(out_ids[acc]);
            was_rejected = (acc < M - 1);
        } else {
            bool rejected = false;
            for (int i = 0; i < M - 1; ++i) {
                float probs[64]; build_target_probs(t64_vals + i * 64, sc, probs);
                int32_t d_tok = batch[1 + i]; int d_idx = -1;
                for (int j = 0; j < 64; ++j) if (t64_ids[i * 64 + j] == d_tok) { d_idx = j; break; }
                float p_d = (d_idx >= 0) ? probs[d_idx] : 0.0f;
                if (u01(rng) < p_d) { emitted.push_back(d_tok); acc++; }
                else { emitted.push_back(sample_categorical(t64_ids + i * 64, probs, rng, d_idx)); rejected = true; was_rejected = true; break; }
            }
            if (!rejected) {
                float probs[64]; build_target_probs(t64_vals + (M - 1) * 64, sc, probs);
                emitted.push_back(sample_categorical(t64_ids + (M - 1) * 64, probs, rng));
            }
        }
        st.accepted += acc;
        int n_emit = int(emitted.size());
        // Potong di EOS / max_tokens SEBELUM mencatat state: input batch[0..n_keep-1] = yang resmi masuk
        // KV, cached_ids dan pos. Token terakhir yang dipancarkan belum menjadi input → percakapan
        // berikutnya (yang memuat token itu) tetap cocok sebagai prefix dan cache bisa dipakai ulang.
        int n_keep = n_emit;
        for (int i = 0; i < n_emit; ++i) {
            if ((!ignore_eos && eng.is_eos(emitted[i])) || int(st.tokens.size()) + i + 1 >= max_tokens) { n_keep = i + 1; break; }
        }
        if (ord > 0 && M > 1) oa.update(ord, acc, was_rejected);
        for (int i = 0; i < n_keep; ++i) eng.cached_ids.push_back(batch[i]);

        for (int i = 0; i < n_keep; ++i) {
            int32_t tok = emitted[i];
            st.tokens.push_back(tok); sfx.push(tok); nxt = tok;
            if (stream_stdout) { printf("{\"tok\":%d}\n", tok); fflush(stdout); }
        }
        pos += n_keep;
    }
    st.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - td0).count();
    return st;
}

// P6b: best-of-k paralel. Prefill sekali, k token pertama dari distribusi yang sama (rng cabang m = seed + m, satu
// panggilan sample per token — sama persis dengan kandidat berurutan tanpa spekulasi), lalu tiap langkah satu
// run_step_m untuk semua cabang yang masih hidup (EOS / max_tokens → keluar dari batch). Keluaran {"tok":t,"b":m}.
// Kembali false bila tidak bisa (memori cabang) → pemanggil memakai jalur biasa.
struct BranchStats { double prefill_ms = 0, decode_ms = 0; int reused = 0, steps = 0, total = 0; std::vector<int> ntok; };
static bool generate_branches(TransformerEngine& eng, const std::vector<int32_t>& pids, int prefix_len, int k, int max_tokens,
                              const SamplingConfig& sc, BranchStats& bs)
{
    const bool do_sample = (sc.temperature > 1e-4f);
    const uint32_t base_seed = sc.seed ? sc.seed : uint32_t(std::chrono::high_resolution_clock::now().time_since_epoch().count());
    std::vector<std::mt19937> rng;
    for (int m = 0; m < k; ++m) rng.emplace_back(sc.seed ? base_seed + uint32_t(m) : base_seed + uint32_t(m) * 7919u);
    int pos = 0; int32_t t64_ids[8 * 64]; float t64_vals[8 * 64], probs[64];
    auto tp0 = std::chrono::high_resolution_clock::now();
    int32_t nxt = eng.prefill_incremental(pids, prefix_len, pos, bs.reused, do_sample, t64_ids, t64_vals);
    bs.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tp0).count();
    if (!eng.br_begin(k, pos, pos + max_tokens + 1)) return false;

    std::vector<std::vector<int32_t>> toks;   // (bukan toks(size_t(k)): most vexing parse → dibaca deklarasi fungsi)
    toks.resize(static_cast<size_t>(k));
    std::vector<int> live;
    int consumed0 = 0;                                  // input yang masuk KV cabang 0 (= cache utama)
    for (int m = 0; m < k; ++m) {
        int32_t t = nxt;
        if (do_sample) { build_target_probs(t64_vals, sc, probs); t = sample_categorical(t64_ids, probs, rng[size_t(m)]); }
        toks[size_t(m)].push_back(t);
        printf("{\"tok\":%d,\"b\":%d}\n", t, m);
        if (!eng.is_eos(t) && max_tokens > 1) live.push_back(m);
    }
    fflush(stdout);
    int32_t batch[8], out_ids[8];
    const RepRowsParams no_rp{};
    auto td0 = std::chrono::high_resolution_clock::now();
    while (!live.empty() && pos < eng.max_seq - 9 && !g_cancel.load(std::memory_order_relaxed)) {
        const int M = int(live.size());
        for (int i = 0; i < M; ++i) { batch[i] = toks[size_t(live[size_t(i)])].back(); eng.br_row[i] = live[size_t(i)]; }
        eng.run_step_m(batch, M, pos, out_ids, true, no_rp, nullptr, do_sample, t64_ids, t64_vals);
        bs.steps++;
        if (live[0] == 0) consumed0++;
        pos += 1;
        std::vector<int> next;
        for (int i = 0; i < M; ++i) {
            const int m = live[size_t(i)];
            int32_t t = out_ids[i];
            if (do_sample) { build_target_probs(t64_vals + i * 64, sc, probs); t = sample_categorical(t64_ids + i * 64, probs, rng[size_t(m)]); }
            toks[size_t(m)].push_back(t);
            printf("{\"tok\":%d,\"b\":%d}\n", t, m);
            if (!eng.is_eos(t) && int(toks[size_t(m)].size()) < max_tokens) next.push_back(m);
        }
        fflush(stdout);
        live.swap(next);
    }
    bs.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - td0).count();
    eng.br_n = 0;
    // cache utama = prompt + input cabang 0 → giliran berikut yang melanjutkan kandidat 0 memakai ulang KV-nya
    for (int i = 0; i < consumed0; ++i) eng.cached_ids.push_back(toks[0][size_t(i)]);
    for (int m = 0; m < k; ++m) { bs.ntok.push_back(int(toks[size_t(m)].size())); bs.total += int(toks[size_t(m)].size()); }
    return true;
}

// Constrained decoding (lockstep, response_format JSON): tiap langkah engine mengirim top-64 kandidat
// {"cand":[id…],"lv":[logit…]} lalu MENUNGGU satu baris dari Python: {"allow":[indeks…]} (hanya kandidat itu yang
// boleh — sampling dengan kode yang sama: suhu/top-k/top-p/min-p/seed; greedy = kandidat sah tertinggi),
// {"force":id} (token di luar top-64, mis. karakter struktural wajib), atau {"stop":true}. Token terpilih dikirim
// {"tok":id}. Tanpa spekulasi/pipa (tiap token butuh keputusan grammar). Kembali jumlah token.
static int generate_lockstep(TransformerEngine& eng, const std::vector<int32_t>& pids, int prefix_len, int max_tokens,
                             const SamplingConfig& sc, double& prefill_ms, double& decode_ms, int& reused, int& forced)
{
    const bool do_sample = (sc.temperature > 1e-4f);
    std::mt19937 rng(sc.seed ? sc.seed : uint32_t(std::chrono::high_resolution_clock::now().time_since_epoch().count()));
    int pos = 0; int32_t t64_ids[64]; float t64_vals[64], probs[64];
    auto tp0 = std::chrono::high_resolution_clock::now();
    eng.prefill_incremental(pids, prefix_len, pos, reused, true, t64_ids, t64_vals);
    prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tp0).count();
    auto td0 = std::chrono::high_resolution_clock::now();
    const RepRowsParams no_rp{};
    int n = 0; forced = 0;
    std::string line;
    while (n < max_tokens && pos < eng.max_seq - 9 && !g_cancel.load(std::memory_order_relaxed)) {
        std::string c = "{\"cand\":[";
        for (int i = 0; i < 64; ++i) c += (i ? "," : "") + std::to_string(t64_ids[i]);
        c += "],\"lv\":[";
        char buf[32];
        for (int i = 0; i < 64; ++i) { snprintf(buf, sizeof(buf), "%s%.4g", i ? "," : "", t64_vals[i]); c += buf; }
        c += "]}\n";
        fputs(c.c_str(), stdout); fflush(stdout);
        if (!std::getline(std::cin, line)) break;
        NSDictionary* d = [NSJSONSerialization JSONObjectWithData:[NSData dataWithBytes:line.data() length:line.size()] options:0 error:nil];
        if (![d isKindOfClass:[NSDictionary class]] || [d[@"stop"] boolValue]) break;
        int32_t tok = -1;
        if (d[@"force"]) { tok = int32_t([d[@"force"] intValue]); forced++; }
        else {
            NSArray* al = d[@"allow"];
            if (![al isKindOfClass:[NSArray class]] || al.count == 0) break;
            bool ok[64] = {false};
            for (id v in al) { const int k = [v intValue]; if (k >= 0 && k < 64) ok[k] = true; }
            if (!do_sample) { for (int i = 0; i < 64 && tok < 0; ++i) if (ok[i]) tok = t64_ids[i]; }
            else {
                float masked[64];
                for (int i = 0; i < 64; ++i) masked[i] = ok[i] ? t64_vals[i] : -1e30f;
                // top-64 terurut menurun; setelah masking urutan tetap → filter sampling berlaku atas kandidat SAH
                int32_t ids2[64]; float vals2[64]; int m = 0;
                for (int i = 0; i < 64; ++i) if (ok[i]) { ids2[m] = t64_ids[i]; vals2[m] = masked[i]; ++m; }
                for (int i = m; i < 64; ++i) { ids2[i] = ids2[0]; vals2[i] = -1e30f; }
                build_target_probs(vals2, sc, probs);
                tok = sample_categorical(ids2, probs, rng);
            }
        }
        if (tok < 0) break;
        printf("{\"tok\":%d}\n", tok); fflush(stdout);
        ++n;
        int32_t out_id = 0;
        eng.run_step_m(&tok, 1, pos, &out_id, true, no_rp, nullptr, true, t64_ids, t64_vals);
        eng.cached_ids.push_back(tok);
        pos += 1;
    }
    decode_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - td0).count();
    return n;
}

#include "audio.h"   // 1.8.5.dev4: encoder audio Qwen3-ASR (hanya dipakai untuk model ASR)

// 1.8.6.dev2: uji kernel kartu terhadap vektor golden (bihaba-golden/1): x (M×K, BF16), A, B (f32), y_base, y_lora
// (BF16). y_base = W·x dengan W modul base (layer, kunci); y_lora = y_base + mult·((x·A)·B). Mencetak satu baris JSON.
static int lora_kernel_test(TransformerEngine& eng, const std::string& file, int layer, const std::string& key, float mult) {
    std::string err, dt;
    std::vector<int64_t> shx, sha, shb, shy, shl;
    std::vector<uint8_t> x, a, b, yb, yl;
    if (!lora_st_read(file, "kernel.x", dt, shx, x, err) || dt != "BF16" ||
        !lora_st_read(file, "kernel.a", dt, sha, a, err) || dt != "F32" ||
        !lora_st_read(file, "kernel.b", dt, shb, b, err) || dt != "F32" ||
        !lora_st_read(file, "kernel.y_base", dt, shy, yb, err) || dt != "BF16" ||
        !lora_st_read(file, "kernel.y_lora", dt, shl, yl, err) || dt != "BF16") {
        fprintf(stderr, "✗ lora-test: %s (dtype %s)\n", err.c_str(), dt.c_str()); return 1;
    }
    const int ki = lora_key_index(key);
    if (ki < 0 || layer < 0 || layer >= eng.n_layers) { fprintf(stderr, "✗ lora-test: modul %d/%s tidak dikenal\n", layer, key.c_str()); return 1; }
    const QTensor& W = *eng.lora_target(layer, ki);
    const int M = int(shx[0]), K = int(shx[1]), R = int(sha[1]), N = int(shb[1]);
    if (K != W.K || N != W.N || int(sha[0]) != K || int(shb[0]) != R || int(shy[0]) != M || int(shy[1]) != N) {
        fprintf(stderr, "✗ lora-test: bentuk tidak cocok (x %dx%d, A %lldx%d, B %dx%d, W %d→%d)\n", M, K,
                (long long)sha[0], R, int(shb[0]), N, W.K, W.N); return 1;
    }
    id<MTLDevice> dev = eng.dev;
    id<MTLBuffer> bx = [dev newBufferWithLength:size_t(M) * K * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [dev newBufferWithLength:size_t(M) * N * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> ba = [dev newBufferWithBytes:a.data() length:a.size() options:MTLResourceStorageModeShared];
    id<MTLBuffer> bb = [dev newBufferWithBytes:b.data() length:b.size() options:MTLResourceStorageModeShared];
    id<MTLBuffer> bt = [dev newBufferWithLength:size_t(M) * R * 4 options:MTLResourceStorageModeShared];
    {   uint16_t* h = (uint16_t*)[bx contents]; const uint16_t* src = (const uint16_t*)x.data();
        for (int i = 0; i < M * K; ++i) h[i] = f32_to_f16_bits(bf16_to_f32(src[i])); }
    auto half_at = [](id<MTLBuffer> buf, int i) -> float { __fp16 v; memcpy(&v, (const char*)[buf contents] + size_t(i) * 2, 2); return float(v); };
    auto run = [&](bool lora) {
        id<MTLCommandBuffer> cb = [eng.queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!lora) eng.enc_qmv(e, M, bx, W, by, false);
        else {
            eng.enc_lora_down(e, M, bx, 0, K, ba, R, bt, R, 0, mult);
            eng.bar(e);
            eng.enc_lora_up(e, M, bt, R, 0, bb, R, N, by, 0);
        }
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    };
    run(false);
    std::vector<float> ours_base(size_t(M) * N), ours_lora(size_t(M) * N);
    for (int i = 0; i < M * N; ++i) ours_base[size_t(i)] = half_at(by, i);
    run(true);                                   // by += lora (di atas y_base kita)
    for (int i = 0; i < M * N; ++i) ours_lora[size_t(i)] = half_at(by, i);
    const uint16_t* gb = (const uint16_t*)yb.data(); const uint16_t* gl = (const uint16_t*)yl.data();
    double e_base = 0, e_lora = 0, e_delta = 0, d_max = 0, y_max = 0;
    for (int i = 0; i < M * N; ++i) {
        const double g0 = bf16_to_f32(gb[i]), g1 = bf16_to_f32(gl[i]);
        const double o0 = ours_base[size_t(i)], o1 = ours_lora[size_t(i)];
        e_base  = std::max(e_base,  std::fabs(o0 - g0));
        e_lora  = std::max(e_lora,  std::fabs(o1 - g1));
        e_delta = std::max(e_delta, std::fabs((o1 - o0) - (g1 - g0)));
        d_max   = std::max(d_max,   std::fabs(g1 - g0));
        y_max   = std::max(y_max,   std::fabs(g0));
    }
    printf("{\"lora_test\":true,\"module\":\"%d.%s\",\"M\":%d,\"K\":%d,\"R\":%d,\"N\":%d,\"mult\":%g,"
           "\"err_base\":%.6f,\"err_lora\":%.6f,\"err_delta\":%.6f,\"delta_max\":%.6f,\"y_max\":%.6f}\n",
           layer, key.c_str(), M, K, R, N, mult, e_base, e_lora, e_delta, d_max, y_max);
    return 0;
}

int main(int argc, char** argv) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    {   // SA_RESTART: read() stdin & write() stdout yang terinterupsi dilanjutkan, bukan gagal EINTR
        struct sigaction sa{};
        sa.sa_handler = on_sigusr1; sa.sa_flags = SA_RESTART; sigemptyset(&sa.sa_mask);
        sigaction(SIGUSR1, &sa, nullptr);
    }
    @autoreleasepool {
        if (argc < 2) {
            printf("Usage: %s <model_dir> [--bench 128] [--daemon] [--spec 7] [--max-seq 4096] [--prefill-chunk 128 (1..512)] [--rep-penalty 1.0]\n", argv[0]);
            return 1;
        }
        std::string model_path = argv[1], state_path = "", audio_test, audio_oracle, asr_wav, asr_ids;
        int asr_max_tokens = 4096;
        bool daemon_mode = false, willneed = false;
        std::vector<std::string> card_args;            // 1.8.6.dev2: --card nama=path[,skala] (boleh berulang)
        std::vector<std::string> merge_args;           //             --merge nama[:alpha] (varian lebur)
        bool card_check = false;
        std::string lora_test, lora_key = "q_proj";
        int lora_layer = 9; float lora_mult = 2.0f;
        int bench_toks = 0, max_spec = 7, req_max_seq = 4096, prefill_chunk = 128;
        SamplingConfig def_sc;
        for (int i = 2; i < argc; ++i) {
            if (strcmp(argv[i], "--daemon") == 0) daemon_mode = true;
            else if (strcmp(argv[i], "--willneed") == 0) willneed = true;
            else if (strcmp(argv[i], "--card") == 0 && i + 1 < argc) card_args.push_back(argv[++i]);
            else if (strcmp(argv[i], "--card-check") == 0) card_check = true;
            else if (strcmp(argv[i], "--merge") == 0 && i + 1 < argc) merge_args.push_back(argv[++i]);
            else if (strcmp(argv[i], "--lora-test") == 0 && i + 1 < argc) lora_test = argv[++i];
            else if (strcmp(argv[i], "--lora-layer") == 0 && i + 1 < argc) lora_layer = atoi(argv[++i]);
            else if (strcmp(argv[i], "--lora-key") == 0 && i + 1 < argc) lora_key = argv[++i];
            else if (strcmp(argv[i], "--lora-mult") == 0 && i + 1 < argc) lora_mult = float(atof(argv[++i]));
            else if (strcmp(argv[i], "--bench") == 0 && i + 1 < argc) bench_toks = atoi(argv[++i]);
            else if (strcmp(argv[i], "--spec") == 0 && i + 1 < argc) max_spec = std::min(7, std::max(0, atoi(argv[++i])));
            else if (strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) req_max_seq = atoi(argv[++i]);
            else if (strcmp(argv[i], "--state") == 0 && i + 1 < argc) state_path = argv[++i];
            else if (strcmp(argv[i], "--rep-penalty") == 0 && i + 1 < argc) def_sc.rep_pen = atof(argv[++i]);
            else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) def_sc.temperature = atof(argv[++i]);
            else if (strcmp(argv[i], "--audio-enc-test") == 0 && i + 1 < argc) audio_test = argv[++i];
            else if (strcmp(argv[i], "--oracle") == 0 && i + 1 < argc) audio_oracle = argv[++i];
            else if (strcmp(argv[i], "--asr-test") == 0 && i + 1 < argc) asr_wav = argv[++i];
            else if (strcmp(argv[i], "--ids") == 0 && i + 1 < argc) asr_ids = argv[++i];
            else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) asr_max_tokens = atoi(argv[++i]);
            else if (strcmp(argv[i], "--prefill-chunk") == 0 && i + 1 < argc)
                prefill_chunk = std::min(int(TransformerEngine::MAX_P), std::max(1, atoi(argv[++i])));
        }
        if (req_max_seq < 64) { fprintf(stderr, "--max-seq minimal 64\n"); return 1; }
        if (!audio_test.empty()) return audio_enc_test(model_path, audio_test, audio_oracle);   // tanpa decoder

        TransformerEngine eng;
        eng.prefill_chunk = prefill_chunk;
        if (!eng.load(model_path, willneed, req_max_seq)) return 1;
        for (const std::string& ca : card_args) {      // nama=path[,skala]
            const size_t eq = ca.find('=');
            if (eq == std::string::npos) { fprintf(stderr, "✗ --card butuh nama=path[,skala]: %s\n", ca.c_str()); return 1; }
            std::string nm = ca.substr(0, eq), fp = ca.substr(eq + 1);
            float sc = 0.0f;
            const size_t cm = fp.rfind(',');
            if (cm != std::string::npos) { sc = float(atof(fp.c_str() + cm + 1)); fp = fp.substr(0, cm); }
            LoraCard c;
            std::string err;
            if (!c.load(eng.dev, nm, fp, eng.n_layers, sc)) { fprintf(stderr, "✗ kartu %s: %s\n", nm.c_str(), c.err.c_str()); return 1; }
            const int n_mod = c.n_mod, rank = c.rank, first = c.first, last = c.last; const float scale = c.scale;
            const size_t bytes = c.bytes;
            if (!eng.add_card(std::move(c), err)) { fprintf(stderr, "✗ %s\n", err.c_str()); return 1; }
            fprintf(stderr, "▸ kartu %s: %d modul, rank %d, layer %d–%d, scale %g, %.1f MB\n", nm.c_str(), n_mod, rank, first, last,
                    scale, bytes / 1e6);
            if (card_check)
                printf("{\"card\":\"%s\",\"modules\":%d,\"rank\":%d,\"first\":%d,\"last\":%d,\"scale\":%g,\"bytes\":%zu}\n",
                       nm.c_str(), n_mod, rank, first, last, scale, bytes);
        }
        eng.lora_finalize();
        for (const std::string& ma : merge_args) {      // nama[:alpha]
            const size_t cl = ma.find(':');
            const std::string nm = ma.substr(0, cl);
            const float al = (cl == std::string::npos) ? 1.0f : float(atof(ma.c_str() + cl + 1));
            std::string err;
            const auto tm0 = std::chrono::high_resolution_clock::now();
            if (!eng.merge_card(nm, al, err)) { fprintf(stderr, "✗ %s\n", err.c_str()); return 1; }
            fprintf(stderr, "▸ kartu %s dilebur (alpha %g) dalam %.0f ms\n", nm.c_str(), al,
                    std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tm0).count());
        }
        if (card_check) return 0;
        if (!lora_test.empty()) return lora_kernel_test(eng, lora_test, lora_layer, lora_key, lora_mult);
        if (!asr_wav.empty()) {   // 1.8.5.dev5: uji ASR ujung-ke-ujung (prompt id dari skrip Python, keluaran id JSON)
            std::vector<int32_t> ids;
            {   FILE* f = fopen(asr_ids.c_str(), "r"); int v;
                if (!f) { fprintf(stderr, "--ids tidak bisa dibuka\n"); return 1; }
                while (fscanf(f, "%d", &v) == 1) ids.push_back(v);
                fclose(f); }
            std::string err; int sr = 0; std::vector<float> wav;
            if (!audio_read_wav(asr_wav, wav, sr, err) || sr != 16000) { fprintf(stderr, "audio: %s (sr %d)\n", err.c_str(), sr); return 1; }
            const auto t0 = std::chrono::high_resolution_clock::now();
            AudioMel melx; std::vector<float> mel; int T = 0; melx.compute(wav, mel, T);
            const auto tm = std::chrono::high_resolution_clock::now();
            AudioTower at;
            if (!at.load(model_path, eng.dev)) { fprintf(stderr, "audio: %s\n", at.err.c_str()); return 1; }
            const auto t1 = std::chrono::high_resolution_clock::now();
            std::vector<float> af; int N = 0; double enc_gpu = 0;
            if (!at.run(mel, T, af, N, &enc_gpu)) { fprintf(stderr, "audio: %s\n", at.err.c_str()); return 1; }
            if (at.out_dim != eng.dim) { fprintf(stderr, "audio: out_dim %d != dim %d\n", at.out_dim, eng.dim); return 1; }
            int p0 = -1, cnt = 0;
            for (size_t i = 0; i < ids.size(); ++i) if (ids[i] == 151676) { if (p0 < 0) p0 = int(i); ++cnt; }
            if (cnt != N || p0 < 0) { fprintf(stderr, "audio: %d token <|audio_pad|> di prompt, encoder %d\n", cnt, N); return 1; }
            eng.b_audio = [eng.dev newBufferWithLength:size_t(N) * eng.dim * 2 options:MTLResourceStorageModeShared];
            { uint16_t* h = (uint16_t*)[eng.b_audio contents]; for (size_t i = 0; i < af.size(); ++i) h[i] = f32_to_f16_bits(af[i]); }
            eng.audio_p0 = p0; eng.audio_n = N;
            const auto t2 = std::chrono::high_resolution_clock::now();
            eng.reset_states(); int pos = 0; int32_t tok = 0;
            eng.prefill_range(ids, 0, ids.size(), pos, true, false, &tok, nullptr, nullptr);
            eng.b_audio = nil; eng.audio_n = 0;
            const auto t3 = std::chrono::high_resolution_clock::now();
            std::vector<int32_t> outv{tok};
            const int lim = std::min(asr_max_tokens, eng.max_seq - pos - 9);
            if (!eng.is_eos(tok) && lim > 1) {   // decode greedy berpipa (1.8.4.dev18)
                int slot = 0; const int32_t t0k = tok;
                eng.pipe_submit(&t0k, 0, pos, slot);
                for (int i = 1; i < lim; ++i) {
                    const bool chain = i + 1 < lim;
                    if (chain) eng.pipe_submit(nullptr, slot, pos + 1, slot ^ 1);
                    const int32_t t = eng.pipe_wait(slot); ++pos; outv.push_back(t);
                    if (eng.is_eos(t)) { if (chain) eng.pipe_wait(slot ^ 1); break; }
                    if (!chain) break;
                    slot ^= 1;
                }
            }
            const auto t4 = std::chrono::high_resolution_clock::now();
            auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            printf("ASR:{\"mel_ms\":%.1f,\"enc_wall_ms\":%.1f,\"enc_gpu_ms\":%.1f,\"mel_load_ms\":%.1f,\"prefill_ms\":%.1f,\"decode_ms\":%.1f,\"prompt\":%zu,\"audio_tok\":%d,\"ids\":[",
                   ms(t0, tm), ms(t1, t2), enc_gpu, ms(t0, t1), ms(t2, t3), ms(t3, t4), ids.size(), N);
            for (size_t i = 0; i < outv.size(); ++i) printf(i ? ",%d" : "%d", outv[i]);
            printf("]}\n");
            return 0;
        }
        if (!state_path.empty() && eng.load_snapshot_file(eng.ram_snap, state_path)) {
            fprintf(stderr, "▸ Loaded Baked KV State: %s (%d toks, %.1f MB)\n", state_path.c_str(), eng.ram_snap.pos, eng.ram_snap.bytes() / 1e6);
        }

        double cost[9] = {0};
        eng.measure_step_costs(cost);

        if (bench_toks > 0 && !daemon_mode) {
            if (const char* lv = getenv("BIHABA_BENCH_LONG")) {   // 1.8.2.dev5: adu konteks panjang ≈ mlx_lm.benchmark -p L -g T
                const int L = std::min(atoi(lv), eng.max_seq - bench_toks - 16);
                if (L > 0) {
                    const RepRowsParams rpl{};
                    std::vector<int32_t> lp(static_cast<size_t>(L));
                    for (size_t i = 0; i < lp.size(); ++i) lp[i] = int32_t((i * 7919u + 13u) % uint32_t(std::min(eng.vocab, 150000)));
                    {   // pemanasan singkat (seperti warmup mlx_lm.benchmark)
                        std::vector<int32_t> w(lp.begin(), lp.begin() + std::min(L, 256));
                        eng.reset_states(); int p = 0; int32_t o = 0;
                        eng.prefill_range(w, 0, w.size(), p, true, false, &o, nullptr, nullptr);
                    }
                    eng.reset_states();
                    int lpos = 0; int32_t t = 0;
                    const auto a = std::chrono::high_resolution_clock::now();
                    eng.prefill_range(lp, 0, lp.size(), lpos, true, false, &t, nullptr, nullptr);
                    const double pf = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - a).count();
                    const auto b = std::chrono::high_resolution_clock::now();
                    if (eng.pipe && !rep_active(rpl)) {   // 1.8.4.dev22: jalur produksi greedy = berpipa (dev18)
                        int slot = 0; const int32_t t0k = t;
                        eng.pipe_submit(&t0k, 0, lpos, slot);
                        for (int i = 0; i < bench_toks; ++i) {
                            if (i + 1 < bench_toks) eng.pipe_submit(nullptr, slot, lpos + 1, slot ^ 1);
                            t = eng.pipe_wait(slot); lpos++; slot ^= 1;
                        }
                    } else {
                        for (int i = 0; i < bench_toks; ++i) { eng.run_step_m(&t, 1, lpos, &t, true, rpl); lpos++; }
                    }
                    const double dc = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - b).count();
                    printf("▸ Long Bench @%d: prefill %.1f ms => %.0f tok/s | decode %d toks in %.1f ms => %.1f tok/s\n",
                           L, pf, L * 1000.0 / pf, bench_toks, dc, bench_toks * 1000.0 / dc);
                    if (const char* av = getenv("BIHABA_PF_AB")) if (atoi(av) > 0 && eng.pso_pf_flash) {
                        // kebijakan B: logit token terakhir prompt L, attention prefill lama vs flash (ambang dinolkan)
                        std::vector<float> lg[2]; double tv[2];
                        const bool sf = eng.pf_flash; const int sm = eng.pf_min;
                        for (int v = 0; v < 2; ++v) {
                            eng.pf_flash = v == 1; eng.pf_min = 0;
                            eng.reset_states(); int q = 0; int32_t o = 0;
                            const auto c = std::chrono::high_resolution_clock::now();
                            eng.prefill_range(lp, 0, lp.size(), q, true, false, &o, nullptr, nullptr);
                            tv[v] = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - c).count();
                            const __fp16* Lg = (const __fp16*)[eng.b_logits contents];
                            lg[v].assign(Lg, Lg + eng.vocab);
                        }
                        eng.pf_flash = sf; eng.pf_min = sm;
                        int a0 = 0, a1 = 0, nd = 0; float mx = 0.0f;
                        for (int i = 0; i < eng.vocab; ++i) {
                            if (lg[0][size_t(i)] > lg[0][size_t(a0)]) a0 = i;
                            if (lg[1][size_t(i)] > lg[1][size_t(a1)]) a1 = i;
                            const float d = std::fabs(lg[0][size_t(i)] - lg[1][size_t(i)]);
                            nd += d != 0.0f; mx = std::max(mx, d);
                        }
                        printf("▸ A/B prefill @%d: lama %.1f ms | flash %.1f ms (%+.0f%%) | top1 %s | logit beda %d/%d, maks |Δ| %.4f\n",
                               L, tv[0], tv[1], 100.0 * (tv[0] / tv[1] - 1.0), a0 == a1 ? "sama" : "BEDA", nd, eng.vocab, mx);
                    }
                    if (const char* gv = getenv("BIHABA_SPLIT_G_AB")) if (atoi(gv) > 0 && eng.pso_attn_split_g) {
                        // split decode per head vs berbagi K/V (GQA): harus identik bit — 32 token greedy + nilai logit top-64
                        std::vector<int32_t> sq[2]; std::vector<float> tv[2]; double dms[2];
                        const bool sg0 = eng.split_g;
                        for (int v = 0; v < 2; ++v) {
                            eng.split_g = v == 1;
                            eng.reset_states(); int q = 0; int32_t o = 0;
                            eng.prefill_range(lp, 0, lp.size(), q, true, false, &o, nullptr, nullptr);
                            int32_t i64[64]; float v64[64];
                            const auto c = std::chrono::high_resolution_clock::now();
                            for (int i = 0; i < 32; ++i) {
                                eng.run_step_m(&o, 1, q, &o, true, rpl, nullptr, true, i64, v64);
                                sq[v].push_back(o); for (int k = 0; k < 8; ++k) tv[v].push_back(v64[k]); q++;
                            }
                            dms[v] = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - c).count();
                        }
                        eng.split_g = sg0;
                        const bool same = sq[0] == sq[1] && tv[0] == tv[1];
                        printf("▸ A/B split decode @%d: per head %.1f tok/s | berbagi K/V %.1f tok/s (%+.1f%%) | %s\n",
                               L, 32000.0 / dms[0], 32000.0 / dms[1], 100.0 * (dms[0] / dms[1] - 1.0),
                               same ? "identik bit (32 token + logit top-8)" : "BEDA");
                    }
                    fflush(stdout);
                    return 0;
                }
            }
            printf("▸ Speculative Step Latency (M=1..8): ");
            for (int m : {1, 2, 4, 6, 8}) printf("n%d=%.2fms(ceil %.0f tok/s)  ", m, cost[m], m * 1000.0 / cost[m]);
            printf("\n");

            // 1.8.3.dev5: terbaik dari 3 ulangan dalam satu proses — 0.3B: 128 token ≈ 0.31 s, satu ulangan bergoyang ±5%
            // (v1.8.2 vs dev4, binary identik: 381–412 vs 374–414) = sebesar ambang uji. Antar-proses: uji_semua ukur ulang.
            const RepRowsParams rp1{};
            int32_t tok = 9707;
            double gpu_sum = 0.0, ms1 = 1e30;
            for (int rep = 0; rep < 3; ++rep) {
                eng.reset_states();
                tok = 9707;
                double gs = 0.0;
                const auto t0 = std::chrono::high_resolution_clock::now();
                for (int i = 0; i < bench_toks; ++i) { eng.run_step_m(&tok, 1, i, &tok, true, rp1); gs += eng.last_gpu_ms; }
                const double m = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                if (m < ms1) { ms1 = m; gpu_sum = gs; }
            }
            if (!eng.pipe) printf("▸ Live Decode Bench (Greedy M=1):      %d toks in %.1f ms => %.1f tok/s\n", bench_toks, ms1, bench_toks * 1000.0 / ms1);
            if (eng.pipe) {   // 1.8.4.dev18: greedy berpipa vs loop biasa (token dibandingkan), terbaik dari 3
                std::vector<int32_t> ref, got;
                eng.reset_states(); tok = 9707;
                for (int i = 0; i < bench_toks; ++i) { eng.run_step_m(&tok, 1, i, &tok, true, rp1); ref.push_back(tok); }
                double msp = 1e30;
                for (int rep = 0; rep < 3; ++rep) {
                    eng.reset_states(); got.clear();
                    const int32_t t0k = 9707; int slot = 0;
                    const auto t0 = std::chrono::high_resolution_clock::now();
                    eng.pipe_submit(&t0k, 0, 0, slot);
                    for (int i = 0; i < bench_toks; ++i) {
                        if (i + 1 < bench_toks) eng.pipe_submit(nullptr, slot, i + 1, slot ^ 1);
                        got.push_back(eng.pipe_wait(slot));
                        slot ^= 1;
                    }
                    const double m = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                    msp = std::min(msp, m);
                }
                int same = 0; while (same < int(ref.size()) && same < int(got.size()) && ref[same] == got[same]) ++same;
                // 1.8.4.dev19: jalur produksi greedy = berpipa → baris "Live Decode Bench" (dibaca uji/banding) memakainya,
                // HANYA bila tokennya identik dengan loop biasa; bila tidak, angka loop biasa + peringatan.
                const bool ok = same == int(ref.size()) && int(got.size()) == int(ref.size());
                const double msb = ok ? msp : ms1;
                printf("▸ Live Decode Bench (Greedy M=1):      %d toks in %.1f ms => %.1f tok/s (%s; tanpa pipa %.1f tok/s, identik %d/%d)\n",
                       bench_toks, msb, bench_toks * 1000.0 / msb, ok ? "berpipa" : "PIPA BEDA → loop biasa",
                       bench_toks * 1000.0 / ms1, same, int(ref.size()));
            }

            {   // Roofline: seberapa dekat decode M=1 ke batas fisik bandwidth memori
                const double gbs = eng.probe_bandwidth_gbs();
                const double mb_tok = eng.decode_bytes_per_token(bench_toks / 2) / 1e6;
                const double eff_gbs = mb_tok * (bench_toks * 1000.0 / ms1) / 1e3;
                if (gbs > 0)
                    printf("▸ Roofline: %.0f MB/token → decode %.0f GB/s = %.0f%% dari bandwidth terukur %.0f GB/s (batas fisik ≈ %.0f tok/s)\n",
                           mb_tok, eff_gbs, 100.0 * eff_gbs / gbs, gbs, gbs * 1e3 / mb_tok);
                const double wall_tok = ms1 / bench_toks, gpu_tok = gpu_sum / bench_toks;
                printf("▸ Waktu/token: total %.2f ms | GPU %.2f ms | CPU+sinkron %.2f ms (%.0f%%) | ideal-bandwidth %.2f ms\n",
                       wall_tok, gpu_tok, wall_tok - gpu_tok, 100.0 * (wall_tok - gpu_tok) / wall_tok,
                       gbs > 0 ? mb_tok / gbs : 0.0);
            }

            if (const char* ov = getenv("BIHABA_BENCH_OVERHEAD")) {   // Fase 0 (opt-in): biaya dispatch/barrier
                if (atoi(ov) > 0) eng.bench_overhead(std::max(64, bench_toks / 2));
            }

            {   // Decode di konteks panjang: attention lama vs split-sequence (hasil greedy harus identik)
                const int ctx = std::min(3072, eng.max_seq - 200);
                if (ctx >= 1024 && eng.pso_attn_split) {
                    std::vector<int32_t> lp(static_cast<size_t>(ctx));
                    for (size_t i = 0; i < lp.size(); ++i) lp[i] = int32_t((i * 7919u + 13u) % uint32_t(std::min(eng.vocab, 150000)));
                    std::vector<int32_t> seqs[2];
                    std::vector<float> marg[2];          // selisih logit top-1 − top-2 tiap langkah (bukti seri fp16)
                    double ms_v[2] = {0, 0};
                    int32_t i64[64]; float v64[64];
                    const int saved = eng.attn_split_min;
                    for (int v = 0; v < 2; ++v) {
                        eng.attn_split_min = v ? 1024 : (1 << 30);
                        eng.reset_states(); eng.ram_snap = StateSnapshot{};
                        int lpos = 0; int32_t t = 0;
                        eng.prefill_range(lp, 0, lp.size(), lpos, true, false, &t, nullptr, nullptr);
                        auto ta = std::chrono::high_resolution_clock::now();
                        for (int i = 0; i < 64; ++i) {
                            eng.run_step_m(&t, 1, lpos, &t, true, rp1, nullptr, true, i64, v64);
                            seqs[v].push_back(t); marg[v].push_back(v64[0] - v64[1]); lpos++;
                        }
                        ms_v[v] = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - ta).count();
                    }
                    eng.attn_split_min = saved;
                    int same = 0;
                    while (same < 64 && seqs[0][size_t(same)] == seqs[1][size_t(same)]) same++;
                    printf("▸ Decode @%d token konteks: attention lama %.1f tok/s | split %.1f tok/s (%+.0f%%) | greedy identik %d/64",
                           ctx, 64000.0 / ms_v[0], 64000.0 / ms_v[1], 100.0 * (ms_v[0] / ms_v[1] - 1.0), same);
                    if (same < 64)   // seri: selisih top-1/top-2 di titik beda ≈ resolusi fp16 (≤ ~0.06) → bukan bug
                        printf(" | selisih logit top1-top2 di token %d: lama %.4f, split %.4f", same, marg[0][size_t(same)], marg[1][size_t(same)]);
                    printf(" (aktif default: %s)\n", saved < (1 << 30) ? "ya" : "tidak");
                }
            }

            if (const char* pa = getenv("BIHABA_BENCH_PFATTR"); pa && atoi(pa) > 0) {
                // 1.8.4.dev20: atribusi prefill 512 token (chunk aktif) per kelompok kernel — mencari sel prefill 0.3B
                // yang kalah dari MLX (−6.5%). Mode instrumen sama dengan decode overhead (output salah; hanya waktu).
                // dev23: BIHABA_BENCH_PFATTR=L → panjang L (≥ 2 = token; 1 = 512); L ≤ max_seq − 16
                const int PL = std::max(16, std::min(atoi(pa) > 1 ? atoi(pa) : 512, eng.max_seq - 16));
                std::vector<int32_t> pp(static_cast<size_t>(PL));
                for (size_t i = 0; i < pp.size(); ++i) pp[i] = int32_t((i * 7919u + 13u) % uint32_t(std::min(eng.vocab, 150000)));
                auto run = [&](int mode) {
                    double best = 1e30;
                    for (int it = 0; it < 3; ++it) {
                        eng.reset_states(); int pos = 0; int32_t o = 0;
                        eng.ovh_mode = mode;
                        const auto a0 = std::chrono::high_resolution_clock::now();
                        eng.prefill_range(pp, 0, pp.size(), pos, true, false, &o, nullptr, nullptr);
                        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - a0).count());
                        eng.ovh_mode = 0;
                    }
                    eng.reset_states();
                    return best;
                };
                long ng[G_N] = {0};
                {   for (int g = 0; g < G_N; ++g) eng.n_disp_grp[g] = 0;
                    eng.reset_states(); int pos = 0; int32_t o = 0;
                    eng.ovh_count = true;
                    eng.prefill_range(pp, 0, pp.size(), pos, true, false, &o, nullptr, nullptr);
                    eng.ovh_count = false;
                    for (int g = 0; g < G_N; ++g) ng[g] = eng.n_disp_grp[g];
                    eng.reset_states(); }
                const double ta = run(0), tb = run(1), te = run(3);
                printf("▸ Atribusi prefill (%d tok, chunk %d, %dL dim %d, hd %d): total %.2f ms = %.0f tok/s | kernel kosong %.2f ms | tanpa barrier %.2f ms\n",
                       PL, eng.prefill_chunk, eng.n_layers, eng.dim, eng.head_dim, ta, PL * 1000.0 / ta, tb, te);
                for (int g = 0; g < G_N; ++g) {
                    if (ng[g] == 0) continue;
                    eng.ovh_grp = g; const double tf = run(4); eng.ovh_grp = -1;
                    printf("       %-13s %4ld disp : %7.2f ms (%3.0f%%)\n", G_NAMES[g], ng[g], ta - tf, 100.0 * (ta - tf) / ta);
                }
            }
            {   // Prefill A/B: chunk 8 (perilaku lama) vs chunk aktif, 512 token
                std::vector<int32_t> pp(512);
                for (size_t i = 0; i < pp.size(); ++i) pp[i] = int32_t((i * 7919u + 13u) % uint32_t(std::min(eng.vocab, 150000)));
                for (int ch : {8, 32, eng.prefill_chunk}) {
                    const int saved = eng.prefill_chunk; eng.prefill_chunk = ch;
                    double best = 1e30;
                    for (int it = 0; it < 2; ++it) {
                        eng.reset_states(); int pos = 0; int32_t o = 0;
                        auto a = std::chrono::high_resolution_clock::now();
                        eng.prefill_range(pp, 0, pp.size(), pos, true, false, &o, nullptr, nullptr);
                        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - a).count());
                    }
                    eng.prefill_chunk = saved;
                    printf("▸ Prefill Bench (512 tok, chunk %2d):   %.1f ms => %.0f tok/s\n", ch, best, 512 * 1000.0 / best);
                    if (ch == eng.prefill_chunk || ch > eng.prefill_chunk) break;
                }
                // Kebenaran prefill: 32 token greedy setelah prompt yang sama, chunk 8 (jalur MMA-8 v1.0) vs chunk aktif.
                if (eng.prefill_chunk != 8) {
                    std::vector<int32_t> ref, got;
                    for (int ch : {8, eng.prefill_chunk}) {
                        const int saved = eng.prefill_chunk; eng.prefill_chunk = ch;
                        eng.reset_states();
                        SpecStats gg = generate_adaptive(eng, pp, 0, 32, 0, SamplingConfig{}, cost, false, true);
                        eng.prefill_chunk = saved;
                        (ch == 8 ? ref : got) = gg.tokens;
                    }
                    int same = 0;
                    while (same < int(std::min(ref.size(), got.size())) && ref[size_t(same)] == got[size_t(same)]) same++;
                    printf("▸ Prefill check (chunk %d vs 8):          %d/%zu token greedy identik%s\n", eng.prefill_chunk, same, ref.size(),
                           same == int(ref.size()) ? "" : "  (selisih awal kecil bisa karena urutan penjumlahan fp16; selisih di token 0–1 = bug)");
                }
            }
            // CATATAN: pola sintetis (deret angka berulang) → angka spekulatif = batas atas.
            std::vector<int32_t> pattern = {16, 11, 220, 17, 11, 220, 18, 11, 220, 19, 11, 220, 20, 11, 220, 21, 11, 220, 22, 11, 220, 23, 198};
            std::vector<int32_t> prompt;
            for (int r = 0; r < 8; ++r) prompt.insert(prompt.end(), pattern.begin(), pattern.end());
            SamplingConfig sc_g{};
            eng.reset_states(); SpecStats g0 = generate_adaptive(eng, prompt, 0, bench_toks, 0, sc_g, cost, false, true);
            eng.reset_states(); SpecStats gs = generate_adaptive(eng, prompt, 0, bench_toks, max_spec, sc_g, cost, false, true);
            int match = 0, lim = int(std::min(g0.tokens.size(), gs.tokens.size()));
            while (match < lim && g0.tokens[match] == gs.tokens[match]) match++;
            int n_dec = std::max(0, int(gs.tokens.size()) - 1);
            printf("▸ Live Speculative Bench (Greedy k=%d, pola sintetis): %d toks in %.1f ms => %.1f tok/s (%.2f tok/step, =greedy %d/%d)\n",
                   max_spec, n_dec, gs.decode_ms, n_dec * 1000.0 / std::max(gs.decode_ms, 0.01),
                   double(n_dec) / std::max(gs.steps, 1), match, lim);
            return 0;
        }

        static BihabaResidency g_rset;   // bobot + KV tetap ter-wire GPU selama server dipakai (residency.h)
        if (daemon_mode) {
            std::vector<id<MTLBuffer>> rb;
            for (auto& mf : eng.mapped_files) {
                if (mf.mtl_buf) rb.push_back(mf.mtl_buf);
            }
            for (auto* v : {&eng.k_caches, &eng.v_caches, &eng.merged_bufs})
                for (id<MTLBuffer> b : *v) if (b) rb.push_back(b);
            for (const auto& c : eng.cards)                      // kartu (A/B) + buffer kerjanya
                for (const auto& row : c.L) for (const auto& m : row) { if (m.a) rb.push_back(m.a); if (m.b) rb.push_back(m.b); }
            if (eng.b_lora_t) rb.push_back(eng.b_lora_t);
            for (const auto& F : eng.lora_fused) {               // P4: A transposed + B gabungan
                for (id<MTLBuffer> b : {F.At_qkv, F.At_o, F.At_gu, F.At_d}) if (b) rb.push_back(b);
                for (int k = 0; k < LK_N; ++k) if (F.B[k]) rb.push_back(F.B[k]);
            }
            if (g_rset.start(eng.dev, rb))
                fprintf(stderr, "▸ residency: %d buffer, %.1f GB dijaga ter-wire GPU hingga %.0f s setelah request terakhir\n",
                        g_rset.n, g_rset.bytes / 1e9, g_rset.keep_s);
            // fork: P6 best-of-k (KV prompt dipakai ulang); step_ms: biaya satu langkah decode untuk M = 1, 2, 4, 8 baris
            // (terukur saat start) — dasar keputusan decode paralel untuk best-of-k.
            printf("{\"ready\":true,\"cancel\":true,\"fork\":true,\"lockstep\":true,\"branches\":%d,\"version\":\"1.1\",\"arch\":\"%s\",\"model_dir\":\"%s\",\"top_k\":0,\"max_spec\":%d,\"baked_toks\":%d,\"max_seq\":%d,\"prefill_chunk\":%d,\"step_ms\":[%.3f,%.3f,%.3f,%.3f]}\n",
                   TransformerEngine::MAX_M, eng.arch_name.c_str(), eng.model_dir.c_str(), max_spec, eng.ram_snap.pos, eng.max_seq, eng.prefill_chunk,
                   cost[1], cost[2], cost[4], cost[8]);
            fflush(stdout);
            std::string line;
            std::unique_ptr<AudioTower> audio_tower;   // 1.8.5.dev7: encoder audio dimuat saat permintaan audio pertama
            while (std::getline(std::cin, line)) {
                if (line.empty()) continue;
                g_rset.touch();
                struct TouchAtEnd { ~TouchAtEnd() { g_rset.touch(); } } touch_at_end;   // juga saat request selesai
                NSData* reqData = [NSData dataWithBytes:line.data() length:line.size()];
                NSDictionary* req = [NSJSONSerialization JSONObjectWithData:reqData options:0 error:nil];
                if (!req) continue;
                {   // 1.8.6.dev2: set kartu aktif berlaku PER REQUEST (termasuk bake): tidak terbawa dari request sebelumnya.
                    std::string cerr;
                    if (!eng.set_active_cards(req[@"cards"], cerr)) {
                        printf("{\"done\":true,\"baked\":false,\"error\":\"%s\",\"tokens\":0}\n", lora_json_esc(cerr).c_str());
                        fflush(stdout); continue;
                    }
                }

                NSString* cmd = req[@"cmd"];
                if (cmd && [cmd isEqualToString:@"clear_state"]) {
                    // Buang snapshot prefix di RAM + cache percakapan. File .tstate di disk tidak disentuh.
                    const double freed = eng.ram_snap.bytes() / 1e6;
                    eng.ram_snap = StateSnapshot{};
                    eng.reset_states();
                    printf("{\"cleared\":true,\"mb\":%.1f}\n", freed);
                    fflush(stdout);
                    continue;
                }
                if (cmd && [cmd isEqualToString:@"hidden"]) {
                    // Text encoder: {"cmd":"hidden","prompt_ids":[...],"path":"/abs/out.f32"[,"layers":[2,5,...]]}
                    // → f32 LE [L, dim] (norm akhir) atau [L, K, dim] (residual lapis HF), file 0600.
                    std::vector<int32_t> ids;
                    for (NSNumber* num in req[@"prompt_ids"]) ids.push_back([num intValue]);
                    std::vector<int> layers;
                    if ([req[@"layers"] isKindOfClass:[NSArray class]])
                        for (NSNumber* num in req[@"layers"]) layers.push_back([num intValue]);
                    std::string out_p = req[@"path"] ? [req[@"path"] UTF8String] : "";
                    auto th0 = std::chrono::high_resolution_clock::now();
                    std::vector<float> hs;
                    bool ok = !out_p.empty() && out_p[0] == '/' && eng.encode_hidden(ids, hs, layers);
                    if (ok) {
                        int fd = open(out_p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
                        ok = fd >= 0 && write(fd, hs.data(), hs.size() * sizeof(float)) == ssize_t(hs.size() * sizeof(float));
                        if (fd >= 0) close(fd);
                    }
                    double hms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - th0).count();
                    printf("{\"hidden\":%s,\"tokens\":%zu,\"dim\":%d,\"layers\":%zu,\"ms\":%.1f}\n", ok ? "true" : "false", ids.size(), eng.dim, layers.size(), hms);
                    fflush(stdout); continue;
                }
                if (cmd && [cmd isEqualToString:@"bake"]) {
                    std::vector<int32_t> pids;
                    for (NSNumber* num in req[@"prompt_ids"]) pids.push_back([num intValue]);
                    std::string out_p = req[@"path"] ? [req[@"path"] UTF8String] : "";
                    bool bad_bake = false;
                    for (int32_t t : pids) if (t < 0 || t >= eng.vocab) { bad_bake = true; break; }
                    if (pids.empty() || bad_bake || int(pids.size()) + 9 > eng.max_seq) {
                        printf("{\"baked\":false,\"error\":\"prefix %zu token kosong/di luar vocab/melebihi max_seq %d\"}\n", pids.size(), eng.max_seq);
                        fflush(stdout); continue;
                    }
                    auto tb0 = std::chrono::high_resolution_clock::now();
                    eng.reset_states(); int pos = 0;
                    eng.prefill_range(pids, 0, pids.size(), pos, false, false, nullptr, nullptr, nullptr);
                    eng.capture_snapshot(eng.ram_snap, pids, pos);
                    eng.live_sig = eng.snap_sig = eng.lora_sig;   // KV & snapshot ini dihitung dengan set kartu request ini
                    bool saved = out_p.empty() ? true : eng.save_snapshot_file(eng.ram_snap, out_p);
                    double bms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tb0).count();
                    printf("{\"baked\":%s,\"tokens\":%d,\"mb\":%.1f,\"ms\":%.1f}\n", saved ? "true" : "false", pos, eng.ram_snap.bytes() / 1e6, bms);
                    fflush(stdout); continue;
                }

                std::vector<int32_t> pids;
                for (NSNumber* num in req[@"prompt_ids"]) pids.push_back([num intValue]);
                int mt         = req[@"max_tokens"] ? [req[@"max_tokens"] intValue] : 512;
                int prefix_len = req[@"prefix_len"] ? [req[@"prefix_len"] intValue] : 0;
                // 1.8.5.dev7: STT (Qwen3-ASR). "audio" = path WAV 16 kHz; satu <|audio_pad|> di prompt_ids diperluas
                // menjadi N token encoder, embedding audio disuntikkan saat prefill (seperti --asr-test).
                double audio_ms = 0.0; int audio_tok = 0;
                if (NSString* ap = req[@"audio"]) {
                    const int pad = req[@"audio_pad_id"] ? [req[@"audio_pad_id"] intValue] : 151676;
                    std::string err; int sr = 0; std::vector<float> wav;
                    const auto ta0 = std::chrono::high_resolution_clock::now();
                    size_t p0 = pids.size(); int npad = 0;
                    for (size_t i = 0; i < pids.size(); ++i) if (pids[i] == pad) { if (p0 == pids.size()) p0 = i; ++npad; }
                    if (npad != 1) err = "prompt harus memuat tepat satu <|audio_pad|>";
                    else if (!audio_read_wav([ap UTF8String], wav, sr, err)) {}
                    else if (sr != 16000) err = "audio harus 16 kHz (server mengonversi otomatis)";
                    else if (wav.size() < 1600) err = "audio terlalu pendek";
                    if (err.empty() && !audio_tower) {
                        audio_tower = std::make_unique<AudioTower>();
                        if (!audio_tower->load(model_path, eng.dev)) { err = "encoder audio: " + audio_tower->err; audio_tower.reset(); }
                    }
                    std::vector<float> af; int N = 0;
                    if (err.empty()) {
                        AudioMel melx; std::vector<float> mel; int T = 0; melx.compute(wav, mel, T);
                        if (!audio_tower->run(mel, T, af, N, nullptr)) err = "encoder audio: " + audio_tower->err;
                        else if (audio_tower->out_dim != eng.dim) err = "encoder audio: out_dim tidak cocok dengan decoder";
                    }
                    if (!err.empty()) {
                        NSString* m = [NSString stringWithUTF8String:err.c_str()] ?: @"audio tidak valid";
                        NSData* j = [NSJSONSerialization dataWithJSONObject:@{@"done": @YES, @"error": m, @"tokens": @0} options:0 error:nil];
                        printf("%.*s\n", int(j.length), (const char*)j.bytes);
                        fflush(stdout); continue;
                    }
                    pids.insert(pids.begin() + p0 + 1, size_t(N - 1), pad);   // 1 pad → N pad
                    eng.b_audio = [eng.dev newBufferWithLength:size_t(N) * eng.dim * 2 options:MTLResourceStorageModeShared];
                    { uint16_t* h = (uint16_t*)[eng.b_audio contents]; for (size_t i = 0; i < af.size(); ++i) h[i] = f32_to_f16_bits(af[i]); }
                    eng.audio_p0 = int(p0); eng.audio_n = N; audio_tok = N;
                    // KV sebelum audio boleh dipakai ulang; mulai dari token audio harus dihitung ulang (pad sama, audio beda)
                    if (eng.cached_ids.size() > p0) eng.cached_ids.resize(p0);
                    prefix_len = 0;
                    audio_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - ta0).count();
                }
                int sp_k       = req[@"max_spec"]   ? std::min(7, std::max(0, [req[@"max_spec"] intValue])) : max_spec;
                if (mt < 1) mt = 1;
                if (prefix_len < 0 || size_t(prefix_len) >= pids.size()) prefix_len = 0;
                bool bad_tok = false;
                for (int32_t t : pids) if (t < 0 || t >= eng.vocab) { bad_tok = true; break; }
                if (pids.empty() || bad_tok || int(pids.size()) + mt + 9 > eng.max_seq) {
                    printf("{\"done\":true,\"error\":\"prompt (%zu token) kosong/di luar vocab, atau + max_tokens (%d) melebihi max_seq (%d)\",\"tokens\":0}\n",
                           pids.size(), mt, eng.max_seq);
                    eng.b_audio = nil; eng.audio_n = 0; eng.cached_ids.clear();
                    fflush(stdout); continue;
                }
                SamplingConfig sc = def_sc;
                if (req[@"temperature"]) sc.temperature = [req[@"temperature"] floatValue];
                if (req[@"top_p"])       sc.top_p       = [req[@"top_p"] floatValue];
                if (req[@"top_k"])       sc.top_k       = [req[@"top_k"] intValue];
                if (req[@"min_p"])       sc.min_p       = [req[@"min_p"] floatValue];
                if (req[@"rep_penalty"]) sc.rep_pen     = [req[@"rep_penalty"] floatValue];
                if (req[@"seed"])        sc.seed        = uint32_t([req[@"seed"] unsignedIntValue]);
                eng.fork_next = [req[@"fork"] boolValue];   // P6 best-of-k: kandidat ke-2.. memakai ulang KV prompt
                g_req_fresh_oa = req[@"seed"] != nil;

                g_cancel.store(false, std::memory_order_relaxed);
                if ([req[@"lockstep"] boolValue] && !audio_tok) {   // constrained decoding (JSON): Python memilih per token
                    double pf = 0, dm = 0; int reused = 0, forced = 0;
                    eng.fork_next = false;
                    const int n = generate_lockstep(eng, pids, prefix_len, mt, sc, pf, dm, reused, forced);
                    printf("{\"done\":true,\"tokens\":%d,\"ms\":%.1f,\"prefill_ms\":%.1f,\"reused\":%d,\"baked_toks\":%d,\"tps\":%.1f,\"forced\":%d,\"prompt_toks\":%zu}\n",
                           n, dm, pf, reused, eng.ram_snap.pos, dm > 0 ? n * 1000.0 / dm : 0.0, forced, pids.size());
                    fflush(stdout);
                    continue;
                }
                const int nbr = req[@"branches"] ? [req[@"branches"] intValue] : 0;   // P6b best-of-k paralel
                if (nbr >= 2 && nbr <= TransformerEngine::MAX_M && !audio_tok && sc.rep_pen <= 1.0001f) {
                    BranchStats bs;
                    eng.fork_next = false;
                    if (generate_branches(eng, pids, prefix_len, nbr, mt, sc, bs)) {
                        std::string nt;
                        for (size_t i = 0; i < bs.ntok.size(); ++i) nt += (i ? "," : "") + std::to_string(bs.ntok[i]);
                        const int n_dec = std::max(0, bs.total - nbr);
                        printf("{\"done\":true,\"branches\":%d,\"btok\":[%s],\"tokens\":%d,\"ms\":%.1f,\"prefill_ms\":%.1f,\"reused\":%d,\"baked_toks\":%d,\"tps\":%.1f,\"steps\":%d,\"prompt_toks\":%zu}\n",
                               nbr, nt.c_str(), n_dec, bs.decode_ms, bs.prefill_ms, bs.reused, eng.ram_snap.pos,
                               bs.decode_ms > 0 ? n_dec * 1000.0 / bs.decode_ms : 0.0, bs.steps, pids.size());
                        fflush(stdout);
                        continue;
                    }
                    // memori cabang tidak cukup: prompt sudah ter-prefill → Python melanjutkan berurutan dengan 'fork'
                    printf("{\"done\":true,\"error\":\"branches_unavailable\",\"tokens\":0}\n");
                    fflush(stdout);
                    continue;
                }
                SpecStats st = generate_adaptive(eng, pids, prefix_len, mt, sp_k, sc, cost, true);
                if (audio_tok) { eng.b_audio = nil; eng.audio_n = 0; }
                int n_dec = std::max(0, int(st.tokens.size()) - 1);
                double tps = (st.decode_ms > 0.0) ? (n_dec * 1000.0 / st.decode_ms) : 0.0;
                printf("{\"done\":true,\"tokens\":%d,\"ms\":%.1f,\"prefill_ms\":%.1f,\"reused\":%d,\"baked_toks\":%d,\"tps\":%.1f,\"tok_per_step\":%.2f,\"proposed\":%d,\"accepted\":%d,\"audio_tok\":%d,\"audio_ms\":%.1f,\"prompt_toks\":%zu}\n",
                       n_dec, st.decode_ms, st.prefill_ms, st.reused, eng.ram_snap.pos, tps, double(n_dec) / std::max(st.steps, 1),
                       st.proposed, st.accepted, audio_tok, audio_ms, pids.size());
                fflush(stdout);
            }
        }
    }
    return 0;
}
