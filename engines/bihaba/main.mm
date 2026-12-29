// ════════════════════════════════════════════════════════════════════════════════════════════════════════
// Bihaba engine (build/bihaba-kisi): runs models in Bihaba's own KISI format on Apple Metal.
// FORK of engines/qwen35. The fork point is the git tree hash of engines/qwen35 in engines/bihaba/FORK_QWEN35
// (content-based, so it is the same in every clone). The engines share no files at build or run time:
// its own kernels (bihaba_kernels.metal, bihaba_vision.metal), so changes here never touch qwen35 and vice versa.
// Bring proven qwen35 improvements over on purpose: `scripts/sinkron_bihaba.sh` lists every qwen35 change since
// the fork point; port it, retest with scripts/cek_fork_bihaba.py, then write the new tree hash to FORK_QWEN35.
// ════════════════════════════════════════════════════════════════════════════════════════════════════════
// ============================================================================
// bihaba-serve — Native Apple Silicon Metal Inference Engine (Qwen3.5 & MoE)
// Powered by Bihaba-Metal Engine | Created by Boy Barley from Bihaba (Team Pasai Aceh)
//
// Compile (~1s, 0 external deps):
//   clang++ -O3 -std=c++17 -fobjc-arc engines/bihaba/main.mm \
//     -framework Metal -framework Foundation -o build/bihaba-kisi
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../residency.h"
#include "../kisi/kisi_reader.h"   // Bihaba engine: KISI0004 reader (validates before use, zero-copy mapping)
#include "../kisi/kisi_awal.h"     // cold start: the file read into the buffer cache in parallel (BIHABA_KISI_AWAL)

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <mach-o/dyld.h>
#include <libgen.h>
#include <dirent.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <atomic>
#include <thread>
#include <csignal>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <memory>
#include <random>
#include <unordered_map>
#include <vector>

// SIGUSR1 dari daemon Python = hentikan generasi saat ini (stop sequence cocok / klien putus).
// Handler hanya menyetel flag atomik; loop generasi memeriksanya tiap langkah.
static std::atomic<bool> g_cancel{false};
static void on_sigusr1(int) { g_cancel.store(true, std::memory_order_relaxed); }
// 1.8.6.dev1: SIGUSR2 = "yield" (preemption antar giliran): berhenti seperti cancel, tetapi state akhir tetap disimpan
// ke LRU checkpoint (jalur snap_end) → request lanjutan dengan prompt + token yang sudah keluar me-restore lalu
// mem-prefill 1 token saja. Tanpa snapshot (tergusur / BIHABA_CKPT_MB=0) lanjutan tetap benar lewat prefill penuh.
static std::atomic<bool> g_yield{false};
static void on_sigusr2(int) { g_yield.store(true, std::memory_order_relaxed); g_cancel.store(true, std::memory_order_relaxed); }

struct NormParams       { int32_t dim; float eps; };
struct QMVParams        { int32_t K, N, gs_shift; };
struct QMVMultiParams   { int32_t M, K, N, gs_shift; };
struct Conv1dParams     { int32_t M, C, k_size; };
struct DeltaNetParams   { int32_t M, n_kh, n_vh, k_hd, v_hd; float eps; };
struct HCParams         { int32_t M, dim, hc, lowrank, dn, mode; float eps; };
struct PLEConvParams    { int32_t M, C, K, dil; };
struct Q4DmmParams      { int32_t M, N, K; };
struct KisiDenseParams  { int32_t M, K, N, add_res; };   // kisi_dmv_bf16_h / kisi_dmm_bf16_h
struct IdxParams        { int32_t M, pos, n_heads, hd, rope_half, max_seq, r, kslot_base_div256, nb, k, words, act; float eps; int32_t mrope = 0, mr_hlim = 0, mr_wlim = 0; };
struct QKNormRopeParams { int32_t M, n_heads, n_kv_heads, head_dim, rope_dim, pos, max_seq; float eps; int32_t mrope = 0, mr_hlim = 0, mr_wlim = 0; };
struct GQA256Params     { int32_t M, n_heads, n_kv_heads, pos, max_seq; };
struct AttnSplitParams  { int32_t M, n_heads, n_kv_heads, pos, max_seq, n_blk; };
struct TopKParams       { int32_t M, E, top_k; };
struct MoEProjParams    { int32_t M, K, N, top_k, gs_shift; uint64_t stride_w, stride_s; int32_t small = 0; };
// Repetition penalty PER BARIS (lihat build_rep_rows). setBytes ≤ 4 KB: 8 baris × 65 int = 2.1 KB.
constexpr int REP_WIN = 64, REP_STRIDE = REP_WIN + 1;
struct RepRowsParams    { int32_t M, K_len, stride; float penalty; int32_t rows[8 * REP_STRIDE]; };
struct DeltaNetInParams { int32_t M, K, gs_shift, n_qkv, n_z, n_a, n_b; };
struct FullQKVParams    { int32_t M, K, gs_shift, n_q, n_k, n_v; };

struct BufSlice {
    id<MTLBuffer> buf = nil;
    uint64_t off = 0;
};

struct QTensor {
    id<MTLBuffer> w_buf = nil, s_buf = nil, b_buf = nil;
    uint64_t w = 0, s = 0, b = 0;
    int bits = 4, gs = 64, gs_shift = 6, N = 0, K = 0;
    uint64_t stride_w = 0, stride_s = 0;
};

struct LayerMeta {
    int type = 0;
    BufSlice in_norm, post_norm;
    QTensor in_qkv, in_z, in_a, in_b, out_p;
    BufSlice conv_w, A_log, dt_bias, dn_norm;
    QTensor q, k, v, o;
    BufSlice q_norm, k_norm;
    QTensor router, sh_gate, sh_gp, sh_up, sh_dp, moe_gp, moe_up, moe_dp;
    QTensor gate, up, down;
    // Qwen4: GatedResidual per sub-layer (hc_norm 1+w, input_mix_weight_down [lr+hc, hc·dim], _up [hc·dim, lr])
    BufSlice hca_norm, hcm_norm;
    QTensor hca_down, hca_up, hcm_down, hcm_up;
    QTensor hca_dn4[8], hcm_dn4[8];   // down dipecah per aliran (K = dim, N = lowrank) untuk prefill split-K
    BufSlice hca_inj, hcm_inj;        // baris inject W_down (hc × hc·dim) padat half untuk q4_hc_inj
    QTensor idx_qk;                   // Qwen4 QSA: index_qk_proj [(nh + 1)·hd, dim]
    BufSlice idx_qn, idx_kn;          // q_layernorm / k_layernorm (1+w)
};

struct MappedFile {
    int fd = -1;
    void* mapped = nullptr;
    size_t fsize = 0;
    size_t map_len = 0;
    id<MTLBuffer> mtl_buf = nil;
    // 1.8.5.dev7: file berisi tensor khusus-CPU (tabel n-gram PLE Qwen4, ±11 GB) → buffer Metal per segmen di luar
    // rentang itu, agar tabel tidak ikut resident/di-wire GPU (prefill pertama 11 s). Kosong = satu buffer (mtl_buf).
    struct Seg { uint64_t off = 0, len = 0; id<MTLBuffer> buf = nil; };
    std::vector<Seg> segs;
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
    bool end_turn = false;   // 1.8.1.dev7: snapshot akhir giliran (snap_end), bukan titik grid awal jawaban
    bool pinned = false;     // state tertanam KISI (§6): tidak digusur LRU checkpoint
    std::vector<std::vector<uint8_t>> conv_data;
    std::vector<std::vector<uint8_t>> dn_data;
    // Compact KV storage: for each full-attn layer, stores [n_kv_heads, pos, head_dim] half (NOT max_seq!)
    std::vector<std::vector<uint8_t>> k_data;
    std::vector<std::vector<uint8_t>> v_data;

    bool valid() const { return pos > 0 && !ids.empty(); }
    size_t bytes() const {
        size_t s = 0;
        for (const auto& v : conv_data) s += v.size();
        for (const auto& v : dn_data)   s += v.size();
        for (const auto& v : k_data)    s += v.size();
        for (const auto& v : v_data)    s += v.size();
        return s;
    }
};

static inline float bf16_to_f32(uint16_t u) {
    uint32_t x = uint32_t(u) << 16;
    float f = 0.0f;
    memcpy(&f, &x, 4);
    return f;
}

static inline uint16_t f32_to_bf16_bits(float f) {   // round-to-nearest-even (seperti cast MLX)
    uint32_t x = 0;
    memcpy(&x, &f, 4);
    if ((x & 0x7F800000u) == 0x7F800000u) return uint16_t(x >> 16);
    x += 0x7FFFu + ((x >> 16) & 1u);
    return uint16_t(x >> 16);
}

static inline uint16_t f32_to_f16_bits(float f) {
    __fp16 h = (__fp16)f;
    uint16_t u = 0;
    memcpy(&u, &h, 2);
    return u;
}

static inline float f16_bits_to_f32(uint16_t u) {
    __fp16 h;
    memcpy(&h, &u, 2);
    return float(h);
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

    void clear() { toks.clear(); idx2.clear(); idx3.clear(); idx4.clear(); }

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
                if (take > 0) {
                    out.assign(toks.begin() + pos, toks.begin() + pos + take);
                    return true;
                }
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
    if (pre("gqa_attention") || pre("attn_split") || pre("attn_merge") || pre("attn_pf")) return G_ATTN;
    if (pre("deltanet_")) return G_DN;
    if (pre("moe_router") || pre("moe_topk") || pre("moe_group")) return G_ROUTER;
    if (pre("moe_swiglu") || pre("moe_down")) return G_EXPERT;
    if (pre("moe_combine")) return G_COMBINE;
    return G_OTHER;
}

static bool g_dn_sig = false;   // function constant 2 (DN_SIG_C) untuk semua pipeline; true hanya untuk Qwen4

static id<MTLComputePipelineState> make_pso(
    id<MTLDevice> dev, id<MTLLibrary> lib, const char* fn, bool add_res = false, bool is_bf16 = false)
{
    NSError* err = nil;
    MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
    [fc setConstantValue:&add_res type:MTLDataTypeBool atIndex:0];
    [fc setConstantValue:&is_bf16 type:MTLDataTypeBool atIndex:1];
    [fc setConstantValue:&g_dn_sig type:MTLDataTypeBool atIndex:2];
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
    void forget(double f) { for (int o = 0; o < 5; ++o) { A[o] *= f; R[o] *= f; } }   // kembali pelan ke prior
};
// 1.8.4.dev2: estimasi penerimaan per orde DIBAWA antar-permintaan daemon (§37). Dulu disetel ulang tiap permintaan →
// tiap permintaan mengulang 1–2 percobaan k = 7 yang ditolak (±38 ms masing-masing): decode 64 token 54 vs 56.5 tok/s
// (max_spec 7 vs 0, tok/step 1.00), juga untuk teks. Peluruhan ×0.95 per permintaan (dev3; ×0.8 terlalu cepat: satu penolakan → 0.68, ambang k = 7 ±0.71, setelah satu permintaan kembali 0.708) → satu percobaan gagal per ±30 permintaan; draf yang diterima menaikkan estimasi lagi.
static OrderAlpha g_daemon_oa;
// 1.8.6.dev1: request dengan "seed" memakai estimasi SEGAR (seperti bench) → jawaban tidak bergantung pada request
// sebelumnya (k draf menentukan ukuran batch verifikasi → urutan penjumlahan float → token nyaris-seri bisa terbalik).
// Tanpa seed: tetap dibawa antar-request demi kecepatan (§37).
static bool g_req_fresh_oa = false;
static int g_explore_k = [] { const char* v = getenv("BIHABA_SPEC_EXPLORE_K"); return v ? std::max(1, std::min(7, atoi(v))) : 2; }();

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
// BIHABA_MMA_MIN_M4=<2..8> (uji saja): geser ambang 4/2-bit untuk mengukur n2/n3 lewat kernel mma8 (memadatkan
// baris m >= M dengan nol, jadi M=2..3 sah secara mekanis). Bawaan tetap 4. Urutan penjumlahan MMA beda dengan qmv,
// jadi verifikasi M=2..3 tidak lagi identik bit dengan decode M=1 (seperti M>=4 sekarang).
static int g_mma_min_m4 = 4;
static inline int mma_min_m(int bits) { return (bits == 4 || bits == 2) ? g_mma_min_m4 : 6; }

static void check_qtensor(const char* name, int bits, int gs, int K, int N) {
    const bool ok = (gs == 32 || gs == 64) && K > 0 && N > 0 && (K % gs) == 0 && (K % (bits == 3 ? 32 : 16)) == 0;
    if (!ok) {
        fprintf(stderr, "✗ Tensor %s tidak didukung (bits=%d gs=%d K=%d N=%d): butuh gs 32/64 dan K kelipatan 16\n",
                name, bits, gs, K, N);
        exit(1);
    }
}

// Cold start (kisi/kisi_awal.h): threads that read the .kisi4 into the buffer cache as soon as it is open. Set by main
// for --daemon only (BIHABA_KISI_AWAL=n threads; unset or 0 = off, until measured), so the CLI benchmarks keep
// measuring first use as before.
static int g_kisi_awal = 0;

struct Qwen35Engine {
    static constexpr int MAX_M = 8;     // batas verifikasi spekulatif (draft ≤ 7)
    // batas chunk prefill. 1.7.0.dev11: 128 → 512. 1.8.2.dev8: 512 → 2048 — MoE: tiap expert rata-rata hanya
    // M·top_k/256 token per chunk (512 → 16 = satu ubin t16, banyak ubin parsial); 8k: chunk 128/256/512 = 340/413/471
    // tok/s, belum jenuh (§33.3). Default --prefill-chunk per kelas di daemon.default_prefill_chunk.
    static constexpr int MAX_P = 2048;
    int prefill_chunk = 128;            // --prefill-chunk (1..512); default tetap 128; 8 = perilaku lama
    uint64_t model_fp = 0;              // sidik jari model untuk validasi .tstate

    std::vector<MappedFile> mapped_files;
    std::vector<id<MTLBuffer>> fallback_bufs;  // small tensors + any rare misaligned tensor fallback
    size_t total_mapped_bytes = 0;
    bool scales_bf16 = false;
    bool direct_st_mode = false;
    // Bihaba engine — KISI file: kisi::File owns the read-only mapping (mapped_files entry has fd = -2, never unmapped
    // here); dense BF16 matrices are QTensor bits = 17 (kisi_* kernels), Q8_0 is repacked exactly to 8-bit affine g32.
    std::unique_ptr<kisi::File> kf;
    std::thread kisi_verify;            // kf->finish() (validasi berat) selama load; di-join sebelum "Ready"
    bool awal_on = false;               // baca awal berjalan (kisi_awal.h): prefetch setelah "ready" tidak perlu
    std::atomic<bool> kisi_verify_ok{true};
    bool kisi_mode = false, kisi_plus_one = false;
    id<MTLComputePipelineState> pso_kisi_dmv = nil, pso_kisi_dmm = nil, pso_kisi_embed = nil, pso_kisi_silu = nil;
    id<MTLBuffer> b_kisi_g = nil, b_kisi_u = nil;

    int n_layers=0, dim=0, vocab=0, n_heads=0, n_kv_heads=0, head_dim=256, rope_dim=64;
    int lin_kh=16, lin_vh=32, lin_khd=128, lin_vhd=128, conv_k=4;
    int qkv_lin_dim=0, val_lin_dim=0, q_full_dim=0, kv_full_dim=0;
    bool is_moe = false;
    // 1.8.5.dev7 Qwen4 (qwen4_moe): hyper-connection hc aliran + PLE n-gram + router BF16 + gerbang DeltaNet sigmoid.
    // Tahap 1: konteks ≤ 2048 (indexer QSA hanya aktif di atas indexer_budget), tanpa spekulasi (state PLE belum di-commit).
    bool q4 = false, dn_gate_sig = false;
    int hc_count = 1, hc_lowrank = 0, ple_layer = -1, ple_ck = 4, ple_dim = 0, ng_n = 3, ng_hp = 8, ng_hd = 128;
    int32_t ng_eos = 248044;
    uint64_t ng_mult[8] = {0};
    struct NgTab { const uint32_t* w = nullptr; const uint16_t* s = nullptr; const uint16_t* b = nullptr; bool sbf = true, bbf = true; uint64_t rows = 0; };
    std::vector<NgTab> ng_tabs;
    BufSlice hcx_norm, ple_nk, ple_nq, ple_nc, ple_cw;
    QTensor hcx_down, hcx_up, ple_key, ple_val;
    QTensor hcx_dn4[8];
    BufSlice hcx_inj;
    size_t ple_st_off = 0, ple_hist_off = 0;   // di dalam conv_states[ple_layer] → ikut reset/snapshot/.tstate
    id<MTLBuffer> b_h = nil, b_hn = nil, b_hd = nil, b_hw = nil, b_hu = nil, b_ple_emb = nil, b_ple_v = nil, b_ple_o = nil, b_ple_xc = nil;
    id<MTLComputePipelineState> pso_hc_in = nil, pso_hc_act = nil, pso_hc_mix = nil, pso_ple_gate = nil, pso_ple_conv = nil,
                                pso_ple_state = nil, pso_dmv_bf16 = nil, pso_topk_f32 = nil, pso_hc_upmix = nil, pso_dmm_bf16 = nil, pso_hc_sumact = nil, pso_hc_inj = nil, pso_hc_sumact2 = nil;
    id<MTLBuffer> b_inj = nil;
    // QSA (konteks > qsa_budget): indexer per layer attention. Slot cache K ekstra (indeks n_kv_heads) = [kunci mentah | kunci blok].
    bool qsa = false; int qsa_nh = 4, qsa_hd = 128, qsa_budget = 2048, qsa_r = 4, qsa_words = 0, qsa_nbmax = 0;
    id<MTLBuffer> b_iqk = nil, b_iq = nil, b_isc = nil, b_imask = nil, b_ilist = nil, b_icnt = nil;
    id<MTLBuffer> b_ipos = nil;   // QSA + gambar: posisi (t,h,w) baris pos−3 .. pos+M−1 (MRoPE indexer)
    int qsa_lcap = 0;
    id<MTLComputePipelineState> pso_idx_prep = nil, pso_idx_block = nil, pso_idx_score = nil, pso_idx_topk = nil, pso_idx_dec = nil, pso_idx_score_mma = nil, pso_qsa_gather = nil, pso_idx_list = nil, pso_qsa_split = nil, pso_qsa_pf_w = nil,
                                pso_qsa_attn = nil, pso_qsa_pf = nil;
    int kslots() const { return n_kv_heads + (qsa ? 1 : 0); }
    id<MTLBuffer> b_hd4 = nil;
    bool q4_splitk = true;   // BIHABA_Q4_SPLITK=0 → down prefill satu GEMM K = hc·dim
    // BIHABA_Q4_FUSE=0 → jalur act + up + mix terpisah; BIHABA_Q4_SKIP=bit (profil, hasil rusak): 1 hc_in, 2 down, 4 up/mix, 8 PLE GPU, 16 router BF16, 32 PLE CPU
    bool q4_fuse = true; int q4_skip = 0;
    // Spekulasi Qwen4: langkah verifikasi (M > 1, bukan prefill) tidak memajukan state conv PLE & riwayat n-gram;
    // di-commit bersama DeltaNet (pending_dn_commit) dengan n_acc token pertama (xc tetap di b_ple_xc sampai commit).
    bool q4_spec_step = false;
    std::vector<int32_t> q4_spec_ids;
    id<MTLBuffer> b_router_f = nil;   // logit router f32 (Qwen4)
    int num_experts=0, top_k=4, moe_inter=512, shared_inter=512, dense_inter=0, max_seq=4096;
    float rms_eps = 1e-6f;
    std::vector<int32_t> eos_ids;
    std::string arch_name, model_dir;

    QTensor embed, lm_head;
    id<MTLComputePipelineState> pso_bw = nil;
    // Attention decode split-sequence: dipakai bila konteks ≥ attn_split_min (env BIHABA_ATTN_SPLIT=0 → mati)
    id<MTLComputePipelineState> pso_attn_split = nil, pso_attn_merge = nil;
    // 1.8.2.dev10: split decode berbagi K/V antar 2 head query (GQA), identik bit; BIHABA_SPLIT_G=0 → per head
    id<MTLComputePipelineState> pso_attn_split_g = nil;
    bool split_g = true;
    id<MTLBuffer> b_part_ml = nil, b_part_o = nil;
    // 1.7.6.dev5 (kebijakan B): dense aktif mulai konteks 2048 (9B +8% @4k, +12% @8k; 27B +5% @4k, +9% @8k;
    // greedy identik 64/64, maks |Δ logit top1| ≤ 0.39). MoE MATI: greedy menyimpang di token 2–16 dan |Δ logit| s.d. 2.84
    // (routing top-8 memperbesar selisih kecil atensi) → hanya lewat env. BIHABA_ATTN_SPLIT=<ambang> / 0 = mati.
    // 1.8.2.dev17: MoE AKTIF juga (cek chat panjang §33.10: jawaban setara, decode ±5k token 78 → 95 tok/s).
    int attn_split_min = 1 << 30;
    static constexpr int ATTN_MAX_BLK = 32;
    double last_gpu_ms = 0.0;           // durasi GPU command buffer run_step terakhir

    // ─── Fase 0: instrumen overhead (ovh_mode=0 di luar bench_overhead → jalur produksi tidak berubah) ───
    //   ovh_mode 1: semua kernel diganti null_kernel (grid, buffer, barrier sama) → sisa = biaya dispatch+barrier
    //   ovh_mode 2: seperti 1 tetapi barrier dilewati → sisa = biaya dispatch saja
    int ovh_mode = 0;
    //   ovh_mode 5 (dev17): kernel ASLI, barrier yang tepat SESUDAH dispatch kelompok ovh_grp dilewati (output salah; hanya
    //   waktu) → a−g = batas atas untung bila kelompok itu difusikan ke kernel sesudahnya
    int last_grp = -1;
    id<MTLComputePipelineState> pso_null = nil;
    long n_disp = 0, n_bar = 0;         // penghitung kumulatif (dibaca oleh bench_overhead)
    double last_enc_ms = 0.0;           // waktu CPU: awal run_step_m → tepat sebelum commit
    // 1.7.5: tunggu command buffer dengan spin (polling status + yield) alih-alih waitUntilCompleted → latensi bangun
    // hilang (9B decode 55.9 → 57.5, bit-identik). Satu core CPU sibuk selama generate. env BIHABA_SPIN_WAIT=0 → tidur.
    bool spin_wait = true;
    // ─── 1.8.6.dev2: decode greedy berpipa (M = 1), port dari engine transformer (1.8.4.dev18) ───
    // Token tetap di GPU: embedding membaca keluaran argmax langkah sebelumnya dari b_ring; langkah N+1 dikirim sebelum
    // langkah N selesai → celah CPU–GPU (9B ±0.52 ms/token = 3%) tertutup. Penghalang lama (§37.5): langkah ekstra saat
    // EOS/cancel memperbarui state DeltaNet/conv di tempat. Solusinya ping-pong: langkah berpipa membaca state dari
    // conv_states/dn_states dan menulis ke conv_alt/dn_alt (kernel *_m1_pp, lalu lintas memori sama dengan in place),
    // lalu kedua vektor ditukar. Membuang langkah = menukar balik → state, cached_ids dan snapshot persis seperti jalur
    // tanpa pipa. Kode lain (snapshot, restore, .tstate, prefill, spekulasi) selalu melihat conv_states/dn_states = state
    // terkini. Tidak untuk Qwen4 (hash PLE n-gram di CPU butuh token) dan percakapan bergambar (MRoPE per baris di CPU).
    // Opt-in: BIHABA_PIPE=1 (default mati sampai diukur per kelas di Mac, aturan §0).
    id<MTLBuffer> b_ring = nil;                  // 2 slot token (offset 0 dan 256)
    id<MTLCommandBuffer> pipe_cb[2] = {nil, nil};
    // 1.8.6.dev2: bawaan NYALA setelah diukur di Mac (9B 58→61, MoE 111→120, 27B 19→20 tok/s; uji_semua identik,
    // bench identik/buang 128/128, cek_antrean + cek_sela LULUS). BIHABA_PIPE=0 → loop biasa.
    bool pipe = true, pipe_in = false, pipe_out = false, pipe_nowait = false, pipe_pp = false;
    NSUInteger pipe_in_off = 0, pipe_out_off = 0;
    int pipe_last_slot = 0;
    bool pipe_ready() const {
        return pipe && !q4 && !vis.active && b_ring && pso_conv1d_m1_pp && pso_dn_m1_pp && !conv_alt.empty();
    }
    void pipe_swap_states() {
        for (int l = 0; l < n_layers; ++l) {
            if (layers[l].type != 0 || !conv_alt[l] || !dn_alt[l]) continue;
            std::swap(conv_states[l], conv_alt[l]);
            std::swap(dn_states[l], dn_alt[l]);
        }
    }
    // Kirim satu langkah greedy M=1: token masuk dari CPU (cpu_tok != nullptr) atau dari slot in_slot; keluaran ke out_slot.
    void pipe_submit(const int32_t* cpu_tok, int in_slot, int pos, int out_slot) {
        static const RepRowsParams rp0{};
        int32_t dummy = 0;
        pipe_in = (cpu_tok == nullptr); pipe_in_off = NSUInteger(in_slot) * 256;
        pipe_out = true; pipe_out_off = NSUInteger(out_slot) * 256; pipe_nowait = true; pipe_last_slot = out_slot;
        pipe_pp = true;
        run_step_m(cpu_tok ? cpu_tok : &dummy, 1, pos, nullptr, true, rp0);
        pipe_in = pipe_out = pipe_nowait = pipe_pp = false;
        pipe_swap_states();   // state terkini = keluaran langkah ini (GPU mengurutkan command buffer di antrean yang sama)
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
    // Buang langkah yang terakhir dikirim (slot): tunggu selesai, lalu kembalikan state ke sebelum langkah itu.
    // KV-nya di pos (di luar cached_ids) tertimpa nanti, seperti di engine transformer.
    void pipe_discard(int slot) { pipe_wait(slot); pipe_swap_states(); }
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
        ++n_disp_grp[g]; last_grp = g;
        const bool nul = ovh_mode == 1 || ovh_mode == 2 || (ovh_mode == 4 && g == ovh_grp);
        [e setComputePipelineState:(nul ? pso_null : p)];
    }

    // ─── Roofline: byte yang WAJIB dibaca per token decode vs bandwidth memori terukur ───
    static double qt_bytes(const QTensor& q) {
        if (q.N <= 0 || q.K <= 0) return 0.0;
        if (q.bits == 17) return double(q.N) * double(q.K) * 2.0;   // KISI dense BF16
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
            if (L.type == 0) {
                b += qt_bytes(L.in_qkv) + qt_bytes(L.in_z) + qt_bytes(L.in_a) + qt_bytes(L.in_b) + qt_bytes(L.out_p);
                b += 2.0 * double(lin_vh) * lin_vhd * lin_khd * sizeof(float);   // state DeltaNet: baca + tulis
            } else {
                b += qt_bytes(L.q) + qt_bytes(L.k) + qt_bytes(L.v) + qt_bytes(L.o);
                b += double(pos) * n_kv_heads * head_dim * 2.0 * 2.0;            // KV cache fp16 (K+V)
            }
            if (is_moe) {
                b += qt_bytes(L.router) + qt_bytes(L.sh_gate) + qt_bytes(L.sh_gp) + qt_bytes(L.sh_up) + qt_bytes(L.sh_dp);
                b += double(top_k) * (qt_bytes(L.moe_gp) + qt_bytes(L.moe_up) + qt_bytes(L.moe_dp));
            } else {
                b += qt_bytes(L.gate) + qt_bytes(L.up) + qt_bytes(L.down);
            }
        }
        return b;
    }
    BufSlice cos_s, sin_s, fnorm_s;
    std::vector<LayerMeta> layers;

    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;

    id<MTLComputePipelineState> pso_embed=nil, pso_rms=nil, pso_rep=nil, pso_argmax=nil, pso_topk64=nil;
    id<MTLComputePipelineState> pso_qmm4_mmaP=nil, pso_qmm4_mmaP_add=nil, pso_qmm2_mmaP=nil, pso_qmm2_mmaP_add=nil;
    id<MTLComputePipelineState> pso_sw4_mmaP=nil, pso_sw2_mmaP=nil, pso_dn_in4_mmaP=nil, pso_full_qkv4_mmaP=nil;
    id<MTLComputePipelineState> pso_conv1d_prefill=nil, pso_dn_prefill=nil;
    // 1.7.4: prefill DeltaNet paralel (prep → scan → gate), default sejak 1.7.4.dev6 (MoE +4.9%, 9B +2.7%, bit-identik);
    // env BIHABA_DN_SCAN=0 → kernel lama deltanet_recurrent_prefill
    id<MTLComputePipelineState> pso_dn_pf_prep=nil, pso_dn_pf_scan=nil, pso_dn_pf_gate=nil;
    id<MTLBuffer> b_dn_qn=nil, b_dn_kn=nil, b_dn_dec=nil, b_dn_bet=nil, b_dn_y=nil;
    bool dn_scan = true;
    id<MTLComputePipelineState> pso_qmv1[9], pso_qmv1_add[9];
    // split-K untuk qmv 4-bit M=1 dengan K >= splitk_min (default 8192 sejak 1.7.1.dev2; env BIHABA_SPLITK=0 → mati)
    id<MTLComputePipelineState> pso_qmv4sk = nil, pso_qmv4sk_add = nil;
    // 1.7.2: qmv 4-bit M=1 baca 16 byte/lane (1 = default sejak 1.7.2.dev2; env BIHABA_QMV_VAR=0 → kernel lama)
    id<MTLComputePipelineState> pso_qmv_w16[2] = {nil, nil}, pso_qmv_w16_add[2] = {nil, nil};
    int qmv_var = 1;
    // 1.7.2: proyeksi fusi M=1 (gate+up, in_proj DeltaNet, q/k/v) versi w16 — default dense sejak 1.7.2.dev3 (MoE mati, dev4); env BIHABA_W16_FUSED=0/1 memaksa
    id<MTLComputePipelineState> pso_sw1w = nil, pso_dn_in4_m1w = nil, pso_full_qkv4_m1w = nil;
    // 1.8.4.dev4: w16 untuk M = 2..3 (verifikasi spekulatif), per baris identik bit dengan M = 1; BIHABA_W16M=1 (uji)
    id<MTLComputePipelineState> pso_qmv_w16m[4] = {nil, nil, nil, nil}, pso_qmv_w16m_add[4] = {nil, nil, nil, nil}, pso_sw_w16m[4] = {nil, nil, nil, nil};
    // dev12: M=3 w16m terukur 79.6 ms vs jalur lama 42.7 ms (dev11, W16M=0) → default mati; BIHABA_W16M3=1 untuk uji
    bool w16m = false, w16m_diag = false, w16m3 = false; int w16m_r4_n = 65536, w16m_swrows = 4;
    id<MTLComputePipelineState> pso_qmv_w16m4[4] = {nil, nil, nil, nil}, pso_qmv_w16m4_add[4] = {nil, nil, nil, nil};
    bool w16_fused = true;
    static bool w16_ok(const QTensor& t) { return t.bits == 4 && (t.K % 32) == 0 && (t.w % 16) == 0 && t.gs_shift >= 5; }
    int splitk_min = 8192;
    id<MTLComputePipelineState> pso_qmvm[9], pso_qmvm_add[9], pso_sw[9];
    id<MTLComputePipelineState> pso_sw1[9] = {nil};   // 1.7.0.dev6: SwiGLU M=1 skalar (env BIHABA_SW1=0 → kernel lama)
    bool use_sw1 = true;
    id<MTLComputePipelineState> pso_dn_in4=nil, pso_dn_in4_m1=nil, pso_dn_in4_mma8=nil;
    id<MTLComputePipelineState> pso_full_qkv4=nil, pso_full_qkv4_m1=nil, pso_full_qkv4_mma8=nil;
    id<MTLComputePipelineState> pso_qmm4_mma8=nil, pso_qmm4_mma8_add=nil, pso_qmm2_mma8=nil, pso_qmm2_mma8_add=nil;
    id<MTLComputePipelineState> pso_sw4_mma8=nil, pso_sw2_mma8=nil;
    // MMA generik per bit-width: [bits][0=mma8,1=mmaP][add_res] dan swiglu [bits][mma8/mmaP]. nil = tidak ada.
    id<MTLComputePipelineState> pso_mm[9][2][2] = {}, pso_swm[9][2] = {};
    // 1.7.3: GEMM prefill tile 64 token (4-bit), default sejak 1.7.3.dev6 (9B prefill +7.7%, bit-identik); env BIHABA_GEMM64=0 → lama
    id<MTLComputePipelineState> pso_mm64[2] = {nil, nil}, pso_swm64 = nil;
    bool gemm64 = true;
    id<MTLComputePipelineState> pso_conv1d_m1=nil, pso_conv1d_spec=nil;
    id<MTLComputePipelineState> pso_dn_m1=nil, pso_dn_spec=nil;
    id<MTLComputePipelineState> pso_conv1d_m1_pp=nil, pso_dn_m1_pp=nil;   // 1.8.6.dev2: decode berpipa (ping-pong)
    id<MTLComputePipelineState> pso_commit_conv=nil, pso_commit_dn=nil;
    id<MTLComputePipelineState> pso_qk_rope=nil, pso_gqa256=nil;
    // 1.8.1.dev2: attention prefill ber-ubin (flash kausal MMA) untuk M > MAX_M; BIHABA_PF_FLASH=1 (uji, kebijakan B)
    id<MTLComputePipelineState> pso_pf_flash = nil, pso_pf_flash_pre = nil;   // _pre: prefetch register K/V (default; BIHABA_PF_PRE=0 → tanpa)
    bool pf_pre = true;
    id<MTLComputePipelineState> pso_pf_q4 = nil;   // 1.8.2.dev7: dimensi head dibagi 4; default sejak dev9 (BIHABA_PF_Q4=0 → 2 paruh)
    bool pf_q4 = true;
    // 1.8.2.dev14: 32 query × 4 perempat × blok kunci 16, 512 thread — default sejak dev15 (BIHABA_PF_W=0 → q4);
    // _pf = prefetch register (ikut pf_pre / BIHABA_PF_PRE).
    id<MTLComputePipelineState> pso_pf_w = nil, pso_pf_w_pre = nil;
    bool pf_w = true;
    // Default aktif bila pos + M ≥ pf_min (2048). 1.8.2.dev3: juga MoE (cek chat §31: jawaban setara, prefill −7..−13%).
    //   BIHABA_PF_FLASH=0/1 memaksa mati/nyala (semua kelas), BIHABA_PF_FLASH_MIN mengganti ambang.
    bool pf_flash = false;
    int pf_min = 2048;
    // 1.7.6.dev8 vision: embedding gambar disisipkan ke b_x, posisi MRoPE (t,h,w) per baris, delta posisi sesudah gambar.
    // plen = panjang prompt (setelah ekspansi token gambar); pos3 = posisi (t,h,w) tiap token prompt (get_rope_index);
    // token ke-s ≥ plen (hasil generate) memakai s + delta. spans: baris embedding gambar → posisi token pad.
    struct VisSpan { int start, count, row0; };
    struct VisCtx { bool active = false; int plen = 0, delta = 0; std::vector<int32_t> pos3; std::vector<VisSpan> spans;
                    std::vector<std::string> paths; id<MTLBuffer> emb = nil; };
    VisCtx vis;
    int mr_hlim = 0, mr_wlim = 0;          // dari mrope_section [t, h, w]: 3·h dan 3·w (dibatasi half_r)
    id<MTLBuffer> b_mpos = nil;            // [MAX_P, 3] int32
    bool cur_mrope = false;
    id<MTLComputePipelineState> pso_vis_inject = nil;
    id<MTLComputePipelineState> pso_router_sh4=nil, pso_router_sh8=nil, pso_topk=nil, pso_combine=nil;
    id<MTLComputePipelineState> pso_moe_sw1[5], pso_moe_dn1[5];
    // 1.7.0.dev10: expert berkelompok untuk prefill (env BIHABA_MOE_GROUP=0 → jalur lama)
    id<MTLComputePipelineState> pso_moe_group = nil, pso_moe_sw_g4 = nil, pso_moe_dn_g4 = nil;
    id<MTLBuffer> b_g_cnt = nil, b_g_off = nil, b_g_pairs = nil, b_g_tiles = nil;
    // 1.8.5.dev7: moe_group paralel (count/scan/scatter; hasil identik). BIHABA_MOE_GRP_PAR=0 → kernel 1 TG lama.
    id<MTLBuffer> b_g_cc = nil;
    id<MTLComputePipelineState> pso_grp_count = nil, pso_grp_scan = nil, pso_grp_scatter = nil;
    bool moe_grp_par = true;
    id<MTLComputePipelineState> pso_moe_sw_t16 = nil, pso_moe_dn_t16 = nil;   // 1.7.1.dev3: MMA ubin 16 (mode 2)
    // 1.8.2.dev20: ubin 32 token (identik bit dengan t16). 1.8.2.dev21: otomatis bila rata-rata token per expert
    // (M·top_k / E) ≥ 32 — 8k chunk 2048: +5.2%; prompt 512 (±16/expert): t32 −4.1% → t16. BIHABA_MOE_T32=0/1 memaksa.
    id<MTLComputePipelineState> pso_moe_sw_t32 = nil, pso_moe_dn_t32 = nil, pso_moe_group32 = nil;
    id<MTLComputePipelineState> pso_moe_sw_n64 = nil, pso_moe_dn_n64 = nil;   // 1.8.5.dev7 (uji): ubin 32 × 64
    // varian ubin-32 per kernel (identik bit): 0 t32, 1 n64. Default: gate+up t32, down n64 (terukur, lihat kernels.metal).
    int moe_sw_var = 0, moe_dn_var = 1;
    bool moe_t32 = true;     // izin (otomatis per chunk)
    int moe_t32_force = -1;  // -1 otomatis, 0 mati, 1 selalu
    // 1.8.5.dev7: hibrida ubin t16 — expert dengan ≤ moe_small token (pasangan) memakai moe_*_g4 (dot SIMD, bobot dibaca
    // sekali per ≤4 token, tanpa dekuantisasi ke threadgroup memory) serentak dengan ubin MMA untuk expert ramai.
    // Prompt bergambar 229 token: 102/206 expert ≤4 token, ubin t16 terisi 45%. BIHABA_MOE_SMALL=0 → hanya MMA.
    // Sapuan (Qwen4, 229 token, gambar/teks ms): 0 601/523, 2 569/494, 4 548/483, 8 542/481, 12 550/487, 16 562/488.
    int moe_small = 8;
    // 1.7.4: shared expert dijadwalkan bersamaan dengan moe_group / expert swiglu; default sejak 1.7.4.dev4
    // (MoE prefill +2.2%, bit-identik). env BIHABA_MOE_OVERLAP=0 → jadwal lama
    bool moe_overlap = true;
    int moe_group = 2;      // 0 lama, 1 berkelompok ubin 4 (bit-identik), 2 MMA ubin 16 (default sejak 1.7.1.dev5, kebijakan B)

    id<MTLBuffer> b_tok=nil, b_x=nil, b_xn=nil;
    id<MTLBuffer> b_qkv=nil, b_z=nil, b_a=nil, b_b=nil, b_dn_out=nil;
    id<MTLBuffer> b_q_raw=nil, b_q=nil, b_gate=nil, b_k=nil, b_v=nil, b_att=nil;
    id<MTLBuffer> b_router_l=nil, b_sh_gl=nil, b_top_ids=nil, b_top_w=nil, b_sh_g=nil;
    id<MTLBuffer> b_uniq_cnt=nil, b_uniq_e=nil, b_grp_cnt=nil, b_grp_slots=nil;
    id<MTLBuffer> b_sh_h=nil, b_sh_out=nil, b_moe_h=nil, b_moe_out=nil, b_dense_h=nil;
    id<MTLBuffer> b_logits=nil, b_out_tok=nil, b_top64_ids=nil, b_top64_vals=nil, b_top64_flag=nil;
    // 1.8.4.dev15: argmax dua tahap (BIHABA_ARGMAX2=0 → argmax_full satu threadgroup)
    id<MTLComputePipelineState> pso_am1=nil, pso_am2=nil; id<MTLBuffer> b_am_v=nil, b_am_i=nil; int am_chunks = 0; bool argmax2 = true;
    // 1.8.4.dev16: top-64 dua tahap untuk sampling (BIHABA_TOPK2=0 → topk_logits_64 satu threadgroup)
    id<MTLComputePipelineState> pso_tk1=nil, pso_tk2=nil; id<MTLBuffer> b_tk_v=nil, b_tk_i=nil, b_tk_ev=nil; int tk_chunks = 0; bool topk2 = true;

    std::vector<id<MTLBuffer>> conv_states, dn_states, k_caches, v_caches;
    std::vector<id<MTLBuffer>> conv_alt, dn_alt;   // 1.8.6.dev2: buffer state kedua untuk decode berpipa (BIHABA_PIPE=1)
    std::vector<id<MTLBuffer>> conv_hist, dn_hist_k, dn_hist_d, dn_hist_dec;

    int pending_dn_commit = 0;
    std::vector<int32_t> cached_ids;
    StateSnapshot ram_snap;

    // ─── 1.7.0.dev3: checkpoint per pesan (LRU di RAM, env BIHABA_CKPT_MB, 0 = mati) ───
    // Diambil di titik grid chunk ≤ awal jawaban asisten (ckpt_at dari Python). Grid = kelipatan chunk dari
    // awal segmen prefill jalur penuh (prefix_len atau 0) → restore + prefill sisa = batas chunk yang sama
    // dengan prefill penuh → hasil identik dengan jalur kanonik tanpa checkpoint.
    std::vector<StateSnapshot> ckpts;
    std::vector<uint64_t> ckpt_used;
    uint64_t ckpt_clock = 0;
    size_t ckpt_budget = size_t(2048) << 20;
    int pending_ckpt_at = -1;           // diisi per request, dipakai sekali oleh prefill_incremental
    int last_ckpt_hit = 0;
    size_t ckpt_bytes() const { size_t s = 0; for (const auto& c : ckpts) s += c.bytes(); return s; }
    void ckpt_clear() { ckpts.clear(); ckpt_used.clear(); }
    // 1.8.1.dev7: snapshot akhir giliran — percakapan yang ditinggal lalu dilanjutkan memakai ulang SELURUH riwayat
    // (bukan hanya sampai titik grid awal jawaban terakhir). Snapshot akhir lama yang id-nya prefix dari yang baru
    // (giliran sebelumnya di percakapan yang sama) sudah tergantikan → dibuang. Checkpoint grid tetap (edit/regenerasi).
    void ckpt_add_end_turn() {
        if (ckpt_budget == 0 || cached_ids.empty()) return;
        for (size_t i = 0; i < ckpts.size(); ) {
            const auto& c = ckpts[i];
            if (c.end_turn && c.ids.size() <= cached_ids.size() && std::equal(c.ids.begin(), c.ids.end(), cached_ids.begin())) {
                ckpts.erase(ckpts.begin() + long(i)); ckpt_used.erase(ckpt_used.begin() + long(i));
            } else ++i;
        }
        StateSnapshot s;
        capture_snapshot(s, cached_ids, int(cached_ids.size()));
        s.end_turn = true;
        ckpt_add(std::move(s));
    }
    // to_disk = false saat snapshot baru saja dimuat DARI disk (sudah ada di sana).
    void ckpt_add(StateSnapshot&& s, bool to_disk = true) {
        for (size_t i = 0; i < ckpts.size(); ++i)
            if (ckpts[i].ids == s.ids) { ckpt_used[i] = ++ckpt_clock; return; }
        const size_t need = s.bytes();
        if (need == 0 || need > ckpt_budget) return;
        while (!ckpts.empty() && ckpt_bytes() + need > ckpt_budget) {
            size_t lru = ckpts.size();
            for (size_t i = 0; i < ckpts.size(); ++i)
                if (!ckpts[i].pinned && (lru == ckpts.size() || ckpt_used[i] < ckpt_used[lru])) lru = i;
            if (lru == ckpts.size()) return;                  // hanya state tertanam tersisa: snapshot baru tidak disimpan
            if (dk_on()) dk_spill(std::move(ckpts[lru]));   // 1.8.6.dev4: tergusur dari RAM → ke disk (bila belum ada)
            ckpts.erase(ckpts.begin() + long(lru)); ckpt_used.erase(ckpt_used.begin() + long(lru));
        }
        if (to_disk && dk_on() && dk_write_through) { StateSnapshot c = s; dk_spill(std::move(c)); }
        ckpts.push_back(std::move(s)); ckpt_used.push_back(++ckpt_clock);
    }

    // ─── 1.8.6.dev4 (opt-in): tingkat disk untuk checkpoint (BIHABA_CKPT_DIR) ───
    // Checkpoint RAM (2 GB) hilang saat tergusur, saat engine diganti (model lain) atau restart → percakapan/dokumen
    // panjang harus di-prefill ulang dari nol (9B ±300 tok/s: 16k token ≈ 55 s). Di sini checkpoint juga ditulis ke
    // <dir>/<sidik jari model>/ sebagai .tstate v2 (format bake yang sudah ada, sidik jari + ukuran dicek saat muat).
    // Muat = salinan byte persis → jawaban sama dengan restore dari RAM. Semua operasi file di satu antrean serial
    // (urutan tulis/hapus terjaga); snapshot yang belum selesai ditulis dipakai langsung dari memori.
    // Env: BIHABA_CKPT_DIR (mati bila kosong), BIHABA_CKPT_DISK_MB (default 20480), BIHABA_CKPT_DISK_MODE=evict
    // (hanya yang tergusur; default "all" = tulis juga saat dibuat, agar selamat dari restart / ganti model).
    struct DiskJob  { StateSnapshot snap; std::atomic<int> state{0}; };   // 0 menulis, 1 selesai, 2 gagal
    struct DiskCkpt { std::vector<int32_t> ids; std::string path; uint64_t bytes = 0; uint64_t used = 0; bool end_turn = false; std::shared_ptr<DiskJob> job; };
    std::string dk_dir;
    uint64_t dk_budget = uint64_t(20480) << 20;
    bool dk_write_through = true;
    std::vector<DiskCkpt> dckpts;
    uint64_t dk_clock = 0;
    dispatch_queue_t dk_q = nullptr;
    int last_dk_hit = 0;
    bool dk_on() const { return !dk_dir.empty() && dk_q != nullptr; }
    uint64_t dk_bytes() const { uint64_t b = 0; for (const auto& d : dckpts) b += d.bytes; return b; }

    // Header .tstate saja (ids + validasi sidik jari/arsitektur) — untuk indeks saat start, tanpa membaca data layer.
    // 1 = cocok, 0 = sah tetapi tidak muat di --max-seq ini (file dibiarkan), -1 = rusak / bukan untuk model ini.
    int peek_snapshot_ids(const std::string& path, std::vector<int32_t>& ids) const {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) return -1;
        char magic[8] = {0}; int32_t hdr[8] = {0}; uint64_t fp = 0;
        int r = (fread(magic, 1, 8, f) == 8 && memcmp(magic, "TSTATE02", 8) == 0 &&
                 fread(hdr, sizeof(int32_t), 8, f) == 8 && fread(&fp, sizeof(fp), 1, f) == 1 && fp == model_fp &&
                 hdr[0] == n_layers && hdr[1] == dim && hdr[2] == n_kv_heads && hdr[3] == head_dim &&
                 hdr[6] == top_k && hdr[7] == vocab && hdr[4] > 0 && hdr[5] == hdr[4]) ? 1 : -1;
        if (r == 1 && hdr[4] + 9 > max_seq) r = 0;
        if (r == 1) {
            ids.resize(size_t(hdr[5]));
            if (fread(ids.data(), sizeof(int32_t), ids.size(), f) != ids.size()) r = -1;
        }
        fclose(f);
        return r;
    }

    void ckpt_disk_init() {
        const char* d = getenv("BIHABA_CKPT_DIR");
        if (!d || !*d || ckpt_budget == 0) return;
        if (const char* mb = getenv("BIHABA_CKPT_DISK_MB")) dk_budget = uint64_t(std::max(0, atoi(mb))) << 20;
        if (const char* md = getenv("BIHABA_CKPT_DISK_MODE")) dk_write_through = strcmp(md, "evict") != 0;
        if (dk_budget == 0) return;
        char fph[17]; snprintf(fph, sizeof(fph), "%016llx", (unsigned long long)model_fp);
        std::string base = d;
        mkdir(base.c_str(), 0700);
        dk_dir = base + "/" + fph;
        if (mkdir(dk_dir.c_str(), 0700) != 0 && errno != EEXIST) {
            fprintf(stderr, "✗ BIHABA_CKPT_DIR: tidak bisa membuat %s, tingkat disk mati\n", dk_dir.c_str());
            dk_dir.clear(); return;
        }
        dk_q = dispatch_queue_create("bihaba.ckpt.disk", DISPATCH_QUEUE_SERIAL);
        struct Found { std::string path; time_t mt; uint64_t bytes; };
        std::vector<Found> found;
        if (DIR* dp = opendir(dk_dir.c_str())) {
            while (struct dirent* de = readdir(dp)) {
                const std::string n = de->d_name;
                const std::string full = dk_dir + "/" + n;
                if (n.size() > 4 && n.compare(n.size() - 4, 4, ".tmp") == 0) { unlink(full.c_str()); continue; }   // tulis terputus
                if (n.compare(0, 3, "ck-") != 0 || n.size() < 10 || n.compare(n.size() - 7, 7, ".tstate") != 0) continue;
                struct stat st; if (stat(full.c_str(), &st) != 0) continue;
                found.push_back({full, st.st_mtime, uint64_t(st.st_size)});
            }
            closedir(dp);
        }
        std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.mt < b.mt; });
        for (const auto& fo : found) {
            DiskCkpt e; e.path = fo.path; e.bytes = fo.bytes;
            const int pk = peek_snapshot_ids(fo.path, e.ids);
            if (pk < 0) unlink(fo.path.c_str());   // rusak / terpotong
            if (pk != 1) continue;                  // 0: untuk --max-seq yang lebih besar, dibiarkan
            e.used = ++dk_clock;
            dckpts.push_back(std::move(e));
        }
        dk_trim();
        fprintf(stderr, "▸ checkpoint disk: %s (%zu file, %.0f MB, batas %.0f MB, mode %s)\n", dk_dir.c_str(),
                dckpts.size(), dk_bytes() / 1e6, dk_budget / 1e6, dk_write_through ? "all" : "evict");
    }

    // Bebaskan salinan memori dari tulisan yang sudah selesai; buang entri yang gagal ditulis.
    void dk_reap() {
        for (size_t i = 0; i < dckpts.size(); ) {
            auto& e = dckpts[i];
            const int st = e.job ? e.job->state.load() : 1;
            if (st == 2) { dckpts.erase(dckpts.begin() + long(i)); continue; }
            if (st == 1) e.job.reset();
            ++i;
        }
    }

    void dk_remove_at(size_t i) {
        std::string path = dckpts[i].path;
        dispatch_async(dk_q, ^{ unlink(path.c_str()); });   // antrean serial: setelah tulisan yang mungkin tertunda
        dckpts.erase(dckpts.begin() + long(i));
    }

    void dk_trim() {
        while (!dckpts.empty() && dk_bytes() > dk_budget) {
            size_t lru = 0;
            for (size_t i = 1; i < dckpts.size(); ++i) if (dckpts[i].used < dckpts[lru].used) lru = i;
            dk_remove_at(lru);
        }
    }

    void dk_spill(StateSnapshot&& s) {
        dk_reap();
        const uint64_t need = s.bytes();
        if (need == 0 || need > dk_budget || s.ids.empty()) return;
        for (const auto& e : dckpts) if (e.ids == s.ids) return;   // sudah ada di disk (urutan LRU tidak disentuh)
        // Snapshot akhir giliran yang lebih baru menggantikan yang lama dari percakapan yang sama (seperti di RAM).
        if (s.end_turn)
            for (size_t i = 0; i < dckpts.size(); ) {
                const auto& e = dckpts[i];
                if (e.end_turn && e.ids.size() < s.ids.size() && std::equal(e.ids.begin(), e.ids.end(), s.ids.begin())) dk_remove_at(i);
                else ++i;
            }
        char nm[64];
        snprintf(nm, sizeof(nm), "ck-%016llx-%zu.tstate",
                 (unsigned long long)fnv1a(1469598103934665603ULL, s.ids.data(), s.ids.size() * sizeof(int32_t)), s.ids.size());
        const std::string path = dk_dir + "/" + nm;
        for (const auto& e : dckpts) if (e.path == path) return;   // tabrakan hash dengan id lain: lewati
        DiskCkpt e; e.ids = s.ids; e.path = path; e.bytes = need; e.used = ++dk_clock; e.end_turn = s.end_turn;
        e.job = std::make_shared<DiskJob>();
        e.job->snap = std::move(s);
        std::shared_ptr<DiskJob> job = e.job;
        dckpts.push_back(std::move(e));
        dispatch_async(dk_q, ^{
            const bool ok = this->save_snapshot_file(job->snap, path);
            job->state.store(ok ? 1 : 2);
        });
        dk_trim();
    }

    // Muat checkpoint disk terpanjang yang id-nya prefix dari prompt (dan lebih panjang dari `have`) ke LRU RAM,
    // lalu pemilihan biasa (Level 3) memakainya. Tidak untuk state bergambar.
    void dk_promote(const std::vector<int32_t>& pids, size_t have) {
        last_dk_hit = 0;
        if (!dk_on() || vis.active) return;
        dk_reap();
        int best = -1; size_t lcp = have;
        for (size_t i = 0; i < dckpts.size(); ++i) {
            const auto& e = dckpts[i];
            if (e.ids.size() >= pids.size() || e.ids.size() <= lcp) continue;
            if (std::equal(e.ids.begin(), e.ids.end(), pids.begin())) { best = int(i); lcp = e.ids.size(); }
        }
        if (best < 0) return;
        auto t0 = std::chrono::high_resolution_clock::now();
        auto& e = dckpts[size_t(best)];
        StateSnapshot s;
        bool ok;
        if (e.job) { s = e.job->snap; ok = true; }        // masih ditulis → salinan memori
        else ok = load_snapshot_file(s, e.path);
        if (!ok || s.ids != e.ids) { dk_remove_at(size_t(best)); return; }
        e.used = ++dk_clock;
        const double mb = s.bytes() / 1e6;
        if (s.bytes() > ckpt_budget) return;   // RAM tidak muat (BIHABA_CKPT_MB diperkecil sejak ditulis)
        ckpt_add(std::move(s), false);
        last_dk_hit = int(lcp);
        fprintf(stderr, "▸ checkpoint disk dipakai: %zu token, %.0f MB, %.0f ms\n", lcp, mb,
                std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count());
    }

    void dk_touch(const std::vector<int32_t>& ids) {   // checkpoint RAM dipakai → salinan disknya juga baru dipakai
        for (auto& e : dckpts) if (e.ids == ids) { e.used = ++dk_clock; return; }
    }

    void dk_clear() {
        if (!dk_on()) return;
        while (!dckpts.empty()) dk_remove_at(dckpts.size() - 1);
        dispatch_sync(dk_q, ^{});
    }

    bool is_eos(int32_t t) const {
        for (int32_t e : eos_ids) if (t == e) return true;
        return false;
    }

    ~Qwen35Engine() {
        if (kisi_verify.joinable()) kisi_verify.join();   // load gagal sebelum join: thread validasi harus selesai dulu
        for (auto& mf : mapped_files) {
            if (mf.fd != -2 && mf.mapped && mf.mapped != MAP_FAILED) munmap(mf.mapped, mf.fsize);   // -2: owned by kisi::File
            if (mf.fd >= 0) close(mf.fd);
        }
    }

    bool mmap_file_mtl(const std::string& fpath, bool willneed, MappedFile& out_mf, bool make_buf = true) {
        out_mf.fd = open(fpath.c_str(), O_RDONLY);
        if (out_mf.fd < 0) { perror(("open " + fpath).c_str()); return false; }
        struct stat st; fstat(out_mf.fd, &st);
        out_mf.fsize = size_t(st.st_size);
        size_t pg = size_t(getpagesize());
        out_mf.map_len = (out_mf.fsize + pg - 1) & ~(pg - 1);
        out_mf.mapped = mmap(nullptr, out_mf.fsize, PROT_READ, MAP_PRIVATE, out_mf.fd, 0);
        if (out_mf.mapped == MAP_FAILED) { perror(("mmap " + fpath).c_str()); return false; }
        madvise(out_mf.mapped, out_mf.fsize, willneed ? MADV_WILLNEED : MADV_NORMAL);
        total_mapped_bytes += out_mf.fsize;
        if (!make_buf) return true;
        total_mapped_bytes -= out_mf.fsize;
        out_mf.mtl_buf = [dev newBufferWithBytesNoCopy:out_mf.mapped length:out_mf.map_len
                                              options:MTLResourceStorageModeShared deallocator:nil];
        if (!out_mf.mtl_buf) {
            fprintf(stderr, "newBufferWithBytesNoCopy failed on %s (%.2f GB)\n", fpath.c_str(), out_mf.fsize / 1e9);
            return false;
        }
        total_mapped_bytes += out_mf.fsize;
        return true;
    }

    // Direct Zero-Copy .safetensors Multi-Shard Loader (0 GB Disk Duplication!)
    // KISI (Bihaba engine): HF tensor name used by the loader → KISI name (spec appendix A.2), "" when not present.
    static std::string hf2kisi(const std::string& k) {
        if (k == "model.embed_tokens.weight") return "emb";
        // QPACK companions are found through tensor_ext (scales/biases indices), not by name
        if (k == "lm_head.weight") return "kepala";
        if (k == "model.norm.weight") return "norm_akhir";
        if (k.compare(0, 29, "model.hyper_connection_mixer.") == 0) return strip_weight(k.substr(6));   // Qwen4, layer −1
        static const char* P = "model.layers.";
        if (k.compare(0, 13, P) != 0) return "";
        const size_t d = k.find('.', 13);
        if (d == std::string::npos) return "";
        const std::string li = "L" + k.substr(13, d - 13) + ".", r = k.substr(d + 1);
        static const std::pair<const char*, const char*> M[] = {
            {"input_layernorm.weight", "n1"}, {"post_attention_layernorm.weight", "n2"},
            {"mlp.gate_proj.weight", "ffn_gate"}, {"mlp.up_proj.weight", "ffn_up"}, {"mlp.down_proj.weight", "ffn_down"},
            {"linear_attn.in_proj_qkv.weight", "qkv"}, {"linear_attn.in_proj_z.weight", "z"}, {"linear_attn.in_proj_a.weight", "a"},
            {"linear_attn.in_proj_b.weight", "b"}, {"linear_attn.out_proj.weight", "keluar"}, {"linear_attn.conv1d.weight", "konv"},
            {"linear_attn.A_log", "A_log"}, {"linear_attn.dt_bias", "dt_bias"}, {"linear_attn.norm.weight", "gn"},
            {"self_attn.q_proj.weight", "q"}, {"self_attn.k_proj.weight", "k"}, {"self_attn.v_proj.weight", "v"},
            {"self_attn.o_proj.weight", "o"}, {"self_attn.q_norm.weight", "qn"}, {"self_attn.k_norm.weight", "kn"}};
        for (const auto& m : M) if (r == m.first) return li + m.second;
        // family 3: MoE tensors keep the MLX suffix (L<i>.mlp.switch_mlp.gate_proj, L<i>.mlp.gate, L<i>.mlp.shared_expert…)
        if (r.compare(0, 4, "mlp.") == 0 && r.size() > 11 && r.compare(r.size() - 7, 7, ".weight") == 0) return li + r.substr(0, r.size() - 7);
        // family 3, Qwen4 modules: the MLX name without ".weight"; QPACK companions keep ".scales"/".biases"
        for (const char* q4p : {"attn_hyper_connection.", "mlp_hyper_connection.", "ple.", "self_attn.indexer."})
            if (r.compare(0, strlen(q4p), q4p) == 0) return li + strip_weight(r);
        return "";
    }
    static std::string strip_weight(const std::string& r) {
        return (r.size() > 7 && r.compare(r.size() - 7, 7, ".weight") == 0) ? r.substr(0, r.size() - 7) : r;
    }
    // Norms stored as raw HF values (profile norm_plus_one = 1) scale by (1 + w); MLX checkpoints have the +1 baked in,
    // so the loader adds it for exactly the norms mlx-lm shifts. Not the DeltaNet gated norm (linear_attn.norm).
    static bool kisi_is_plus_one_norm(const std::string& k) {
        for (const char* sfx : {".input_layernorm.weight", ".post_attention_layernorm.weight", ".q_norm.weight", ".k_norm.weight"})
            if (k.size() > strlen(sfx) && k.compare(k.size() - strlen(sfx), strlen(sfx), sfx) == 0) return true;
        return k == "model.norm.weight";
    }

    bool load_safetensors_dir(const std::string& dir_path, int override_topk, bool force_willneed, int req_max_seq) {
        direct_st_mode = true;
        max_seq = req_max_seq;
        // Bihaba engine: a .kisi4 file. Container rules are checked by kisi::File before any byte is used; tokenizer,
        // generation_config and chat template are read from the file's folder.
        std::string base_dir = dir_path;
        if (dir_path.size() > 6 && dir_path.compare(dir_path.size() - 6, 6, ".kisi4") == 0) {
            kf.reset(new kisi::File());
            // Validasi berat (berkas tertanam selain config.json, hash akar, tanda tangan) berjalan di thread terpisah selama
            // buffer GPU dibangun; load() menunggu hasilnya sebelum "Ready" dan menolak berkas bila gagal. Semua aturan
            // pembatas tetap dicek di sini sebelum byte mana pun dipakai.
            if (!kf->open(dir_path, /*defer_heavy=*/true)) { fprintf(stderr, "✗ KISI ditolak (%s): %s\n", dir_path.c_str(), kf->error().c_str()); return false; }
            kisi_verify = std::thread([this] { kisi_verify_ok = kf->finish(); });
            if (g_kisi_awal) awal_on = kisi::awal_start(*kf, dir_path, g_kisi_awal);
            const kisi::Profile& P = kf->prof();
            if (!P.known || (P.family != 1 && P.family != 3)) {
                fprintf(stderr, "✗ KISI valid, tetapi belum didukung engine Bihaba: profil family %u (didukung: 1 Qwen3.5 hibrida, 3 MoE hibrida)\n", P.family);
                return false;
            }
            if (P.family == 3) {   // family 3 = MoE hibrida: Qwen3.5-MoE, atau Qwen4 (hc + PLE/n-gram + indexer + output gate)
                const kisi::Profile3& X = P.x3;
                const bool any_ext = X.hc_count || X.ple_dim || X.ngram_size || X.ix_heads || X.output_gate;
                if (any_ext && !(X.hc_count && X.ple_dim && X.ngram_size && X.heads_per_ngram)) {
                    fprintf(stderr, "✗ KISI valid, tetapi ekstensi family 3 tanpa set Qwen4 lengkap (hc, PLE, n-gram) belum didukung engine Bihaba\n");
                    return false;
                }
                if (!X.norm_topk || !X.shared_ffn) {
                    fprintf(stderr, "✗ KISI valid, tetapi MoE tanpa norm_topk atau tanpa expert bersama belum didukung engine Bihaba\n");
                    return false;
                }
            }
            if (P.attn_plain) { fprintf(stderr, "✗ KISI: attention tanpa gerbang (attn_plain) belum didukung\n"); return false; }
            for (const kisi::Tensor& t : kf->tensors_list())
                if (t.shard != 0) { fprintf(stderr, "✗ KISI valid, tetapi model ber-shard belum didukung engine Bihaba\n"); return false; }
            // Scales/biases QPACK: kernel memakai satu tipe untuk semua matriks (FP16 atau BF16). Tipe mayoritas dipakai
            // tanpa salin; scale bertipe lain (F32, atau campuran) dikonversi sekali saat muat.
            {
                size_t nbf = 0, nf16 = 0;
                for (const kisi::Tensor& t : kf->tensors_list())
                    if (t.dtype == kisi::QPACK) (kf->tensors_list()[t.scales].dtype == kisi::BF16 ? nbf : nf16)++;
                scales_bf16 = nbf > nf16;
            }
            kisi_mode = true;
            kisi_plus_one = P.norm_plus_one != 0;
            const size_t sl = dir_path.find_last_of('/');
            base_dir = sl == std::string::npos ? "." : dir_path.substr(0, sl);
        }
        model_dir = base_dir;

        auto read_json = [&](const std::string& rel) -> NSDictionary* {
            NSString* p = [NSString stringWithUTF8String:(base_dir + "/" + rel).c_str()];
            NSData* d = [NSData dataWithContentsOfFile:p];
            if (!d && kisi_mode && kf)        // single-file KISI: the same file embedded in the .kisi4 (section 18)
                for (const auto& f : kf->embedded_files())
                    if (f.name == rel) { d = [NSData dataWithBytes:kf->file_data(f) length:NSUInteger(f.bytes)]; break; }
            if (!d) return nil;
            return [NSJSONSerialization JSONObjectWithData:d options:0 error:nil];
        };

        NSDictionary* cfg = nil;
        if (kisi_mode) {   // hyper-parameters from the KISI profile (normative), not from a config.json next to the file
            const kisi::Profile& P = kf->prof();
            NSMutableArray* lt = [NSMutableArray new];
            for (const kisi::Layer& L : kf->layer_table()) {
                if (L.kind != 5 && L.kind != 6) {
                    fprintf(stderr, "✗ KISI: lapis jenis %s belum didukung engine Bihaba (didukung: qdelta, qattn)\n", kisi::layer_kind_name(L.kind));
                    return false;
                }
                [lt addObject:(L.kind == 5 ? @"linear_attention" : @"full_attention")];
            }
            NSMutableDictionary* c = [NSMutableDictionary new];
            c[@"model_type"] = @"qwen3_5_text";
            c[@"num_hidden_layers"] = @(P.n_layers); c[@"hidden_size"] = @(P.dim); c[@"vocab_size"] = @(P.vocab);
            c[@"rms_norm_eps"] = @(P.eps); c[@"num_attention_heads"] = @(P.heads); c[@"num_key_value_heads"] = @(P.kv_heads);
            c[@"head_dim"] = @(P.head_dim); c[@"linear_num_key_heads"] = @(P.nk); c[@"linear_num_value_heads"] = @(P.nv);
            c[@"linear_key_head_dim"] = @(P.dk); c[@"linear_value_head_dim"] = @(P.dv); c[@"linear_conv_kernel_dim"] = @(P.conv_k);
            c[@"intermediate_size"] = @(P.ffn); c[@"tie_word_embeddings"] = @(P.tie != 0); c[@"layer_types"] = lt;
            if (P.family == 3) {
                c[@"model_type"] = @"qwen3_5_moe_text";
                c[@"num_experts"] = @(P.x3.num_experts); c[@"num_experts_per_tok"] = @(P.x3.top_k);
                c[@"moe_intermediate_size"] = @(P.x3.moe_ffn); c[@"shared_expert_intermediate_size"] = @(P.x3.shared_ffn);
                c[@"norm_topk_prob"] = @YES;
                const kisi::Profile3& X = P.x3;
                if (X.hc_count > 0) {   // Qwen4: hyper-connections, PLE/n-gram, indexer, output gate (spec 11, family 3)
                    c[@"model_type"] = @"qwen4_moe_text";
                    c[@"hc_count"] = @(X.hc_count); c[@"hc_lowrank"] = @(X.hc_lowrank);
                    c[@"ple_embed_dim"] = @(X.ple_dim); c[@"ple_conv_kernel_size"] = @(X.ple_conv_k);
                    c[@"ngram_size"] = @(X.ngram_size); c[@"heads_per_ngram"] = @(X.heads_per_ngram);
                    c[@"indexer_n_heads"] = @(X.ix_heads); c[@"indexer_kv_heads"] = @(X.ix_kv_heads);
                    c[@"indexer_head_dim"] = @(X.ix_head_dim); c[@"indexer_budget"] = @(X.ix_budget);
                    c[@"indexer_compress_ratio"] = @(X.ix_compress);
                    c[@"output_gate_type"] = X.output_gate ? @"sigmoid" : @"silu";   // 4.3.3: 0 = SiLU gate, not "no gate"
                    NSMutableArray* pl = [NSMutableArray new];
                    for (uint32_t b = 0; b < P.n_layers; ++b) if ((X.ple_layers[b / 8] >> (b % 8)) & 1) [pl addObject:@(b + 1)];
                    c[@"ple_layer_ids"] = pl;                       // 1-based, as in config.json
                    if (P.eos_id != 0xFFFFFFFFu) c[@"ngram_eos_token_id"] = @(P.eos_id);   // n-gram history uses the text eos
                    // KISI 4.3.3: the n-gram hash seed is fixed at 1234 for family 3 (it is not in value_root). An embedded
                    // config.json that names another seed describes a different model: rejected, not silently changed.
                    c[@"seed"] = @1234;
                    if (const kisi::EmbeddedFile* ef = kf->file("config.json")) {
                        NSData* d = [NSData dataWithBytesNoCopy:(void*)kf->file_data(*ef) length:NSUInteger(ef->bytes) freeWhenDone:NO];
                        id ec = [NSJSONSerialization JSONObjectWithData:d options:0 error:nil];
                        NSDictionary* et = [ec isKindOfClass:[NSDictionary class]] ? (ec[@"text_config"] ?: ec) : nil;
                        id sd = [et isKindOfClass:[NSDictionary class]] ? et[@"seed"] : nil;
                        if (sd && (![sd isKindOfClass:[NSNumber class]] || [sd unsignedLongLongValue] != 1234ULL)) {
                            fprintf(stderr, "✗ KISI: seed n-gram %s di config.json tertanam, family 3 menetapkan 1234\n",
                                    [[sd description] UTF8String]);
                            return false;
                        }
                    }
                }
            }
            c[@"rope_parameters"] = @{@"rope_theta": @(P.rope_theta), @"rope_type": @"default",
                                      @"partial_rotary_factor": @(double(P.rot_dim) / double(P.head_dim)), @"mrope_section": @[@11, @11, @10]};
            if (P.eos_id != 0xFFFFFFFFu) c[@"eos_token_id"] = @(P.eos_id);
            if (P.version >= 2) {
                // Profil v2 (KISI 4.3 §3) membawa RoPE dan daftar EOS sendiri: dipakai langsung, config.json tertanam tidak perlu.
                if (P.rope_type == 1 || (P.rope_type == 2 && !(P.rope_flags & 1))) {
                    fprintf(stderr, "✗ KISI valid, tetapi RoPE %s belum didukung engine Bihaba (didukung: default, YaRN dengan truncate)\n",
                            P.rope_type == 1 ? "linear" : "YaRN tanpa truncate");
                    return false;
                }
                NSMutableDictionary* m = [@{@"rope_theta": @(P.rope_theta), @"partial_rotary_factor": @(double(P.rot_dim) / double(P.head_dim)),
                                            @"rope_type": (P.rope_type == 2 ? @"yarn" : @"default")} mutableCopy];
                if (P.rope_type == 2) {
                    m[@"factor"] = @(double(P.rope_factor)); m[@"original_max_position_embeddings"] = @(P.rope_orig_ctx);
                    m[@"beta_fast"] = @(double(P.yarn_beta_fast)); m[@"beta_slow"] = @(double(P.yarn_beta_slow));
                    m[@"attention_factor"] = @(double(P.yarn_attn_factor));
                }
                const bool has_mr = P.mrope_section[0] + P.mrope_section[1] + P.mrope_section[2] > 0;
                m[@"mrope_section"] = has_mr ? @[@(P.mrope_section[0]), @(P.mrope_section[1]), @(P.mrope_section[2])] : @[@11, @11, @10];
                if (has_mr) m[@"mrope_interleaved"] = @(P.mrope_interleaved != 0);
                c[@"rope_parameters"] = m;
                if (P.n_eos > 0) {
                    NSMutableArray* eo = [NSMutableArray new];
                    for (uint32_t i = 0; i < P.n_eos; ++i) [eo addObject:@(P.eos_ids[i])];
                    c[@"eos_token_id"] = eo;
                }
                if (P.rope_type == 2) fprintf(stderr, "▸ KISI: RoPE yarn (factor %g) dari profil versi 2\n", double(P.rope_factor));
            }
            // Profil v1 tidak memuat penskalaan RoPE (YaRN, attention_factor, mrope_interleaved). Bila berkas membawa
            // config.json asal (seksi files, dijaga SHA-256 + akar), parameter RoPE diambil dari sana; theta dan faktor
            // rotary tetap dari profil (normatif). Tanpa ini model YaRN (mis. Qwythos-9B, factor 4) menghitung RoPE lain.
            if (const kisi::EmbeddedFile* ef = P.version >= 2 ? nullptr : kf->file("config.json")) {
                NSData* d = [NSData dataWithBytesNoCopy:(void*)kf->file_data(*ef) length:NSUInteger(ef->bytes) freeWhenDone:NO];
                id ec = [NSJSONSerialization JSONObjectWithData:d options:0 error:nil];
                NSDictionary* et = [ec isKindOfClass:[NSDictionary class]] ? (ec[@"text_config"] ?: ec) : nil;
                id rpe = [et isKindOfClass:[NSDictionary class]] ? (et[@"rope_parameters"] ?: et[@"rope_scaling"]) : nil;
                if ([rpe isKindOfClass:[NSDictionary class]]) {
                    NSMutableDictionary* m = [rpe mutableCopy];
                    const double prf = double(P.rot_dim) / double(P.head_dim);
                    if (m[@"rope_theta"] && std::fabs([m[@"rope_theta"] doubleValue] - P.rope_theta) > 1e-6 * P.rope_theta)
                        fprintf(stderr, "⚠ KISI: rope_theta config.json tertanam (%g) ≠ profil (%g) → profil dipakai\n", [m[@"rope_theta"] doubleValue], P.rope_theta);
                    if (m[@"partial_rotary_factor"] && std::fabs([m[@"partial_rotary_factor"] doubleValue] - prf) > 1e-9)
                        fprintf(stderr, "⚠ KISI: partial_rotary_factor config.json tertanam ≠ profil → profil dipakai\n");
                    m[@"rope_theta"] = @(P.rope_theta);
                    m[@"partial_rotary_factor"] = @(prf);
                    if (!m[@"mrope_section"]) m[@"mrope_section"] = @[@11, @11, @10];
                    c[@"rope_parameters"] = m;
                    if (m[@"rope_type"] && ![m[@"rope_type"] isEqual:@"default"])
                        fprintf(stderr, "▸ KISI: RoPE %s (factor %g) dari config.json tertanam (profil v1 belum memuat penskalaan RoPE)\n",
                                [[m[@"rope_type"] description] UTF8String], m[@"factor"] ? [m[@"factor"] doubleValue] : 1.0);
                }
            }
            cfg = c;
            model_fp = kf->meta_hash64();
        } else {
            cfg = read_json("config.json");
            if (NSData* cfg_raw = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:(dir_path + "/config.json").c_str()]])
                model_fp = fnv1a(1469598103934665603ULL, [cfg_raw bytes], [cfg_raw length]);
        }
        if (!cfg) { fprintf(stderr, "Cannot read %s/config.json\n", dir_path.c_str()); return false; }
        NSDictionary* tc = cfg[@"text_config"] ?: cfg;

        n_layers     = [tc[@"num_hidden_layers"] intValue];
        dim          = [tc[@"hidden_size"] intValue];
        vocab        = [tc[@"vocab_size"] intValue];
        rms_eps      = tc[@"rms_norm_eps"] ? [tc[@"rms_norm_eps"] floatValue] : 1e-6f;
        n_heads      = [tc[@"num_attention_heads"] intValue];
        n_kv_heads   = [tc[@"num_key_value_heads"] intValue];
        head_dim     = tc[@"head_dim"] ? [tc[@"head_dim"] intValue] : 256;
        lin_kh       = tc[@"linear_num_key_heads"] ? [tc[@"linear_num_key_heads"] intValue] : 16;
        lin_vh       = tc[@"linear_num_value_heads"] ? [tc[@"linear_num_value_heads"] intValue] : 32;
        lin_khd      = tc[@"linear_key_head_dim"] ? [tc[@"linear_key_head_dim"] intValue] : 128;
        lin_vhd      = tc[@"linear_value_head_dim"] ? [tc[@"linear_value_head_dim"] intValue] : 128;
        conv_k       = tc[@"linear_conv_kernel_dim"] ? [tc[@"linear_conv_kernel_dim"] intValue] : 4;
        num_experts  = tc[@"num_experts"] ? [tc[@"num_experts"] intValue] : 0;
        is_moe       = (num_experts > 0);
        top_k        = (override_topk > 0) ? override_topk : (tc[@"num_experts_per_tok"] ? [tc[@"num_experts_per_tok"] intValue] : 4);
        moe_inter    = tc[@"moe_intermediate_size"] ? [tc[@"moe_intermediate_size"] intValue] : 512;
        shared_inter = tc[@"shared_expert_intermediate_size"] ? [tc[@"shared_expert_intermediate_size"] intValue] : 512;
        dense_inter  = tc[@"intermediate_size"] ? [tc[@"intermediate_size"] intValue] : 0;
        arch_name    = is_moe ? "qwen3_5_moe" : "qwen3_5";
        {
            NSString* mt = cfg[@"model_type"];
            q4 = tc[@"hc_count"] != nil || (mt && [mt hasPrefix:@"qwen4"]);
        }
        if (q4) {
            arch_name   = "qwen4_moe";
            hc_count    = tc[@"hc_count"] ? [tc[@"hc_count"] intValue] : 4;
            hc_lowrank  = tc[@"hc_lowrank"] ? [tc[@"hc_lowrank"] intValue] : 256;
            NSString* og = tc[@"output_gate_type"] ?: tc[@"hidden_act"];
            dn_gate_sig = og && [og isEqualToString:@"sigmoid"];
            ng_n  = tc[@"ngram_size"] ? [tc[@"ngram_size"] intValue] : 3;
            ng_hp = tc[@"heads_per_ngram"] ? [tc[@"heads_per_ngram"] intValue] : 8;
            ple_dim = tc[@"ple_embed_dim"] ? [tc[@"ple_embed_dim"] intValue] : 2048;
            ple_ck  = tc[@"ple_conv_kernel_size"] ? [tc[@"ple_conv_kernel_size"] intValue] : 4;
            id te = tc[@"ngram_eos_token_id"] ?: tc[@"eos_token_id"];   // KISI: the profile's text eos (list order may differ)
            ng_eos = [te isKindOfClass:[NSArray class]] ? [((NSArray*)te)[0] intValue] : (te ? [te intValue] : 248044);
            NSArray* pl = tc[@"ple_layer_ids"];
            if (pl.count > 1) { fprintf(stderr, "✗ Qwen4: lebih dari satu layer PLE belum didukung\n"); return false; }
            ple_layer = pl.count == 1 ? [pl[0] intValue] - 1 : -1;   // ple_layer_ids dihitung dari 1
            if (ng_n < 2 || ng_n > 8) { fprintf(stderr, "✗ Qwen4: ngram_size %d tidak didukung\n", ng_n); return false; }
            ng_hd = ple_dim / ((ng_n - 1) * ng_hp);
            // Pengali hash n-gram (splitmix64), sama dengan _ngram_multipliers(seed + 10007 · indeks PLE); indeks PLE = 0
            auto smix = [](uint64_t v) {
                v += 0x9E3779B97F4A7C15ULL;
                v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ULL;
                v = (v ^ (v >> 27)) * 0x94D049BB133111EBULL;
                return v ^ (v >> 31);
            };
            const uint64_t seed = tc[@"seed"] ? [tc[@"seed"] unsignedLongLongValue] : 1234ULL;
            const uint64_t half_ = std::max<uint64_t>(1, (0x7FFFFFFFFFFFFFFFULL / uint64_t(std::max(vocab, 1))) / 2);
            for (int i = 0; i < ng_n; ++i) ng_mult[i] = 2 * (smix(seed + 0x9E3779B97F4A7C15ULL * uint64_t(i + 1)) % half_) + 1;
            qsa_budget = tc[@"indexer_budget"] ? [tc[@"indexer_budget"] intValue] : 2048;
            qsa_r      = tc[@"indexer_compress_ratio"] ? [tc[@"indexer_compress_ratio"] intValue] : 4;
            qsa_nh     = tc[@"indexer_n_heads"] ? [tc[@"indexer_n_heads"] intValue] : 4;
            qsa_hd     = tc[@"indexer_head_dim"] ? [tc[@"indexer_head_dim"] intValue] : 128;
            const int ikv = tc[@"indexer_kv_heads"] ? [tc[@"indexer_kv_heads"] intValue] : 1;
            qsa = true;
            if (ikv != 1 || qsa_nh != 4 || qsa_hd != 128 || qsa_r < 1 || qsa_budget % qsa_r) qsa = false;
            if (!qsa && max_seq > qsa_budget) {
                fprintf(stderr, "  [Qwen4] indexer QSA tidak didukung untuk konfigurasi ini → konteks dibatasi %d token\n", qsa_budget);
                max_seq = qsa_budget;
            }
            if (qsa && max_seq / qsa_r + 1 > 1024 * 32) { fprintf(stderr, "✗ Qwen4: --max-seq terlalu besar untuk QSA\n"); return false; }
        }

        // Layer types
        std::vector<int> ltypes(n_layers, 0);
        NSArray* raw_lt = tc[@"layer_types"];
        if (raw_lt && int([raw_lt count]) == n_layers) {
            for (int i = 0; i < n_layers; ++i) ltypes[i] = [raw_lt[i] isEqualToString:@"full_attention"] ? 1 : 0;
        } else {
            int interval = tc[@"full_attention_interval"] ? [tc[@"full_attention_interval"] intValue] : 4;
            for (int i = 0; i < n_layers; ++i) ltypes[i] = (((i + 1) % interval) == 0) ? 1 : 0;
        }

        // EOS detection (config + generation_config + tokenizer.json)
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
                if ([c isEqualToString:@"<|im_end|>"] || [c isEqualToString:@"<|endoftext|>"]) add_eos(at[@"id"]);
            }
        }
        if (eos_ids.empty()) { eos_ids = {248046, 248044}; }

        // Load shard index & mmap every shard once
        NSDictionary* idx = kisi_mode ? nil : read_json("model.safetensors.index.json");
        NSDictionary* wmap = nil;
        std::unordered_map<std::string, int> shard_idx_map;

        auto open_shard = [&](const std::string& fname) -> int {
            auto it = shard_idx_map.find(fname);
            if (it != shard_idx_map.end()) return it->second;
            MappedFile mf;
            if (!mmap_file_mtl(dir_path + "/" + fname, force_willneed, mf, /*make_buf=*/!q4)) exit(1);
            uint64_t hlen = 0; memcpy(&hlen, mf.mapped, 8);
            mf.data_off = 8 + hlen;
            NSData* hdata = [NSData dataWithBytesNoCopy:(uint8_t*)mf.mapped + 8 length:hlen freeWhenDone:NO];
            mf.header = [NSJSONSerialization JSONObjectWithData:hdata options:0 error:nil];
            if (!mf.header) { fprintf(stderr, "Bad safetensors header in %s\n", fname.c_str()); exit(1); }
            if (q4) {   // segmen GPU = komplemen rentang tabel n-gram (dibulatkan ke halaman)
                std::vector<std::pair<uint64_t, uint64_t>> cpu;
                for (NSString* k in mf.header) {
                    if (![k containsString:@".ngram_embedding."]) continue;
                    NSArray* o = mf.header[k][@"data_offsets"];
                    cpu.push_back({mf.data_off + [o[0] unsignedLongLongValue], mf.data_off + [o[1] unsignedLongLongValue]});
                }
                std::sort(cpu.begin(), cpu.end());
                const uint64_t pg = uint64_t(getpagesize());
                uint64_t cur = 0;
                auto add_seg = [&](uint64_t a, uint64_t b) {
                    a &= ~(pg - 1); b = std::min<uint64_t>((b + pg - 1) & ~(pg - 1), mf.map_len);
                    if (b <= a) return;
                    MappedFile::Seg sg; sg.off = a; sg.len = b - a;
                    sg.buf = [dev newBufferWithBytesNoCopy:(uint8_t*)mf.mapped + a length:sg.len
                                                   options:MTLResourceStorageModeShared deallocator:nil];
                    if (!sg.buf) { fprintf(stderr, "newBufferWithBytesNoCopy (segmen) gagal di %s\n", fname.c_str()); exit(1); }
                    mf.segs.push_back(sg);
                };
                for (auto& r : cpu) {
                    if (r.first > cur) add_seg(cur, r.first);
                    cur = std::max(cur, r.second);
                    // tabel: baca ke page cache di latar belakang (CPU membaca baris acak per token)
                    const uint64_t a = r.first & ~(pg - 1);
                    madvise((uint8_t*)mf.mapped + a, size_t(r.second - a), MADV_WILLNEED);
                }
                if (cur < mf.fsize) add_seg(cur, mf.fsize);
            }
            int id_i = int(mapped_files.size());
            mapped_files.push_back(mf);
            shard_idx_map[fname] = id_i;
            return id_i;
        };

        if (kisi_mode) {   // one Metal buffer over the whole read-only mapping of kisi::File (no copy; payload 16 KiB-aligned)
            MappedFile mf;
            mf.fd = -2;
            mf.mapped = const_cast<uint8_t*>(kf->base());
            mf.fsize = size_t(kf->size());
            const size_t pg = size_t(getpagesize());
            mf.map_len = (mf.fsize + pg - 1) / pg * pg;
            if (q4) {   // Qwen4: as for safetensors, the n-gram tables (CPU only, ±10 GB) stay outside the GPU segments
                std::vector<std::pair<uint64_t, uint64_t>> cpu;
                for (const kisi::Tensor& t : kf->tensors_list())
                    if (t.name.find(".ngram_embedding.") != std::string::npos) cpu.push_back({t.offset, t.offset + t.bytes});
                std::sort(cpu.begin(), cpu.end());
                uint64_t cur = 0;
                auto add_seg = [&](uint64_t a, uint64_t b) {
                    a &= ~uint64_t(pg - 1); b = std::min<uint64_t>((b + pg - 1) & ~uint64_t(pg - 1), mf.map_len);
                    if (b <= a) return;
                    MappedFile::Seg sg; sg.off = a; sg.len = b - a;
                    sg.buf = [dev newBufferWithBytesNoCopy:(uint8_t*)mf.mapped + a length:sg.len
                                                   options:MTLResourceStorageModeShared deallocator:nil];
                    if (!sg.buf) { fprintf(stderr, "✗ KISI: newBufferWithBytesNoCopy (segmen) gagal\n"); exit(1); }
                    mf.segs.push_back(sg);
                };
                for (auto& r : cpu) {
                    if (r.first > cur) add_seg(cur, r.first);
                    cur = std::max(cur, r.second);
                    const uint64_t a = r.first & ~uint64_t(pg - 1);
                    madvise((uint8_t*)mf.mapped + a, size_t(r.second - a), MADV_WILLNEED);   // CPU reads random rows
                }
                if (cur < mf.fsize) add_seg(cur, mf.fsize);
            } else {
                mf.mtl_buf = [dev newBufferWithBytesNoCopy:mf.mapped length:mf.map_len options:MTLResourceStorageModeShared deallocator:nil];
                if (!mf.mtl_buf) { fprintf(stderr, "✗ KISI: newBufferWithBytesNoCopy gagal\n"); return false; }
            }
            total_mapped_bytes += mf.fsize;
            mapped_files.push_back(mf);
        } else if (idx && idx[@"weight_map"]) {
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
            if (kisi_mode) { const std::string kn = hf2kisi(k); return !kn.empty() && kf->find(kn) != nullptr; }
            return wmap[[NSString stringWithUTF8String:k.c_str()]] != nil;
        };

        std::string pfx = has_key("language_model.model.norm.weight") ? "language_model." : "";

        struct RawRef {
            int shard;
            uint64_t off, len;
            std::string dtype;
            std::vector<int64_t> shape;
        };
        auto find_tensor = [&](const std::string& k) -> RawRef {
            if (kisi_mode) {
                const std::string kn = hf2kisi(k);
                const kisi::Tensor* t = kn.empty() ? nullptr : kf->find(kn);
                if (!t) { fprintf(stderr, "✗ KISI: tensor %s (%s) tidak ada di berkas\n", kn.c_str(), k.c_str()); exit(1); }
                RawRef r{0, t->offset, t->bytes, kisi::dtype_name(t->dtype), {}};
                for (uint32_t i = 0; i < t->ndim; ++i) r.shape.push_back(int64_t(t->shape[i]));
                return r;
            }
            NSString* nk = [NSString stringWithUTF8String:k.c_str()];
            NSString* fn = wmap[nk];
            if (!fn) { fprintf(stderr, "Missing safetensors key: %s\n", k.c_str()); exit(1); }
            int si = open_shard([fn UTF8String]);
            NSDictionary* info = mapped_files[si].header[nk];
            if (!info) { fprintf(stderr, "Missing header entry: %s\n", k.c_str()); exit(1); }
            NSArray* offs = info[@"data_offsets"];
            uint64_t s = [offs[0] unsignedLongLongValue], e = [offs[1] unsignedLongLongValue];
            RawRef r{si, mapped_files[si].data_off + s, e - s, [info[@"dtype"] UTF8String], {}};
            for (NSNumber* d in info[@"shape"]) r.shape.push_back([d longLongValue]);
            return r;
        };

        // Accumulate small converted 1D/conv/RoPE tensors into a single compact RAM MTLBuffer (<40 MB!)
        std::vector<uint8_t> small_blob;
        small_blob.reserve(48 * 1024 * 1024);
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
            const float add = (kisi_mode && kisi_plus_one && kisi_is_plus_one_norm(k)) ? 1.0f : 0.0f;   // KISI: raw (1 + w) norms
            if (r.dtype == "F16" && add == 0.0f) {
                memcpy(out.data(), ptr, n * 2);
            } else if (r.dtype == "F16") {
                const uint16_t* p16 = (const uint16_t*)ptr;
                for (size_t i = 0; i < n; ++i) out[i] = f32_to_f16_bits(f16_bits_to_f32(p16[i]) + add);
            } else if (r.dtype == "BF16") {
                const uint16_t* p16 = (const uint16_t*)ptr;
                for (size_t i = 0; i < n; ++i) out[i] = f32_to_f16_bits(bf16_to_f32(p16[i]) + add);
            } else if (r.dtype == "F32") {
                const float* pf = (const float*)ptr;
                for (size_t i = 0; i < n; ++i) out[i] = f32_to_f16_bits(pf[i] + add);
            } else {
                fprintf(stderr, "Unsupported small tensor dtype %s for %s\n", r.dtype.c_str(), k.c_str()); exit(1);
            }
            return append_small(out.data(), n * 2);
        };

        auto load_small_f32 = [&](const std::string& k) -> uint64_t {
            RawRef r = find_tensor(k);
            const uint8_t* ptr = (const uint8_t*)mapped_files[r.shard].mapped + r.off;
            size_t n = 1; for (auto d : r.shape) n *= size_t(d);
            std::vector<float> out(n);
            if (r.dtype == "F32") {
                memcpy(out.data(), ptr, n * 4);
            } else if (r.dtype == "BF16") {
                const uint16_t* p16 = (const uint16_t*)ptr;
                for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p16[i]);
            } else if (r.dtype == "F16") {
                const uint16_t* p16 = (const uint16_t*)ptr;
                for (size_t i = 0; i < n; ++i) out[i] = f16_bits_to_f32(p16[i]);
            } else {
                fprintf(stderr, "Unsupported f32 tensor dtype %s for %s\n", r.dtype.c_str(), k.c_str()); exit(1);
            }
            return append_small(out.data(), n * 4);
        };

        // Build Standard or YaRN Partial RoPE cos/sin table directly in C++!
        NSDictionary* rp = tc[@"rope_parameters"];
        double prf = tc[@"partial_rotary_factor"] ? [tc[@"partial_rotary_factor"] doubleValue]
                   : (rp && rp[@"partial_rotary_factor"] ? [rp[@"partial_rotary_factor"] doubleValue] : 0.25);
        rope_dim = int(std::llround(head_dim * prf));
        {   // 1.7.6.dev8 MRoPE (vision): batas selector interleaved dari mrope_section [t, h, w]
            NSDictionary* rs = rp ? rp : tc[@"rope_scaling"];
            NSArray* sec = rs ? rs[@"mrope_section"] : nil;
            if (!sec && tc[@"rope_scaling"]) sec = tc[@"rope_scaling"][@"mrope_section"];
            const int hr = rope_dim / 2;
            if ([sec isKindOfClass:[NSArray class]] && sec.count == 3) {
                mr_hlim = std::min(3 * [sec[1] intValue], hr); mr_wlim = std::min(3 * [sec[2] intValue], hr);
            } else { mr_hlim = std::min(33, hr); mr_wlim = std::min(30, hr); }
        }
        double theta = (rp && rp[@"rope_theta"]) ? [rp[@"rope_theta"] doubleValue]
                     : (tc[@"rope_theta"] ? [tc[@"rope_theta"] doubleValue] : 10000000.0);
        int half_r = rope_dim / 2;
        std::vector<double> inv_freq(half_r);
        for (int i = 0; i < half_r; ++i) inv_freq[i] = 1.0 / std::pow(theta, double(2 * i) / double(rope_dim));
        double mscale = 1.0;
        if (rp && rp[@"rope_type"] && [rp[@"rope_type"] isEqualToString:@"yarn"] && rp[@"factor"] && [rp[@"factor"] doubleValue] > 1.0) {
            double factor   = [rp[@"factor"] doubleValue];
            double orig_max = rp[@"original_max_position_embeddings"] ? [rp[@"original_max_position_embeddings"] doubleValue] : 262144.0;
            double b_fast   = rp[@"beta_fast"] ? [rp[@"beta_fast"] doubleValue] : 32.0;
            double b_slow   = rp[@"beta_slow"] ? [rp[@"beta_slow"] doubleValue] : 1.0;
            auto corr = [&](double nr) { return (rope_dim * std::log(orig_max / (nr * 2.0 * M_PI))) / (2.0 * std::log(theta)); };
            double low = std::max(std::floor(corr(b_fast)), 0.0);
            double high = std::min(std::ceil(corr(b_slow)), double(rope_dim - 1));
            if (low == high) high += 0.001;
            for (int i = 0; i < half_r; ++i) {
                double ramp = 1.0 - std::min(1.0, std::max(0.0, (double(i) - low) / (high - low)));
                inv_freq[i] = (inv_freq[i] / factor) * (1.0 - ramp) + inv_freq[i] * ramp;
            }
            mscale = rp[@"attention_factor"] ? [rp[@"attention_factor"] doubleValue] : (0.1 * std::log(factor) + 1.0);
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
        uint64_t fn_off_sm  = q4 ? 0 : load_small_f16(pfx + "model.norm.weight");   // Qwen4: mixer menggantikan norm akhir

        // Zero-copy slice binding with automatic alignment guard (8-byte for weight, 2-byte for scales/biases)
        int misaligned_copies = 0, zero_copy_binds = 0;
        auto bind_zero_copy = [&](const RawRef& r, size_t req_align) -> BufSlice {
            const MappedFile& mfz = mapped_files[r.shard];
            if (!mfz.segs.empty()) {   // Qwen4: segmen yang memuat tensor ini (alamat segmen selaras halaman)
                for (const auto& sg : mfz.segs)
                    if (r.off >= sg.off && r.off + r.len <= sg.off + sg.len) {
                        if ((r.off % req_align) == 0) { ++zero_copy_binds; return {sg.buf, r.off - sg.off}; }
                        break;
                    }
            } else if ((r.off % req_align) == 0) {
                ++zero_copy_binds;
                return {mapped_files[r.shard].mtl_buf, r.off};
            }
            misaligned_copies++;
            id<MTLBuffer> fb = [dev newBufferWithBytes:(const uint8_t*)mapped_files[r.shard].mapped + r.off
                                                length:r.len options:MTLResourceStorageModeShared];
            fallback_bufs.push_back(fb);
            return {fb, 0};
        };

        bool dtype_detected = false;
        // KISI matrices: BF16 → dense QTensor (bits 17, zero copy); Q8_0 → exact repack to MLX affine 8-bit, group 32:
        // q·s = s·(u − 128) with u = q + 128, scale s, bias −128·s (a power-of-two scaling of s, exact in f16).
        auto qt_from_kisi = [&](const std::string& st_pfx, int K_expect, bool is_switch) -> QTensor {
            RawRef r = find_tensor(st_pfx + ".weight");
            const size_t nd = is_switch ? 3 : 2;      // expert MoE: [E, N, K] (QPACK saja)
            if (r.shape.size() != nd || int(r.shape.back()) != K_expect || (is_switch && r.dtype != "QPACK")) {
                fprintf(stderr, "✗ KISI %s: bentuk [%sN, %d]%s diharapkan\n", st_pfx.c_str(), is_switch ? "E, " : "", K_expect,
                        is_switch ? " QPACK" : ""); exit(1);
            }
            const int N = int(r.shape[nd - 2]);
            QTensor q{};
            q.N = N; q.K = K_expect;
            if (r.dtype == "BF16") {
                if (K_expect % 4) { fprintf(stderr, "✗ KISI %s: K harus kelipatan 4\n", st_pfx.c_str()); exit(1); }
                BufSlice sw = bind_zero_copy(r, 8);
                q.w_buf = sw.buf; q.w = sw.off; q.s_buf = sw.buf; q.b_buf = sw.buf;
                // Qwen4: the only BF16 matrix is the MoE router, which the safetensors path runs as bits 16 (its own
                // kernel). Same here, so a .kisi4 computes exactly what its MLX folder computes.
                q.bits = q4 ? 16 : 17; q.gs = 0; q.gs_shift = 31;
                return q;
            }
            if (r.dtype == "Q8_0") {
                const uint8_t* src = (const uint8_t*)mapped_files[r.shard].mapped + r.off;
                const size_t nb = size_t(N) * size_t(K_expect) / 32;
                id<MTLBuffer> wb = [dev newBufferWithLength:nb * 32 options:MTLResourceStorageModeShared];
                id<MTLBuffer> sb = [dev newBufferWithLength:nb * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bb = [dev newBufferWithLength:nb * 2 options:MTLResourceStorageModeShared];
                if (!wb || !sb || !bb) { fprintf(stderr, "✗ KISI %s: buffer Q8 gagal dialokasikan\n", st_pfx.c_str()); exit(1); }
                uint8_t* W = (uint8_t*)[wb contents];
                uint16_t* S = (uint16_t*)[sb contents];
                uint16_t* B = (uint16_t*)[bb contents];
                for (size_t g = 0; g < nb; ++g) {
                    const uint8_t* blk = src + 34 * g;
                    uint16_t sh; memcpy(&sh, blk, 2);
                    const float sf = f16_bits_to_f32(sh);
                    S[g] = scales_bf16 ? f32_to_bf16_bits(sf) : sh;           // bf16 hanya bila berkas juga memuat QPACK bf16
                    B[g] = scales_bf16 ? f32_to_bf16_bits(-128.0f * sf) : f32_to_f16_bits(-128.0f * sf);
                    for (int j = 0; j < 32; ++j) W[32 * g + j] = uint8_t(int(int8_t(blk[2 + j])) + 128);
                }
                fallback_bufs.push_back(wb); fallback_bufs.push_back(sb); fallback_bufs.push_back(bb);
                q.w_buf = wb; q.s_buf = sb; q.b_buf = bb;
                q.bits = 8; q.gs = 32; q.gs_shift = 5;
                check_qtensor(st_pfx.c_str(), 8, 32, K_expect, N);
                return q;
            }
            if (r.dtype == "QPACK") {
                // QPACK = bitstream MLX affine (spek 5.6): byte bobot identik dengan safetensors MLX → kernel yang sama, tanpa salin.
                const kisi::Tensor* t = kf->find(hf2kisi(st_pfx + ".weight"));
                const int bits = int(t->qbits), gs = int(t->qgroup);
                if ((bits != 2 && bits != 3 && bits != 4 && bits != 8) || (gs != 32 && gs != 64)) {
                    fprintf(stderr, "✗ KISI valid, tetapi %s QPACK %d-bit grup %d belum didukung engine Bihaba (didukung: 2/3/4/8-bit, grup 32/64)\n",
                            st_pfx.c_str(), bits, gs);
                    exit(1);
                }
                check_qtensor(st_pfx.c_str(), bits, gs, K_expect, N);
                BufSlice sw = bind_zero_copy(r, 4);
                const uint32_t want = scales_bf16 ? kisi::BF16 : kisi::F16;
                auto companion = [&](const kisi::Tensor& c) -> BufSlice {
                    RawRef rc{0, c.offset, c.bytes, kisi::dtype_name(c.dtype), {}};
                    for (uint32_t i = 0; i < c.ndim; ++i) rc.shape.push_back(int64_t(c.shape[i]));
                    if (c.dtype == want) return bind_zero_copy(rc, 2);
                    std::vector<float> v;
                    kf->values(c, v);
                    id<MTLBuffer> cb = [dev newBufferWithLength:v.size() * 2 options:MTLResourceStorageModeShared];
                    if (!cb) { fprintf(stderr, "✗ KISI %s: buffer scale gagal dialokasikan\n", st_pfx.c_str()); exit(1); }
                    uint16_t* o = (uint16_t*)[cb contents];
                    for (size_t i = 0; i < v.size(); ++i) o[i] = scales_bf16 ? f32_to_bf16_bits(v[i]) : f32_to_f16_bits(v[i]);
                    fallback_bufs.push_back(cb);
                    return {cb, 0};
                };
                const auto& tl = kf->tensors_list();
                BufSlice ss = companion(tl[t->scales]), sb = companion(tl[t->biases]);
                q.w_buf = sw.buf; q.w = sw.off; q.s_buf = ss.buf; q.s = ss.off; q.b_buf = sb.buf; q.b = sb.off;
                q.bits = bits; q.gs = gs; q.gs_shift = gs == 32 ? 5 : 6;
                if (is_switch) {                       // sama dengan jalur safetensors: langkah antar-expert dalam word / grup
                    q.stride_w = uint64_t(N) * uint64_t(K_expect * bits / 32);
                    q.stride_s = uint64_t(N) * uint64_t(K_expect / gs);
                }
                return q;
            }
            fprintf(stderr, "✗ KISI %s: dtype %s belum didukung untuk matriks (didukung: BF16, Q8_0, QPACK)\n", st_pfx.c_str(), r.dtype.c_str());
            exit(1);
        };
        auto qt_from_st = [&](const std::string& st_pfx, int K_expect, bool is_switch = false) -> QTensor {
            if (kisi_mode) return qt_from_kisi(st_pfx, K_expect, is_switch);
            if (!is_switch && !has_key(st_pfx + ".scales")) {   // Qwen4: router MoE BF16 tidak dikuantisasi
                RawRef rd = find_tensor(st_pfx + ".weight");
                if (rd.dtype != "BF16" || rd.shape.size() != 2 || int(rd.shape[1]) != K_expect || (K_expect % 4)) {
                    fprintf(stderr, "Tensor padat %s harus BF16 [N, %d]\n", st_pfx.c_str(), K_expect); exit(1);
                }
                BufSlice sd = bind_zero_copy(rd, 8);
                QTensor q{};
                q.w_buf = sd.buf; q.w = sd.off; q.s_buf = sd.buf; q.b_buf = sd.buf;
                q.bits = 16; q.gs = 0; q.gs_shift = 31; q.N = int(rd.shape[0]); q.K = K_expect;
                return q;
            }
            RawRef rw = find_tensor(st_pfx + ".weight");
            RawRef rs = find_tensor(st_pfx + ".scales");
            RawRef rb = find_tensor(st_pfx + ".biases");
            if (!dtype_detected) {
                scales_bf16 = (rs.dtype == "BF16");
                dtype_detected = true;
            }
            int kw = int(rw.shape.back());
            int kg = int(rs.shape.back());
            int N  = int(rw.shape[rw.shape.size() - 2]);
            int gs = (kg > 0) ? K_expect / kg : 0;
            int bits = (kw * 32) / K_expect;
            check_qtensor(st_pfx.c_str(), bits, (kg > 0 && K_expect % kg == 0) ? gs : 0, K_expect, N);
            if (bits != 2 && bits != 3 && bits != 4 && bits != 8) {
                fprintf(stderr, "Unsupported bits=%d for %s\n", bits, st_pfx.c_str()); exit(1);
            }
            BufSlice sw = bind_zero_copy(rw, 4);
            BufSlice ss = bind_zero_copy(rs, 2);
            BufSlice sb = bind_zero_copy(rb, 2);
            QTensor q{};
            q.w_buf = sw.buf; q.w = sw.off;
            q.s_buf = ss.buf; q.s = ss.off;
            q.b_buf = sb.buf; q.b = sb.off;
            q.bits = bits; q.gs = gs; q.gs_shift = (gs == 32) ? 5 : 6;
            q.N = N; q.K = K_expect;
            if (is_switch) {
                q.stride_w = uint64_t(N) * uint64_t(kw);
                q.stride_s = uint64_t(N) * uint64_t(kg);
            }
            return q;
        };

        // Qwen4: salin W_down [N, hc·dim] (4-bit) menjadi hc matriks [N, dim] (kolom aliran s) → prefill split-K.
        // Tanpa split (bit selain 4, grup bukan 64, K tak terbagi) out[0].N = 0 → jalur satu GEMM.
        auto split_down = [&](const QTensor& q, QTensor* out, BufSlice* inj) {
            for (int s_ = 0; s_ < 8; ++s_) out[s_] = QTensor{};
            if (q.bits != 4 || q.gs != 64 || q.K % (hc_count * 64) || q.N < hc_lowrank || hc_lowrank % 64) return;
            const int Kp = q.K / hc_count, kw = q.K / 8, kwp = Kp / 8, kg = q.K / 64, kgp = Kp / 64;
            const uint32_t* W = (const uint32_t*)((const uint8_t*)[q.w_buf contents] + q.w);
            const uint16_t* S = (const uint16_t*)((const uint8_t*)[q.s_buf contents] + q.s);
            const uint16_t* B = (const uint16_t*)((const uint8_t*)[q.b_buf contents] + q.b);
            const size_t wb = size_t(q.N) * size_t(kwp) * 4, sb = size_t(q.N) * size_t(kgp) * 2;
            const size_t so = (wb + 255) & ~size_t(255), bo = so + ((sb + 255) & ~size_t(255));
            for (int s_ = 0; s_ < hc_count; ++s_) {
                id<MTLBuffer> buf = [dev newBufferWithLength:bo + sb options:MTLResourceStorageModeShared];
                uint8_t* c = (uint8_t*)[buf contents];
                for (int r = 0; r < q.N; ++r) {
                    memcpy(c + size_t(r) * kwp * 4, W + size_t(r) * kw + size_t(s_) * kwp, size_t(kwp) * 4);
                    memcpy(c + so + size_t(r) * kgp * 2, S + size_t(r) * kg + size_t(s_) * kgp, size_t(kgp) * 2);
                    memcpy(c + bo + size_t(r) * kgp * 2, B + size_t(r) * kg + size_t(s_) * kgp, size_t(kgp) * 2);
                }
                fallback_bufs.push_back(buf);
                QTensor t = q;
                t.w_buf = t.s_buf = t.b_buf = buf; t.w = 0; t.s = so; t.b = bo; t.K = Kp;
                t.N = hc_lowrank;   // baris inject (≥ lowrank) lewat q4_hc_inj
                out[s_] = t;
            }
            if (q.N > hc_lowrank && inj) {   // baris inject → half padat [q.N − lowrank][K]
                const int ni = q.N - hc_lowrank;
                id<MTLBuffer> ib = [dev newBufferWithLength:size_t(ni) * size_t(q.K) * 2 options:MTLResourceStorageModeShared];
                uint16_t* o = (uint16_t*)[ib contents];
                for (int r = 0; r < ni; ++r) {
                    const int rr = hc_lowrank + r;
                    for (int k = 0; k < q.K; ++k) {
                        const uint32_t qv = (W[size_t(rr) * kw + (k >> 3)] >> (4 * (k & 7))) & 15u;
                        const uint16_t sr = S[size_t(rr) * kg + (k >> 6)], br = B[size_t(rr) * kg + (k >> 6)];
                        const float sc = scales_bf16 ? bf16_to_f32(sr) : f16_bits_to_f32(sr);
                        const float bi = scales_bf16 ? bf16_to_f32(br) : f16_bits_to_f32(br);
                        o[size_t(r) * q.K + k] = f32_to_f16_bits(bf16_to_f32(f32_to_bf16_bits(fmaf(float(qv), sc, bi))));
                    }
                }
                fallback_bufs.push_back(ib);
                *inj = BufSlice{ib, 0};
            }
        };

        embed = qt_from_st(pfx + "model.embed_tokens", dim);
        lm_head = has_key(pfx + "lm_head.weight") ? qt_from_st(pfx + "lm_head", dim) : embed;

        int val_lin = lin_vh * lin_vhd;
        int q_full  = n_heads * head_dim;

        // Track small-buffer offsets and patch `buf` pointer once small_buf is created
        struct SmallRef { BufSlice* dst; uint64_t off; };
        std::vector<SmallRef> small_refs;
        small_refs.push_back({&cos_s, cos_off_sm});
        small_refs.push_back({&sin_s, sin_off_sm});
        if (!q4) small_refs.push_back({&fnorm_s, fn_off_sm});

        layers.resize(n_layers);
        for (int i = 0; i < n_layers; ++i) {
            std::string sp = pfx + "model.layers." + std::to_string(i);
            auto& L = layers[i];
            L.type = ltypes[i];
            if (q4) {
                const int hcd = hc_count * dim;
                small_refs.push_back({&L.hca_norm, load_small_f16(sp + ".attn_hyper_connection.hc_norm.weight")});
                small_refs.push_back({&L.hcm_norm, load_small_f16(sp + ".mlp_hyper_connection.hc_norm.weight")});
                L.hca_down = qt_from_st(sp + ".attn_hyper_connection.input_mix_weight_down", hcd);
                L.hca_up   = qt_from_st(sp + ".attn_hyper_connection.input_mix_weight_up",   hc_lowrank);
                L.hcm_down = qt_from_st(sp + ".mlp_hyper_connection.input_mix_weight_down",  hcd);
                L.hcm_up   = qt_from_st(sp + ".mlp_hyper_connection.input_mix_weight_up",    hc_lowrank);
                split_down(L.hca_down, L.hca_dn4, &L.hca_inj); split_down(L.hcm_down, L.hcm_dn4, &L.hcm_inj);
                if (L.hca_down.N != hc_lowrank + hc_count || L.hcm_down.N != hc_lowrank + hc_count || L.hca_up.N != hcd) {
                    fprintf(stderr, "✗ Qwen4 layer %d: input_mix_weight_down harus %d baris (lowrank + inject)\n", i, hc_lowrank + hc_count);
                    exit(1);
                }
                if (i == ple_layer) {
                    const std::string pp = sp + ".ple";
                    ple_key = qt_from_st(pp + ".key_proj", ple_dim);
                    ple_val = qt_from_st(pp + ".value_proj", ple_dim);
                    small_refs.push_back({&ple_nk, load_small_f16(pp + ".norm_key.weight")});
                    small_refs.push_back({&ple_nq, load_small_f16(pp + ".norm_query.weight")});
                    small_refs.push_back({&ple_nc, load_small_f16(pp + ".norm_conv.weight")});
                    small_refs.push_back({&ple_cw, load_small_f16(pp + ".conv1d.weight")});
                    const int nh = (ng_n - 1) * ng_hp;
                    for (int hh = 0; hh < nh; ++hh) {
                        const std::string tp = pp + ".ple_embedding.ngram_embedding." + std::to_string(hh);
                        RawRef rw = find_tensor(tp + ".weight"), rs = find_tensor(tp + ".scales"), rb = find_tensor(tp + ".biases");
                        int packed_cols = int(rw.shape[1]);
                        if (kisi_mode && rw.dtype == "QPACK") {
                            const kisi::Tensor* kt = kf->find(hf2kisi(tp + ".weight"));
                            packed_cols = (kt && kt->qbits == 4 && kt->qgroup == 64) ? int(rw.shape[1]) * 4 / 32 : -1;
                        }
                        if (packed_cols * 32 / ng_hd != 4 || int(rs.shape[1]) * 64 != ng_hd) {
                            fprintf(stderr, "✗ Qwen4: tabel n-gram %d harus 4-bit grup 64 (dim %d)\n", hh, ng_hd); exit(1);
                        }
                        NgTab t;
                        t.w = (const uint32_t*)((const uint8_t*)mapped_files[rw.shard].mapped + rw.off);
                        t.s = (const uint16_t*)((const uint8_t*)mapped_files[rs.shard].mapped + rs.off);
                        t.b = (const uint16_t*)((const uint8_t*)mapped_files[rb.shard].mapped + rb.off);
                        t.sbf = rs.dtype == "BF16"; t.bbf = rb.dtype == "BF16"; t.rows = uint64_t(rw.shape[0]);
                        ng_tabs.push_back(t);
                    }
                }
            } else {
            small_refs.push_back({&L.in_norm,   load_small_f16(sp + ".input_layernorm.weight")});
            small_refs.push_back({&L.post_norm, load_small_f16(sp + ".post_attention_layernorm.weight")});
            }
            if (L.type == 0) {
                std::string la = sp + ".linear_attn";
                L.in_qkv = qt_from_st(la + ".in_proj_qkv", dim);
                L.in_z   = qt_from_st(la + ".in_proj_z",   dim);
                L.in_a   = qt_from_st(la + ".in_proj_a",   dim);
                L.in_b   = qt_from_st(la + ".in_proj_b",   dim);
                L.out_p  = qt_from_st(la + ".out_proj",    val_lin);
                small_refs.push_back({&L.conv_w,  load_small_f16(la + ".conv1d.weight")});
                small_refs.push_back({&L.A_log,   load_small_f32(la + ".A_log")});
                small_refs.push_back({&L.dt_bias, load_small_f32(la + ".dt_bias")});
                small_refs.push_back({&L.dn_norm, load_small_f16(la + ".norm.weight")});
            } else {
                std::string sa = sp + ".self_attn";
                L.q = qt_from_st(sa + ".q_proj", dim);
                L.k = qt_from_st(sa + ".k_proj", dim);
                L.v = qt_from_st(sa + ".v_proj", dim);
                L.o = qt_from_st(sa + ".o_proj", q_full);
                small_refs.push_back({&L.q_norm, load_small_f16(sa + ".q_norm.weight")});
                small_refs.push_back({&L.k_norm, load_small_f16(sa + ".k_norm.weight")});
                if (q4 && qsa) {
                    L.idx_qk = qt_from_st(sa + ".indexer.index_qk_proj", dim);
                    small_refs.push_back({&L.idx_qn, load_small_f16(sa + ".indexer.q_layernorm.weight")});
                    small_refs.push_back({&L.idx_kn, load_small_f16(sa + ".indexer.k_layernorm.weight")});
                    if (L.idx_qk.N != (qsa_nh + 1) * qsa_hd) { fprintf(stderr, "✗ Qwen4 layer %d: index_qk_proj harus %d baris\n", i, (qsa_nh + 1) * qsa_hd); exit(1); }
                }
            }
            std::string mp = sp + ".mlp";
            if (is_moe) {
                L.router  = qt_from_st(mp + ".gate", dim);
                L.sh_gate = qt_from_st(mp + ".shared_expert_gate", dim);
                L.sh_gp   = qt_from_st(mp + ".shared_expert.gate_proj", dim);
                L.sh_up   = qt_from_st(mp + ".shared_expert.up_proj",   dim);
                L.sh_dp   = qt_from_st(mp + ".shared_expert.down_proj", shared_inter);
                L.moe_gp  = qt_from_st(mp + ".switch_mlp.gate_proj", dim, true);
                L.moe_up  = qt_from_st(mp + ".switch_mlp.up_proj",   dim, true);
                L.moe_dp  = qt_from_st(mp + ".switch_mlp.down_proj", moe_inter, true);
            } else {
                L.gate = qt_from_st(mp + ".gate_proj", dim);
                L.up   = qt_from_st(mp + ".up_proj",   dim);
                L.down = qt_from_st(mp + ".down_proj", dense_inter);
            }
        }

        if (q4) {   // mixer akhir (tanpa injeksi)
            small_refs.push_back({&hcx_norm, load_small_f16(pfx + "model.hyper_connection_mixer.hc_norm.weight")});
            hcx_down = qt_from_st(pfx + "model.hyper_connection_mixer.input_mix_weight_down", hc_count * dim);
            hcx_up   = qt_from_st(pfx + "model.hyper_connection_mixer.input_mix_weight_up",   hc_lowrank);
            split_down(hcx_down, hcx_dn4, &hcx_inj);
        }
        id<MTLBuffer> small_buf = [dev newBufferWithBytes:small_blob.data() length:small_blob.size() options:MTLResourceStorageModeShared];
        fallback_bufs.push_back(small_buf);
        for (auto& sr : small_refs) { sr.dst->buf = small_buf; sr.dst->off = sr.off; }

        // Satu baris yang bisa dibandingkan antar format: berapa tensor dipakai langsung dari peta berkas, berapa disalin.
        fprintf(stderr, "▸ muat: %d tensor langsung dari berkas (tanpa salinan), %d disalin untuk perataan\n",
                zero_copy_binds, misaligned_copies);
        if (misaligned_copies > 0) {
            fprintf(stderr, "  [note] %d tensors copied for alignment (shard data_off%%4: ", misaligned_copies);
            for (size_t si = 0; si < mapped_files.size(); ++si) {
                fprintf(stderr, "s%zu=%llu%s", si, (unsigned long long)(mapped_files[si].data_off % 4),
                        (si + 1 < mapped_files.size()) ? "," : "");
            }
            fprintf(stderr, ")\n");
            fprintf(stderr, "  [note] salinan = load lebih lama & RAM ganda; sekali jalankan: python3 scripts/align_safetensors.py %s\n",
                    dir_path.c_str());
        }
        return true;
    }

    bool load(const std::string& path, int override_topk = 0, bool force_willneed = false, int req_max_seq = 4096) {
        auto t0 = std::chrono::high_resolution_clock::now();
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];

        struct stat st{};
        if (stat(path.c_str(), &st) != 0) { perror(("stat " + path).c_str()); return false; }

        const bool is_kisi = !S_ISDIR(st.st_mode) && path.size() > 6 && path.compare(path.size() - 6, 6, ".kisi4") == 0;
        if (!S_ISDIR(st.st_mode) && !is_kisi) { fprintf(stderr, "Model harus berupa folder (config.json + *.safetensors) atau berkas .kisi4: %s\n", path.c_str()); return false; }
        bool ok = load_safetensors_dir(path, override_topk, force_willneed, req_max_seq);
        if (!ok) return false;

        qkv_lin_dim = 2 * lin_kh * lin_khd + lin_vh * lin_vhd;
        val_lin_dim = lin_vh * lin_vhd;
        q_full_dim  = n_heads * head_dim;
        kv_full_dim = n_kv_heads * head_dim;
        if (!validate_arch()) return false;
        model_fp = fnv1a(model_fp, &top_k, sizeof(top_k));   // MoE top-k mengubah state → bagian dari sidik jari

        auto try_read = [](const std::string& p) -> NSString* {
            if (p.empty()) return nil;
            return [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:p.c_str()] encoding:NSUTF8StringEncoding error:nil];
        };
        NSString* shaderSrc = nil;
        if (const char* env_dir = getenv("BIHABA_SHADER_DIR")) {
            shaderSrc = try_read(std::string(env_dir) + "/kernels.metal");
            if (!shaderSrc) shaderSrc = try_read(std::string(env_dir) + "/bihaba_kernels.metal");
        }
        if (!shaderSrc) {
            char exe_buf[4096]; uint32_t exe_sz = sizeof(exe_buf);
            if (_NSGetExecutablePath(exe_buf, &exe_sz) == 0) {
                char real_buf[4096];
                const char* resolved = realpath(exe_buf, real_buf) ? real_buf : exe_buf;
                std::string exe_dir = dirname(const_cast<char*>(resolved));
                shaderSrc = try_read(exe_dir + "/bihaba_kernels.metal");
                if (!shaderSrc) shaderSrc = try_read(exe_dir + "/../engines/bihaba/kernels.metal");
                if (!shaderSrc) shaderSrc = try_read(exe_dir + "/../share/bihaba-serve/bihaba_kernels.metal");
            }
        }
        if (!shaderSrc) shaderSrc = try_read("engines/bihaba/kernels.metal");
        if (!shaderSrc) shaderSrc = try_read("kernels.metal");
        if (!shaderSrc) {
            fprintf(stderr, "Cannot locate qwen35 kernels.metal (set BIHABA_SHADER_DIR or run via bihaba-serve)\n");
            return false;
        }

        NSError* serr = nil;
        MTLCompileOptions* opts = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) { opts.mathMode = MTLMathModeFast; }
        id<MTLLibrary> lib = [dev newLibraryWithSource:shaderSrc options:opts error:&serr];
        if (!lib) { fprintf(stderr, "Shader compile error:\n%s\n", [[serr localizedDescription] UTF8String]); return false; }
        lib_keep = lib;   // B3: --qmv-bench membuat PSO varian uji sesudah load

        const bool bf = scales_bf16;
        g_dn_sig = dn_gate_sig;
        pso_embed         = make_pso(dev, lib, "embed_lookup_q",          false, bf);
        pso_kisi_dmv      = make_pso(dev, lib, "kisi_dmv_bf16_h",         false, bf);
        pso_kisi_dmm      = make_pso(dev, lib, "kisi_dmm_bf16_h",         false, bf);
        pso_kisi_embed    = make_pso(dev, lib, "kisi_embed_bf16",         false, bf);
        pso_kisi_silu     = make_pso(dev, lib, "kisi_silu_mul",           false, bf);
        pso_rms           = make_pso(dev, lib, "rms_norm",                false, bf);
        pso_null          = make_pso(dev, lib, "null_kernel",             false, bf);
        pso_rep           = make_pso(dev, lib, "apply_rep_penalty_rows",  false, bf);
        pso_qmm4_mmaP     = make_pso(dev, lib, "qmm_4b_mmaP",             false, bf);
        pso_qmm4_mmaP_add = make_pso(dev, lib, "qmm_4b_mmaP",             true,  bf);
        pso_qmm2_mmaP     = make_pso(dev, lib, "qmm_2b_mmaP",             false, bf);
        pso_qmm2_mmaP_add = make_pso(dev, lib, "qmm_2b_mmaP",             true,  bf);
        pso_sw4_mmaP      = make_pso(dev, lib, "dense_swiglu_4b_mmaP",    false, bf);
        pso_sw2_mmaP      = make_pso(dev, lib, "dense_swiglu_2b_mmaP",    false, bf);
        pso_dn_in4_mmaP   = make_pso(dev, lib, "deltanet_in_proj_4b_mmaP",false, bf);
        pso_full_qkv4_mmaP= make_pso(dev, lib, "q35_qkv_proj_4b_mmaP",    false, bf);
        pso_conv1d_prefill= make_pso(dev, lib, "deltanet_conv1d_silu_prefill", false, bf);
        pso_dn_prefill    = make_pso(dev, lib, "deltanet_recurrent_prefill",   false, bf);
        pso_dn_pf_prep    = make_pso(dev, lib, "deltanet_pf_prep", false, bf);
        pso_dn_pf_scan    = make_pso(dev, lib, "deltanet_pf_scan", false, bf);
        pso_dn_pf_gate    = make_pso(dev, lib, "deltanet_pf_gate", false, bf);
        if (const char* dv = getenv("BIHABA_DN_SCAN")) dn_scan = atoi(dv) != 0;
        pso_argmax        = make_pso(dev, lib, "argmax_full",             false, bf);
        pso_am1           = make_pso(dev, lib, "argmax_p1",               false, bf);
        pso_am2           = make_pso(dev, lib, "argmax_p2",               false, bf);
        if (const char* av = getenv("BIHABA_ARGMAX2")) argmax2 = atoi(av) != 0;
        pso_tk1           = make_pso(dev, lib, "topk64_p1",               false, bf);
        pso_tk2           = make_pso(dev, lib, "topk64_p2",               false, bf);
        if (const char* tv = getenv("BIHABA_TOPK2")) topk2 = atoi(tv) != 0;
        pso_bw            = make_pso(dev, lib, "bw_probe",                false, bf);
        pso_attn_split    = make_pso(dev, lib, "attn_split_256",          false, bf);
        pso_attn_split_g  = make_pso(dev, lib, "attn_split_g2_256",       false, bf);
        if (const char* sg = getenv("BIHABA_SPLIT_G")) split_g = atoi(sg) != 0;
        if (!pso_attn_split_g || n_kv_heads <= 0 || (n_heads / n_kv_heads) % 2 != 0) split_g = false;
        pso_attn_merge    = make_pso(dev, lib, "attn_merge_256_gated",    false, bf);
        if (const char* cv = getenv("BIHABA_CKPT_MB")) ckpt_budget = size_t(std::max(0, atoi(cv))) << 20;
        if (const char* kv = getenv("BIHABA_SPLITK")) splitk_min = std::max(0, atoi(kv));
        if (const char* vv = getenv("BIHABA_QMV_VAR")) qmv_var = std::max(0, std::min(1, atoi(vv)));
        w16_fused = !is_moe;   // 1.7.2.dev4: MoE tidak untung (decode 101→100) dan jawabannya bergeser → kelas MoE tetap kernel lama
        if (const char* fv = getenv("BIHABA_W16_FUSED")) w16_fused = atoi(fv) != 0;
        if (const char* sv = getenv("BIHABA_SPIN_WAIT")) spin_wait = atoi(sv) != 0;
        if (const char* pv = getenv("BIHABA_PIPE")) pipe = atoi(pv) != 0;   // 1.8.6.dev2: bawaan nyala, 0 = mati
        if (const char* mm = getenv("BIHABA_MMA_MIN_M4")) { const int v = atoi(mm); if (v >= 2 && v <= 8) g_mma_min_m4 = v; }   // uji ambang MMA, bawaan 4
        if (const char* gv = getenv("BIHABA_MOE_GROUP")) moe_group = std::max(0, std::min(2, atoi(gv)));
        if (const char* sv = getenv("BIHABA_SW1")) use_sw1 = atoi(sv) != 0;
        attn_split_min = 2048;   // 1.8.2.dev17: juga MoE (cek chat §33.10: jawaban setara, decode ±5k +20%)
        if (const char* av = getenv("BIHABA_ATTN_SPLIT")) { const int v = atoi(av); attn_split_min = v <= 0 ? (1 << 30) : v; }
        pso_topk64        = make_pso(dev, lib, "topk_logits_64",          false, bf);
        pso_dn_in4        = make_pso(dev, lib, "deltanet_in_proj_4b",     false, bf);
        pso_dn_in4_m1     = make_pso(dev, lib, "deltanet_in_proj_4b_m1",  false, bf);
        pso_dn_in4_m1w    = make_pso(dev, lib, "deltanet_in_proj_4b_m1w", false, bf);
        pso_dn_in4_mma8   = make_pso(dev, lib, "deltanet_in_proj_4b_mma8",false, bf);
        pso_full_qkv4     = make_pso(dev, lib, "q35_qkv_proj_4b",         false, bf);
        pso_full_qkv4_m1  = make_pso(dev, lib, "q35_qkv_proj_4b_m1",      false, bf);
        pso_full_qkv4_m1w = make_pso(dev, lib, "q35_qkv_proj_4b_m1w",     false, bf);
        pso_full_qkv4_mma8= make_pso(dev, lib, "q35_qkv_proj_4b_mma8",    false, bf);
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
        pso_mm64[0] = make_pso(dev, lib, "qmm_4b_gemm64", false, bf);
        pso_mm64[1] = make_pso(dev, lib, "qmm_4b_gemm64", true,  bf);
        pso_swm64   = make_pso(dev, lib, "dense_swiglu_4b_gemm64", false, bf);
        if (const char* gv = getenv("BIHABA_GEMM64")) gemm64 = atoi(gv) != 0;
        pso_conv1d_m1     = make_pso(dev, lib, "deltanet_conv1d_silu_m1", false, bf);
        pso_conv1d_spec   = make_pso(dev, lib, "deltanet_conv1d_silu_spec",false,bf);
        pso_dn_m1         = make_pso(dev, lib, "deltanet_recurrent_m1",   false, bf);
        if (pipe && !q4) {
            pso_conv1d_m1_pp = make_pso(dev, lib, "deltanet_conv1d_silu_m1_pp", false, bf);
            pso_dn_m1_pp     = make_pso(dev, lib, "deltanet_recurrent_m1_pp",   false, bf);
        }
        pso_dn_spec       = make_pso(dev, lib, "deltanet_recurrent_spec", false, bf);
        pso_commit_conv   = make_pso(dev, lib, "deltanet_commit_conv1d",  false, bf);
        pso_commit_dn     = make_pso(dev, lib, "deltanet_commit_state",   false, bf);
        pso_qk_rope       = make_pso(dev, lib, "q35_qknorm_rope_kv",      false, bf);
        pso_vis_inject    = make_pso(dev, lib, "vis_inject_rows",         false, bf);
        pso_gqa256        = make_pso(dev, lib, "gqa_attention_256_gated", false, bf);
        pso_pf_flash      = make_pso(dev, lib, "attn_pf_flash256",        false, bf);
        pso_pf_flash_pre  = make_pso(dev, lib, "attn_pf_flash256_pf",     false, bf);
        pf_pre = pso_pf_flash_pre != nil;
        pso_pf_q4         = make_pso(dev, lib, "attn_pf_flash256_q4",     false, bf);
        pf_q4 = pso_pf_q4 != nil;
        if (const char* q4 = getenv("BIHABA_PF_Q4")) pf_q4 = atoi(q4) != 0 && pso_pf_q4;
        pso_pf_w          = make_pso(dev, lib, "attn_pf_flash256_w",      false, bf);
        pso_pf_w_pre      = make_pso(dev, lib, "attn_pf_flash256_w_pf",   false, bf);
        if (pso_pf_w && [pso_pf_w maxTotalThreadsPerThreadgroup] < 512) pso_pf_w = nil;   // register terlalu banyak
        if (pso_pf_w_pre && [pso_pf_w_pre maxTotalThreadsPerThreadgroup] < 512) pso_pf_w_pre = nil;
        pf_w = pso_pf_w != nil;
        if (const char* pw = getenv("BIHABA_PF_W")) pf_w = atoi(pw) != 0 && pso_pf_w;
        if (const char* pp = getenv("BIHABA_PF_PRE")) pf_pre = atoi(pp) != 0 && pso_pf_flash_pre;
        pf_flash = pso_pf_flash != nil;
        if (const char* pf = getenv("BIHABA_PF_FLASH")) pf_flash = atoi(pf) != 0 && pso_pf_flash;
        if (const char* pm = getenv("BIHABA_PF_FLASH_MIN")) pf_min = std::max(0, atoi(pm));
        pso_router_sh4    = make_pso(dev, lib, "moe_router_shgate_4b",    false, bf);
        pso_router_sh8    = make_pso(dev, lib, "moe_router_shgate_8b",    false, bf);
        pso_topk          = make_pso(dev, lib, "moe_topk_and_shgate",     false, bf);
        pso_combine       = make_pso(dev, lib, "moe_combine_res",         false, bf);

        const int bvals[4] = {2, 3, 4, 8};
        const char* qmv1_n[4] = {"qmv_2b",   "qmv_3b",   "qmv_4b",   "qmv_8b"};
        const char* qmvm_n[4] = {"qmv_2b_m", "qmv_3b_m", "qmv_4b_m", "qmv_8b_m"};
        const char* sw_n[4]   = {"dense_swiglu_2b", "dense_swiglu_3b", "dense_swiglu_4b", "dense_swiglu_8b"};
        for (int i = 0; i < 4; ++i) {
            int b = bvals[i];
            pso_qmv1[b]     = make_pso(dev, lib, qmv1_n[i], false, bf);
            pso_qmv1_add[b] = make_pso(dev, lib, qmv1_n[i], true,  bf);
            if (b == 4) { pso_qmv4sk = make_pso(dev, lib, "qmv_4b_sk", false, bf); pso_qmv4sk_add = make_pso(dev, lib, "qmv_4b_sk", true, bf);
                          pso_qmv_w16[1] = make_pso(dev, lib, "qmv_4b_w16r2", false, bf); pso_qmv_w16_add[1] = make_pso(dev, lib, "qmv_4b_w16r2", true, bf);
                          pso_sw1w = make_pso(dev, lib, "dense_swiglu_4b_m1w", false, bf);
                          for (int mm = 2; mm <= 3; ++mm) {
                              // dev8: saklar terpisah. BIHABA_W16M_QR = 4 (default) | 2 baris bobot qmv per simdgroup;
                              // BIHABA_W16M_SW = 0 (default, tanpa hoist x, R=1) | 1 (hoist R=1) | 2 (hoist R=2)
                              // dev9: qmv R=2 untuk N < w16m_r4_n, R=4 untuk N besar (lm_head); sweep dev8: Head R4 2.71 vs R2 2.87 ms,
                              // tensor lain R2 lebih cepat. BIHABA_W16M_QR=2|4 memaksa satu varian untuk semua.
                              int sw = 0;
                              if (const char* v = getenv("BIHABA_W16M_QR")) w16m_r4_n = atoi(v) == 2 ? (1 << 30) : 0;
                              if (const char* v = getenv("BIHABA_W16M_SW")) sw = std::max(0, std::min(2, atoi(v)));
                              const std::string q2 = "qmv_4b_w16m" + std::to_string(mm), q4 = q2 + "_r4",
                                                w = "dense_swiglu_4b_w16m" + std::to_string(mm) + (sw == 0 ? "_nx" : sw == 2 ? "_r2" : "");
                              w16m_swrows = sw == 2 ? 8 : 4;
                              pso_qmv_w16m[mm] = make_pso(dev, lib, q2.c_str(), false, bf); pso_qmv_w16m_add[mm] = make_pso(dev, lib, q2.c_str(), true, bf);
                              pso_qmv_w16m4[mm] = make_pso(dev, lib, q4.c_str(), false, bf); pso_qmv_w16m4_add[mm] = make_pso(dev, lib, q4.c_str(), true, bf);
                              pso_sw_w16m[mm] = make_pso(dev, lib, w.c_str(), false, bf);
                          }
                          // dev9: default dense. 1.8.5.dev7: juga MoE (M=2 saja; w16m3 tetap mati). Qwen4 X-Ray M=2:
                          // Head 2.13 → 1.52 ms; dengan w16m3, n3 31.1 → 42.2 ms (lebih buruk) → w16m3 tetap opsional.
                          w16m = true;
                          if (const char* wm = getenv("BIHABA_W16M")) w16m = atoi(wm) != 0;
                          if (const char* wd = getenv("BIHABA_W16M_DIAG")) w16m_diag = atoi(wd) != 0;
                          if (const char* w3 = getenv("BIHABA_W16M3")) w16m3 = atoi(w3) != 0; }
            pso_qmvm[b]     = make_pso(dev, lib, qmvm_n[i], false, bf);
            pso_qmvm_add[b] = make_pso(dev, lib, qmvm_n[i], true,  bf);
            pso_sw[b]       = make_pso(dev, lib, sw_n[i],   false, bf);
            pso_sw1[b]      = make_pso(dev, lib, (std::string(sw_n[i]) + "_m1").c_str(), false, bf);
        }
        pso_moe_group  = make_pso(dev, lib, "moe_group",         false, bf);
        pso_moe_sw_g4  = make_pso(dev, lib, "moe_swiglu_g4",     false, bf);
        pso_moe_dn_g4  = make_pso(dev, lib, "moe_down_g4",       false, bf);
        pso_moe_sw_t16 = make_pso(dev, lib, "moe_swiglu_t16",    false, bf);
        pso_moe_dn_t16 = make_pso(dev, lib, "moe_down_t16",      false, bf);
        pso_moe_sw_t32 = make_pso(dev, lib, "moe_swiglu_t32",    false, bf);
        pso_moe_dn_t32 = make_pso(dev, lib, "moe_down_t32",      false, bf);
        pso_moe_group32 = make_pso(dev, lib, "moe_group32",      false, bf);
        pso_grp_count   = make_pso(dev, lib, "moe_grp_count",    false, bf);
        pso_grp_scan    = make_pso(dev, lib, "moe_grp_scan",     false, bf);
        pso_grp_scatter = make_pso(dev, lib, "moe_grp_scatter",  false, bf);
        if (const char* v = getenv("BIHABA_MOE_GRP_PAR")) moe_grp_par = atoi(v) != 0;
        if (!pso_grp_count || !pso_grp_scan || !pso_grp_scatter) moe_grp_par = false;
        moe_t32 = pso_moe_sw_t32 && pso_moe_dn_t32 && pso_moe_group32;
        pso_moe_sw_n64 = make_pso(dev, lib, "moe_swiglu_t32n64", false, bf);
        pso_moe_dn_n64 = make_pso(dev, lib, "moe_down_t32n64",   false, bf);
        if (const char* v = getenv("BIHABA_MOE_SW")) moe_sw_var = atoi(v) == 1 ? 1 : 0;
        if (const char* v = getenv("BIHABA_MOE_DN")) moe_dn_var = atoi(v) == 1 ? 1 : 0;
        if (moe_sw_var == 1 && (!pso_moe_sw_n64 || pso_moe_sw_n64.maxTotalThreadsPerThreadgroup < 256)) moe_sw_var = 0;
        if (moe_dn_var == 1 && (!pso_moe_dn_n64 || pso_moe_dn_n64.maxTotalThreadsPerThreadgroup < 256)) moe_dn_var = 0;
        if (const char* t3 = getenv("BIHABA_MOE_T32")) moe_t32_force = atoi(t3) != 0 ? 1 : 0;
        if (const char* v = getenv("BIHABA_MOE_SMALL")) moe_small = std::max(0, std::min(16, atoi(v)));
        if (const char* ov = getenv("BIHABA_MOE_OVERLAP")) moe_overlap = atoi(ov) != 0;
        pso_moe_sw1[2] = make_pso(dev, lib, "moe_swiglu_2b",     false, bf);
        pso_moe_sw1[3] = make_pso(dev, lib, "moe_swiglu_3b",     false, bf);
        pso_moe_sw1[4] = make_pso(dev, lib, "moe_swiglu_4b",     false, bf);
        pso_moe_dn1[2] = make_pso(dev, lib, "moe_down_2d_2b",    false, bf);
        pso_moe_dn1[3] = make_pso(dev, lib, "moe_down_2d_3b",    false, bf);
        pso_moe_dn1[4] = make_pso(dev, lib, "moe_down_2d_4b",    false, bf);

        auto mkbuf = [&](size_t bytes) -> id<MTLBuffer> {
            return [dev newBufferWithLength:std::max<size_t>(bytes, 256) options:MTLResourceStorageModeShared];
        };
        b_tok       = mkbuf(MAX_P * sizeof(int32_t));
        if (q4) {
            pso_hc_in    = make_pso(dev, lib, "q4_hc_in",    false, bf);
            pso_hc_act   = make_pso(dev, lib, "q4_hc_act",   false, bf);
            pso_hc_mix   = make_pso(dev, lib, "q4_hc_mix",   false, bf);
            pso_ple_gate = make_pso(dev, lib, "q4_ple_gate", false, bf);
            pso_ple_conv = make_pso(dev, lib, "q4_ple_conv", false, bf);
            pso_ple_state= make_pso(dev, lib, "q4_ple_state",false, bf);
            pso_dmv_bf16 = make_pso(dev, lib, "q4_dmv_bf16", false, bf);
            pso_topk_f32 = make_pso(dev, lib, "q4_moe_topk_f32", false, bf);
            pso_hc_upmix = make_pso(dev, lib, "q4_hc_upmix", false, bf);
            pso_dmm_bf16 = make_pso(dev, lib, "q4_dmm_bf16", false, bf);
            pso_hc_sumact= make_pso(dev, lib, "q4_hc_sumact", false, bf);
            pso_hc_inj   = make_pso(dev, lib, "q4_hc_inj", false, bf);
            pso_hc_sumact2 = make_pso(dev, lib, "q4_hc_sumact2", false, bf);
            b_inj = mkbuf(size_t(MAX_P) * size_t(hc_count) * 4);
            if (qsa) {
                pso_idx_prep  = make_pso(dev, lib, "q4_idx_prep",  false, bf);
                pso_idx_block = make_pso(dev, lib, "q4_idx_block", false, bf);
                pso_idx_score = make_pso(dev, lib, "q4_idx_score", false, bf);
                pso_idx_topk  = make_pso(dev, lib, "q4_idx_topk",  false, bf);
                pso_idx_dec   = make_pso(dev, lib, "q4_idx_dec",   false, bf);
                pso_idx_list  = make_pso(dev, lib, "q4_idx_list",  false, bf);
                pso_idx_score_mma = make_pso(dev, lib, "q4_idx_score_mma", false, bf);
                pso_qsa_gather = (n_heads == 8 * n_kv_heads && head_dim == 256) ? make_pso(dev, lib, "q4_qsa_gather", false, bf) : nil;
                if (const char* v = getenv("BIHABA_QSA_GATHER")) if (atoi(v) == 0) pso_qsa_gather = nil;
                if (const char* v = getenv("BIHABA_QSA_SCORE_MMA")) if (atoi(v) == 0) pso_idx_score_mma = nil;
                pso_qsa_split = make_pso(dev, lib, "q4_qsa_split", false, bf);
                pso_qsa_pf_w  = make_pso(dev, lib, "q4_attn_pf_qsa_w", false, bf);
                if (pso_qsa_pf_w && [pso_qsa_pf_w maxTotalThreadsPerThreadgroup] < 512) pso_qsa_pf_w = nil;   // → q4_attn_pf_qsa
                if (const char* v = getenv("BIHABA_QSA_W")) if (atoi(v) == 0) pso_qsa_pf_w = nil;
                if (const char* v = getenv("BIHABA_QSA_SPLIT")) if (atoi(v) == 0) pso_qsa_split = nil;
                pso_qsa_attn  = make_pso(dev, lib, "q4_qsa_attn",  false, bf);
                pso_qsa_pf    = make_pso(dev, lib, "q4_attn_pf_qsa", false, bf);
                qsa_nbmax = max_seq / qsa_r;
                qsa_words = (qsa_nbmax + 1 + 31) / 32;
                b_iqk   = mkbuf(size_t(MAX_P) * size_t((qsa_nh + 1) * qsa_hd) * 2);
                b_iq    = mkbuf(size_t(MAX_P) * size_t(qsa_nh * qsa_hd) * 4);
                b_isc   = mkbuf(size_t(MAX_P) * size_t(std::max(qsa_nbmax, 1)) * 4);
                b_imask = mkbuf(size_t(MAX_P) * size_t(qsa_words) * 4);
                b_ipos  = mkbuf(size_t(MAX_P + 3) * 3 * 4);
                qsa_lcap = qsa_budget / qsa_r + 2;
                b_ilist = mkbuf(size_t(MAX_P) * size_t(qsa_lcap) * 4);   // decode & prefill (gather)
                b_icnt  = mkbuf(size_t(MAX_P) * 4);
            }
            if (const char* v = getenv("BIHABA_Q4_SPLITK")) q4_splitk = atoi(v) != 0;
            if (const char* v = getenv("BIHABA_Q4_SK_MIN")) q4_sk_min = std::max(2, atoi(v));   // MAX_M+1 = perilaku lama
            b_hd4 = mkbuf(size_t(MAX_P) * size_t(hc_count) * size_t(hc_lowrank + hc_count) * 2);
            if (const char* v = getenv("BIHABA_Q4_FUSE")) q4_fuse = atoi(v) != 0;
            if (const char* v = getenv("BIHABA_Q4_SKIP")) q4_skip = atoi(v);
            b_router_f   = mkbuf(size_t(MAX_P) * size_t(std::max(num_experts, 256)) * 4);
            const size_t hcd = size_t(hc_count) * size_t(dim);
            b_h  = mkbuf(MAX_P * hcd * 4);
            b_hn = mkbuf(MAX_P * hcd * 2);
            b_hd = mkbuf(size_t(MAX_P) * size_t(hc_lowrank + hc_count) * 2);
            b_hw = mkbuf(size_t(MAX_P) * size_t(hc_lowrank) * 2);
            b_hu = mkbuf(MAX_P * hcd * 2);
            if (ple_layer >= 0) {
                b_ple_emb = mkbuf(size_t(MAX_P) * size_t(ple_dim) * 2);
                b_ple_v   = mkbuf(size_t(MAX_P) * size_t(dim) * 2);
                b_ple_o   = mkbuf(MAX_P * hcd * 4);
                b_ple_xc  = mkbuf(MAX_P * hcd * 2);
            }
        }
        b_x         = mkbuf(MAX_P * dim * 2);
        b_mpos      = mkbuf(size_t(MAX_P) * 3 * sizeof(int32_t));
        b_xn        = mkbuf(MAX_P * dim * 2);
        b_qkv       = mkbuf(MAX_P * qkv_lin_dim * 2);
        b_z         = mkbuf(MAX_P * val_lin_dim * 2);
        b_a         = mkbuf(MAX_P * lin_vh * 2);
        b_b         = mkbuf(MAX_P * lin_vh * 2);
        b_dn_out    = mkbuf(MAX_P * val_lin_dim * 2);
        if (lin_vh > 0) {
            b_dn_qn  = mkbuf(size_t(MAX_P) * lin_kh * lin_khd * 4);
            b_dn_kn  = mkbuf(size_t(MAX_P) * lin_kh * lin_khd * 4);
            b_dn_dec = mkbuf(size_t(MAX_P) * lin_vh * 4);
            b_dn_bet = mkbuf(size_t(MAX_P) * lin_vh * 4);
            b_dn_y   = mkbuf(size_t(MAX_P) * val_lin_dim * 4);
        }
        b_q_raw     = mkbuf(MAX_P * 2 * q_full_dim * 2);
        b_q         = mkbuf(MAX_P * q_full_dim * 2);
        b_gate      = mkbuf(MAX_P * q_full_dim * 2);
        b_k         = mkbuf(MAX_P * kv_full_dim * 2);
        b_v         = mkbuf(MAX_P * kv_full_dim * 2);
        b_att       = mkbuf(MAX_P * q_full_dim * 2);
        b_router_l  = mkbuf(MAX_P * std::max(num_experts, 256) * 2);
        b_sh_gl     = mkbuf(MAX_P * 16);
        b_top_ids   = mkbuf(MAX_P * std::max(top_k, 16) * sizeof(int32_t));
        b_top_w     = mkbuf(MAX_P * std::max(top_k, 16) * sizeof(float));
        b_sh_g      = mkbuf(MAX_P * sizeof(float));
        b_uniq_cnt  = mkbuf(sizeof(int32_t));
        b_uniq_e    = mkbuf(MAX_M * 16 * sizeof(int32_t));
        b_grp_cnt   = mkbuf(MAX_M * 16 * sizeof(int32_t));
        b_grp_slots = mkbuf(MAX_M * 16 * 8 * sizeof(int32_t));
        b_g_cnt     = mkbuf(size_t(std::max(num_experts, 1)) * sizeof(int32_t));
        b_g_off     = mkbuf(size_t(std::max(num_experts, 1)) * sizeof(int32_t));
        b_g_pairs   = mkbuf(MAX_P * 16 * sizeof(int32_t));
        b_g_tiles   = mkbuf(size_t(1 + MAX_P + 512 + 16) * sizeof(int32_t));
        b_g_cc      = mkbuf(size_t((MAX_P * 16 + 255) / 256) * 512 * sizeof(int32_t));
        b_sh_h      = mkbuf(MAX_P * std::max(shared_inter, 64) * 2);
        b_sh_out    = mkbuf(MAX_P * dim * 2);
        b_moe_h     = mkbuf(MAX_P * std::max(top_k * moe_inter, 64) * 2);
        b_moe_out   = mkbuf(MAX_P * std::max(top_k * dim, 64) * 2);
        b_dense_h   = mkbuf(MAX_P * std::max(dense_inter, 64) * 2);
        if (kisi_mode) {   // dense SwiGLU (BF16 gate/up): gate and up projections before silu·mul
            b_kisi_g = mkbuf(MAX_P * std::max(dense_inter, 64) * 2);
            b_kisi_u = mkbuf(MAX_P * std::max(dense_inter, 64) * 2);
        }
        b_logits     = mkbuf(MAX_M * vocab * 2);
        b_out_tok    = mkbuf(MAX_M * sizeof(int32_t));
        if (pipe && !q4) b_ring = mkbuf(512);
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

        conv_states.resize(n_layers, nil); dn_states.resize(n_layers, nil);
        const bool want_alt = pipe && !q4 && conv_k == 4;   // kernel _pp menulis tepat 3 baris state conv (k = 4)
        if (want_alt) { conv_alt.resize(n_layers, nil); dn_alt.resize(n_layers, nil); }
        k_caches.resize(n_layers, nil);    v_caches.resize(n_layers, nil);
        conv_hist.resize(n_layers, nil);   dn_hist_k.resize(n_layers, nil);
        dn_hist_d.resize(n_layers, nil);   dn_hist_dec.resize(n_layers, nil);

        for (int i = 0; i < n_layers; ++i) {
            if (layers[i].type == 0) {
                size_t cbytes = size_t(conv_k - 1) * size_t(qkv_lin_dim) * 2;
                if (q4 && i == ple_layer) {   // + state conv PLE [(K−1)·dil, hc·dim] half + riwayat n-gram (token ^ eos)
                    ple_st_off   = (cbytes + 255) & ~size_t(255);
                    ple_hist_off = ple_st_off + size_t((ple_ck - 1) * ng_n) * size_t(hc_count) * size_t(dim) * 2;
                    cbytes = ple_hist_off + 64;
                }
                conv_states[i] = mkbuf(cbytes);
                dn_states[i]   = mkbuf(size_t(lin_vh) * size_t(lin_vhd) * size_t(lin_khd) * sizeof(float));
                if (want_alt) {
                    conv_alt[i] = mkbuf(cbytes);
                    dn_alt[i]   = mkbuf(size_t(lin_vh) * size_t(lin_vhd) * size_t(lin_khd) * sizeof(float));
                }
                conv_hist[i]   = mkbuf(size_t(MAX_M) * size_t(qkv_lin_dim) * 2);
                dn_hist_k[i]   = mkbuf(size_t(MAX_M) * size_t(lin_vh) * size_t(lin_khd) * sizeof(float));
                dn_hist_d[i]   = mkbuf(size_t(MAX_M) * size_t(lin_vh) * size_t(lin_vhd) * sizeof(float));
                dn_hist_dec[i] = mkbuf(size_t(MAX_M) * size_t(lin_vh) * sizeof(float));
            } else {
                size_t kv_bytes = size_t(n_kv_heads) * size_t(max_seq) * size_t(head_dim) * 2;
                k_caches[i] = mkbuf(size_t(kslots()) * size_t(max_seq) * size_t(head_dim) * 2);   // + slot indexer QSA
                v_caches[i] = mkbuf(kv_bytes);
            }
        }
        reset_states();

        if (kisi_verify.joinable()) {
            kisi_verify.join();
            if (!kisi_verify_ok) { fprintf(stderr, "✗ KISI ditolak (%s): %s\n", path.c_str(), kf->error().c_str()); return false; }
        }
        double load_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        fprintf(stderr, "▸ bihaba-serve [Bihaba-Metal v1.0] (%s, %s, BakedState+Top64) Ready on %s (cold: %.1f ms | %.2f GB / %zu shards)\n",
                kisi_mode ? (kf->minor() >= 3 ? "KISI 4.3 zero-copy" : kf->minor() >= 2 ? "KISI 4.2 zero-copy" : "KISI 4.1 zero-copy") : "Direct .safetensors 0-Dup",
                scales_bf16 ? "Native-BF16" : "FP16",
                [[dev name] UTF8String], load_ms, total_mapped_bytes / 1e9, mapped_files.size());
        fprintf(stderr, "  arch=%s | %dL dim=%d hd=%d | %s | vocab=%d\n",
                arch_name.c_str(), n_layers, dim, head_dim,
                is_moe ? (std::string("MoE E=") + std::to_string(num_experts) + " topK=" + std::to_string(top_k)).c_str()
                       : (std::string("Dense inter=") + std::to_string(dense_inter)).c_str(), vocab);
        return true;
    }

    // Kernel di file ini punya asumsi tetap (head_dim 256, rope 64, conv 4, head DeltaNet 128, ≤256 expert).
    // Model lain lolos load tapi menghasilkan teks rusak — lebih baik gagal keras di sini.
    bool validate_arch() const {
        bool has_attn = false, has_dn = false;
        for (const auto& L : layers) (L.type == 0 ? has_dn : has_attn) = true;
        auto bad = [](const char* why) { fprintf(stderr, "✗ Arsitektur tidak didukung engine qwen35: %s\n", why); return false; };
        if (dim <= 0 || dim % 16) return bad("hidden_size harus kelipatan 16");
        if (has_attn) {
            if (head_dim != 256) return bad("head_dim harus 256 (kernel attention hd=256)");
            if (rope_dim != 64) return bad("rope_dim (head_dim × partial_rotary_factor) harus 64");
            if (n_kv_heads <= 0 || n_heads % n_kv_heads) return bad("num_attention_heads harus kelipatan num_key_value_heads");
        }
        if (has_dn) {
            if (conv_k != 4) return bad("linear_conv_kernel_dim harus 4");
            if (lin_khd != 128) return bad("linear_key_head_dim harus 128");
            if (lin_vhd <= 0 || lin_vhd > 128) return bad("linear_value_head_dim harus 1..128");
            if (lin_kh <= 0 || lin_vh % lin_kh) return bad("linear_num_value_heads harus kelipatan linear_num_key_heads");
        }
        if (is_moe) {
            for (const auto& L : layers) {
                if ((L.moe_gp.bits < 2 || L.moe_gp.bits > 4) || (L.moe_up.bits < 2 || L.moe_up.bits > 4) || (L.moe_dp.bits < 2 || L.moe_dp.bits > 4))
                    return bad("MoE expert hanya mendukung 2/3/4-bit");
            }
        }
        if (q4) {
            if (hc_count < 1 || hc_count > 8 || hc_lowrank <= 0) return bad("Qwen4: hc_count harus 1..8 dan hc_lowrank > 0");
            if (ple_layer >= 0) {
                if (ple_layer >= n_layers || layers[ple_layer].type != 0) return bad("Qwen4: layer PLE harus layer DeltaNet");
                if (ng_hd % 64 || int(ng_tabs.size()) != (ng_n - 1) * ng_hp) return bad("Qwen4: tabel n-gram tidak lengkap");
            }
        }
        if (is_moe && (num_experts > 256 || top_k < 1 || top_k > num_experts || top_k > 16))
            return bad("MoE butuh num_experts ≤ 256 dan 1 ≤ top_k ≤ min(16, num_experts)");
        return true;
    }

    void reset_states() {
        for (int i = 0; i < n_layers; ++i) {
            if (conv_states[i]) memset([conv_states[i] contents], 0, [conv_states[i] length]);
            if (dn_states[i])   memset([dn_states[i] contents],   0, [dn_states[i] length]);
        }
        pending_dn_commit = 0;
        q4_spec_ids.clear();
        cached_ids.clear();
    }

    void flush_pending_commit() {
        if (pending_dn_commit <= 0) return;
        q4_commit_hist(pending_dn_commit);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        enc_commit_deltanet(e, pending_dn_commit);
        pending_dn_commit = 0;
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    void capture_snapshot(StateSnapshot& snap, const std::vector<int32_t>& ids, int pos) {
        flush_pending_commit();
        snap.ids = ids;
        snap.pos = pos;
        snap.conv_data.assign(n_layers, {});
        snap.dn_data.assign(n_layers, {});
        snap.k_data.assign(n_layers, {});
        snap.v_data.assign(n_layers, {});
        const size_t head_stride_bytes = size_t(max_seq) * size_t(head_dim) * 2;
        const size_t pos_bytes = size_t(pos) * size_t(head_dim) * 2;
        for (int l = 0; l < n_layers; ++l) {
            if (layers[l].type == 0) {
                size_t cl = [conv_states[l] length];
                snap.conv_data[l].resize(cl);
                memcpy(snap.conv_data[l].data(), [conv_states[l] contents], cl);
                size_t dl = [dn_states[l] length];
                snap.dn_data[l].resize(dl);
                memcpy(snap.dn_data[l].data(), [dn_states[l] contents], dl);
            } else {
                snap.k_data[l].resize(size_t(kslots()) * pos_bytes);
                snap.v_data[l].resize(size_t(n_kv_heads) * pos_bytes);
                const uint8_t* kp = (const uint8_t*)[k_caches[l] contents];
                const uint8_t* vp = (const uint8_t*)[v_caches[l] contents];
                for (int h = 0; h < kslots(); ++h)
                    memcpy(snap.k_data[l].data() + size_t(h) * pos_bytes, kp + size_t(h) * head_stride_bytes, pos_bytes);
                for (int h = 0; h < n_kv_heads; ++h)
                    memcpy(snap.v_data[l].data() + size_t(h) * pos_bytes, vp + size_t(h) * head_stride_bytes, pos_bytes);
            }
        }
    }

    void restore_snapshot(const StateSnapshot& snap) {
        pending_dn_commit = 0;
        q4_spec_ids.clear();
        cached_ids = snap.ids;
        const size_t head_stride_bytes = size_t(max_seq) * size_t(head_dim) * 2;
        const size_t pos_bytes = size_t(snap.pos) * size_t(head_dim) * 2;
        for (int l = 0; l < n_layers; ++l) {
            if (layers[l].type == 0) {
                memcpy([conv_states[l] contents], snap.conv_data[l].data(), snap.conv_data[l].size());
                memcpy([dn_states[l] contents],   snap.dn_data[l].data(),   snap.dn_data[l].size());
            } else {
                uint8_t* kp = (uint8_t*)[k_caches[l] contents];
                uint8_t* vp = (uint8_t*)[v_caches[l] contents];
                for (int h = 0; h < kslots(); ++h)
                    memcpy(kp + size_t(h) * head_stride_bytes, snap.k_data[l].data() + size_t(h) * pos_bytes, pos_bytes);
                for (int h = 0; h < n_kv_heads; ++h)
                    memcpy(vp + size_t(h) * head_stride_bytes, snap.v_data[l].data() + size_t(h) * pos_bytes, pos_bytes);
            }
        }
    }

    // Identity and precision this engine writes into the card's "state" entry (KISI 4.3 §6). A state whose card
    // names this engine is checked in class 1 (bit-identical cek); any other in class 3.
    static constexpr const char* KISI_STATE_ENGINE = "bihaba-kisi (bihaba-serve, Apple Metal)";
    static constexpr const char* KISI_STATE_PRECISION = "activations f16, kv f16, konv f16, delta f32, accumulate f32";
    std::string kisi_state_engine_of(const std::string& nm) const {
        if (!kf) return "";
        const std::string& pj = kf->provenance_json();
        kisi::JVal card;
        kisi::JParser jp(reinterpret_cast<const uint8_t*>(pj.data()), pj.size());
        if (pj.empty() || !jp.parse(card) || card.t != kisi::JVal::OBJ) return "";
        const kisi::JVal* st = card.get("state");
        const kisi::JVal* e = st && st->t == kisi::JVal::OBJ ? st->get(nm.c_str()) : nullptr;
        const kisi::JVal* en = e && e->t == kisi::JVal::OBJ ? e->get("engine") : nullptr;
        return en && en->t == kisi::JVal::STR ? en->s : "";
    }

    // KISI 4.3 §6: embedded state "state.<name>.*" → StateSnapshot in the engine's own layout.
    //   delta [nv, dk, dv] F32 (S[h][i=k][j=v])  → dn_states  [nv][dv][dk] f32 (transposed)
    //   konv  [C, conv_k − 1] F32/F16/BF16 (last column newest) → conv_states [conv_k − 1][C] f16 (row conv_k − 2 newest)
    //   k, v  [t − 1, kv_heads, head_dim] F32/F16/BF16 (k after norm and RoPE) → per head [pos][head_dim] f16
    // The reader's S01/S02 verdict must be "ok". The snapshot covers ids[0 … t − 2] (pos = t − 1); the caller
    // processes ids[t − 1] and checks cek. Out: the full ids (t), cek_ids and cek.
    bool kisi_state_snapshot(const std::string& nm, StateSnapshot& snap, std::vector<int32_t>& ids_all,
                             std::vector<int32_t>& cek_ids, std::vector<float>& cek, std::string& why) {
        if (!kisi_mode || !kf) { why = "bukan berkas .kisi4"; return false; }
        std::string verdict = "missing";
        for (const auto& st : kf->states()) if (st.first == nm) verdict = st.second;
        if (verdict != "ok") { why = "state " + nm + ": " + verdict; return false; }
        if (qsa || q4) { why = "state tertanam belum didukung untuk arsitektur ini"; return false; }
        auto T = [&](const std::string& part) { return kf->find("state." + nm + "." + part); };
        auto val = [](const kisi::Tensor* t, uint64_t i) -> float {
            if (t->dtype == kisi::F32) { float f; memcpy(&f, t->data + i * 4, 4); return f; }
            uint16_t u; memcpy(&u, t->data + i * 2, 2);
            return t->dtype == kisi::F16 ? f16_bits_to_f32(u) : bf16_to_f32(u);
        };
        const kisi::Tensor* ti = T("ids");
        const int t = int(ti->shape[0]), pos = t - 1;
        if (pos + 64 > max_seq) { why = "state terlalu panjang untuk max_seq"; return false; }
        ids_all.resize(size_t(t));
        memcpy(ids_all.data(), ti->data, size_t(t) * 4);
        for (int32_t v : ids_all) if (v < 0 || v >= vocab) { why = "id di luar vocab"; ids_all.clear(); return false; }
        const kisi::Tensor* tci = T("cek_ids"); const kisi::Tensor* tc = T("cek");
        cek_ids.resize(8); cek.resize(8);
        memcpy(cek_ids.data(), tci->data, 32); memcpy(cek.data(), tc->data, 32);
        flush_pending_commit();
        snap.ids.assign(ids_all.begin(), ids_all.begin() + pos);
        snap.pos = pos;
        snap.end_turn = false;
        snap.conv_data.assign(n_layers, {}); snap.dn_data.assign(n_layers, {});
        snap.k_data.assign(n_layers, {}); snap.v_data.assign(n_layers, {});
        const int K1 = conv_k - 1, C = qkv_lin_dim;
        for (int l = 0; l < n_layers; ++l) {
            const std::string L = ".L" + std::to_string(l);
            if (layers[l].type == 0) {
                const kisi::Tensor* d = T("delta" + L); const kisi::Tensor* c = T("konv" + L);
                if (!d || !c || d->numel() != uint64_t(lin_vh) * lin_khd * lin_vhd || c->shape[0] != uint64_t(C) ||
                    c->shape[1] != uint64_t(K1) || [dn_states[l] length] != d->numel() * 4 ||
                    [conv_states[l] length] != size_t(K1) * size_t(C) * 2) { why = "bentuk state DeltaNet lapis " + std::to_string(l); return false; }
                snap.dn_data[l].resize(size_t(d->numel()) * 4);
                float* S = (float*)snap.dn_data[l].data();
                for (int h = 0; h < lin_vh; ++h)
                    for (int i = 0; i < lin_khd; ++i)
                        for (int j = 0; j < lin_vhd; ++j)
                            S[(size_t(h) * lin_vhd + j) * lin_khd + i] = val(d, (size_t(h) * lin_khd + i) * lin_vhd + j);
                snap.conv_data[l].resize(size_t(K1) * C * 2);
                uint16_t* cv = (uint16_t*)snap.conv_data[l].data();
                for (int ch = 0; ch < C; ++ch)
                    for (int r = 0; r < K1; ++r) cv[size_t(r) * C + ch] = f32_to_f16_bits(val(c, size_t(ch) * K1 + r));
            } else {
                const kisi::Tensor* kt = T("k" + L); const kisi::Tensor* vt = T("v" + L);
                if (!kt || !vt || kt->shape[0] != uint64_t(pos) || kt->shape[1] != uint64_t(n_kv_heads) ||
                    kt->shape[2] != uint64_t(head_dim) || vt->numel() != kt->numel()) { why = "bentuk KV lapis " + std::to_string(l); return false; }
                const size_t pos_elems = size_t(pos) * head_dim;
                snap.k_data[l].resize(size_t(n_kv_heads) * pos_elems * 2);
                snap.v_data[l].resize(size_t(n_kv_heads) * pos_elems * 2);
                uint16_t* kd = (uint16_t*)snap.k_data[l].data(); uint16_t* vd = (uint16_t*)snap.v_data[l].data();
                for (int p = 0; p < pos; ++p)
                    for (int h = 0; h < n_kv_heads; ++h)
                        for (int e = 0; e < head_dim; ++e) {
                            const size_t src = (size_t(p) * n_kv_heads + h) * head_dim + e;
                            const size_t dst = size_t(h) * pos_elems + size_t(p) * head_dim + e;
                            kd[dst] = f32_to_f16_bits(val(kt, src));
                            vd[dst] = f32_to_f16_bits(val(vt, src));
                        }
            }
        }
        return true;
    }

    static bool kisi_cek_class1(const std::vector<float>& z, const std::vector<int32_t>& ids, const std::vector<float>& cek) {
        std::vector<int32_t> top(z.size());
        for (size_t v = 0; v < z.size(); ++v) top[v] = int32_t(v);
        std::partial_sort(top.begin(), top.begin() + 8, top.end(), [&](int32_t a, int32_t b) {
            return z[size_t(a)] > z[size_t(b)] || (z[size_t(a)] == z[size_t(b)] && a < b); });
        for (int k = 0; k < 8; ++k)
            if (top[size_t(k)] != ids[size_t(k)] || memcmp(&z[size_t(ids[size_t(k)])], &cek[size_t(k)], 4) != 0) return false;
        return true;
    }

    // Server: every embedded state of the file that passes S01/S02 and its cek (class 1 for this engine's own states,
    // class 3 otherwise) becomes a pinned prefix checkpoint at position t, so a prompt that starts with its ids skips
    // that prefill. Checked once at load: restore, process ids[t − 1], compare with cek, snapshot. Returns the count.
    // Single-file KISI: when the file's folder has no tokenizer.json, the files embedded in the .kisi4 (tokenizer,
    // chat template, configs; already checked against their SHA-256 by the reader, C02/C03) are written once to
    // ~/.cache/bihaba-serve/kisi/<key>/ and that folder becomes model_dir, so the server needs nothing next to the
    // file. <key> = SHA-256 over the embedded names and digests: another file with the same embedded files shares it.
    // Folder 0700, files 0600, written to a temporary name and renamed, so a crash never leaves a half folder.
    std::string kisi_files_dir(std::string& why) {
        if (!kisi_mode || !kf) return "";
        {
            struct stat st{};
            if (::stat((model_dir + "/tokenizer.json").c_str(), &st) == 0) return "";      // the folder wins
        }
        const auto& fs = kf->embedded_files();
        bool has_tok = false;
        for (const auto& f : fs) if (f.name == "tokenizer.json") has_tok = true;
        if (!has_tok) { why = "berkas tidak menanam tokenizer.json"; return ""; }
        kisi::Sha256 h;
        for (const auto& f : fs) {
            if (f.name.empty() || f.name.find('/') != std::string::npos || f.name[0] == '.') { why = "nama berkas tertanam tidak aman: " + f.name; return ""; }
            h.update(reinterpret_cast<const uint8_t*>(f.name.data()), f.name.size());
            h.update(f.sha256, 32);
        }
        uint8_t d[32]; h.final(d);
        static const char* hx = "0123456789abcdef";
        std::string key; for (int i = 0; i < 16; ++i) { key += hx[d[i] >> 4]; key += hx[d[i] & 15]; }
        const char* home = getenv("HOME");
        if (!home || !*home) { why = "HOME tidak ada"; return ""; }
        std::string root = std::string(home) + "/.cache";
        mkdir(root.c_str(), 0700);
        root += "/bihaba-serve"; mkdir(root.c_str(), 0700);
        root += "/kisi"; mkdir(root.c_str(), 0700);
        const std::string dir = root + "/" + key;
        struct stat st{};
        if (::stat((dir + "/tokenizer.json").c_str(), &st) == 0) return dir;                // already extracted
        char tmpl[1024]; snprintf(tmpl, sizeof tmpl, "%s/.tmp-%s-XXXXXX", root.c_str(), key.c_str());
        if (!mkdtemp(tmpl)) { why = "tidak bisa membuat folder sementara di " + root; return ""; }
        const std::string tmp = tmpl;
        for (const auto& f : fs) {
            const std::string fp = tmp + "/" + f.name;
            const int fd = ::open(fp.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
            if (fd < 0) { why = "gagal menulis " + fp; return ""; }
            const uint8_t* src = kf->file_data(f);
            uint64_t done = 0;
            while (done < f.bytes) {
                const ssize_t w = ::write(fd, src + done, size_t(std::min<uint64_t>(f.bytes - done, 1u << 20)));
                if (w <= 0) { ::close(fd); why = "gagal menulis " + fp; return ""; }
                done += uint64_t(w);
            }
            ::close(fd);
        }
        if (::rename(tmp.c_str(), dir.c_str()) != 0) {
            // another process won the race: use its folder if complete, drop ours
            for (const auto& f : fs) ::unlink((tmp + "/" + f.name).c_str());
            ::rmdir(tmp.c_str());
            if (::stat((dir + "/tokenizer.json").c_str(), &st) != 0) { why = "gagal memindah " + tmp; return ""; }
        }
        return dir;
    }

    int kisi_states_register() {
        if (!kisi_mode || !kf || qsa || q4 || ckpt_budget == 0) return 0;
        int n = 0;
        for (const auto& st : kf->states()) {
            const std::string& nm = st.first;
            StateSnapshot snap; std::vector<int32_t> ids, cid; std::vector<float> cv; std::string why;
            reset_states();
            if (!kisi_state_snapshot(nm, snap, ids, cid, cv, why)) { fprintf(stderr, "▸ state %s tidak dipakai: %s\n", nm.c_str(), why.c_str()); continue; }
            restore_snapshot(snap);
            const RepRowsParams rp{}; int32_t oid = 0;
            run_step_m(&ids.back(), 1, snap.pos, &oid, true, rp);
            std::vector<float> z(static_cast<size_t>(vocab));
            const uint16_t* lg = (const uint16_t*)[b_logits contents];
            for (int v = 0; v < vocab; ++v) z[size_t(v)] = f16_bits_to_f32(lg[v]);
            const bool own = kisi_state_engine_of(nm) == KISI_STATE_ENGINE;
            const bool ok = own ? kisi_cek_class1(z, cid, cv) : kisi_cek_class3(z, cid, cv);
            if (!ok) { fprintf(stderr, "▸ state %s tidak dipakai: cek kelas %d gagal\n", nm.c_str(), own ? 1 : 3); continue; }
            StateSnapshot full;
            capture_snapshot(full, ids, int(ids.size()));
            full.pinned = true;
            const size_t before = ckpts.size();
            ckpt_add(std::move(full), /*to_disk=*/false);
            if (ckpts.size() > before) {
                ++n;
                fprintf(stderr, "▸ state %s: %zu token siap sebagai awalan (cek kelas %d lulus)\n", nm.c_str(), ids.size(), own ? 1 : 3);
            }
        }
        reset_states();
        return n;
    }

    // KISI 4.3 §6, class 3 tolerance (normative): R = the engine's own logit range at that position.
    static bool kisi_cek_class3(const std::vector<float>& z, const std::vector<int32_t>& ids, const std::vector<float>& cek,
                                double* worst_frac = nullptr) {
        float zmin = z[0], zmax = z[0]; size_t am = 0;
        for (size_t v = 0; v < z.size(); ++v) { zmin = std::min(zmin, z[v]); zmax = std::max(zmax, z[v]); if (z[v] > z[am]) am = v; }
        const double R = double(zmax) - double(zmin);
        bool ok = R > 0;
        double worst = 0;
        for (int k = 0; k < 8; ++k) {
            if (ids[size_t(k)] < 0 || size_t(ids[size_t(k)]) >= z.size()) return false;
            const double d = std::fabs(double(z[size_t(ids[size_t(k)])]) - double(cek[size_t(k)]));
            worst = std::max(worst, R > 0 ? d / R : 1e9);
            if (d > 0.05 * R) ok = false;
        }
        for (int j = 0; j < 8; ++j)
            for (int k = j + 1; k < 8; ++k)
                if (z[size_t(ids[size_t(j)])] < z[size_t(ids[size_t(k)])] && double(cek[size_t(j)]) - double(cek[size_t(k)]) > 0.01 * R) ok = false;
        bool top_ok = false;
        for (int k = 0; k < 8; ++k)
            if (size_t(ids[size_t(k)]) == am && double(cek[0]) - double(cek[size_t(k)]) <= 0.01 * R) top_ok = true;
        if (worst_frac) *worst_frac = worst;
        return ok && top_ok;
    }

    // Format .tstate v2: "TSTATE02" | int32[8] {n_layers, dim, n_kv_heads, head_dim, pos, n_ids, top_k, vocab}
    //                   | uint64 model_fp | ids | per layer: uint64[2] ukuran + data.
    // Saat dimuat, SETIAP ukuran dicek terhadap buffer engine (versi lama mem-memcpy ukuran dari file →
    // file rusak/asing bisa menimpa memori) dan sidik jari model harus sama (model lain dgn bentuk sama
    // akan lolos lalu menghasilkan teks rusak).
    bool save_snapshot_file(const StateSnapshot& snap, const std::string& path) const {
        const std::string tmp = path + ".tmp";
        FILE* f = fopen(tmp.c_str(), "wb");
        if (!f) { perror(("save " + path).c_str()); return false; }
        const char magic[8] = {'T','S','T','A','T','E','0','2'};
        int32_t hdr[8] = {n_layers, dim, n_kv_heads, head_dim, snap.pos, int32_t(snap.ids.size()), top_k, vocab};
        bool ok = fwrite(magic, 1, 8, f) == 8 && fwrite(hdr, sizeof(int32_t), 8, f) == 8 &&
                  fwrite(&model_fp, sizeof(model_fp), 1, f) == 1 &&
                  fwrite(snap.ids.data(), sizeof(int32_t), snap.ids.size(), f) == snap.ids.size();
        for (int l = 0; ok && l < n_layers; ++l) {
            const auto& d0 = (layers[l].type == 0) ? snap.conv_data[l] : snap.k_data[l];
            const auto& d1 = (layers[l].type == 0) ? snap.dn_data[l]   : snap.v_data[l];
            uint64_t sz[2] = {d0.size(), d1.size()};
            ok = fwrite(sz, sizeof(uint64_t), 2, f) == 2 && fwrite(d0.data(), 1, sz[0], f) == sz[0] &&
                 fwrite(d1.data(), 1, sz[1], f) == sz[1];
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
        char magic[8] = {0};
        int32_t hdr[8] = {0};
        uint64_t fp = 0;
        if (fread(magic, 1, 8, f) != 8) return fail("file terlalu pendek");
        if (memcmp(magic, "TSTATE01", 8) == 0) return fail("format lama TSTATE01 tanpa validasi — bake ulang");
        if (memcmp(magic, "TSTATE02", 8) != 0) return fail("bukan file .tstate");
        if (fread(hdr, sizeof(int32_t), 8, f) != 8 || fread(&fp, sizeof(fp), 1, f) != 1) return fail("header terpotong");
        if (fp != model_fp) return fail("dibuat dari model/konfigurasi lain (sidik jari berbeda, termasuk --top-k)");
        if (hdr[0] != n_layers || hdr[1] != dim || hdr[2] != n_kv_heads || hdr[3] != head_dim || hdr[6] != top_k || hdr[7] != vocab)
            return fail("arsitektur berbeda");
        const int pos = hdr[4], n_ids = hdr[5];
        if (pos <= 0 || pos + 9 > max_seq || n_ids != pos) return fail("panjang prefix tidak valid untuk --max-seq ini");
        snap.pos = pos;
        snap.ids.resize(size_t(n_ids));
        if (fread(snap.ids.data(), sizeof(int32_t), snap.ids.size(), f) != snap.ids.size()) return fail("token terpotong");
        for (int32_t t : snap.ids) if (t < 0 || t >= vocab) return fail("token di luar vocab");
        snap.conv_data.assign(n_layers, {}); snap.dn_data.assign(n_layers, {});
        snap.k_data.assign(n_layers, {});    snap.v_data.assign(n_layers, {});
        const uint64_t kv_bytes = uint64_t(n_kv_heads) * uint64_t(pos) * uint64_t(head_dim) * 2;
        for (int l = 0; l < n_layers; ++l) {
            uint64_t sz[2] = {0, 0};
            if (fread(sz, sizeof(uint64_t), 2, f) != 2) return fail("data layer terpotong");
            const bool dn = (layers[l].type == 0);
            const uint64_t e0 = dn ? uint64_t([conv_states[l] length]) : kv_bytes / uint64_t(n_kv_heads) * uint64_t(kslots());
            const uint64_t e1 = dn ? uint64_t([dn_states[l] length])   : kv_bytes;
            if (sz[0] != e0 || sz[1] != e1) return fail("ukuran state layer tidak cocok");
            auto& d0 = dn ? snap.conv_data[l] : snap.k_data[l];
            auto& d1 = dn ? snap.dn_data[l]   : snap.v_data[l];
            d0.resize(size_t(sz[0])); d1.resize(size_t(sz[1]));
            if (fread(d0.data(), 1, sz[0], f) != sz[0] || fread(d1.data(), 1, sz[1], f) != sz[1]) return fail("data layer terpotong");
        }
        fclose(f);
        return true;
    }

    inline void bar(id<MTLComputeCommandEncoder> e) {
        ++n_bar;
        if (ovh_mode == 2 || ovh_mode == 3) return;
        if (ovh_mode == 5 && last_grp == ovh_grp) return;
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    void enc_commit_deltanet(id<MTLComputeCommandEncoder> e, int n_acc) {
        if (n_acc <= 0) return;
        if (q4 && ple_layer >= 0) {   // state conv PLE ← n_acc baris xc pertama langkah verifikasi
            PLEConvParams cp{n_acc, hc_count * dim, ple_ck, ng_n};
            set_pso(e, pso_ple_state);
            [e setBuffer:b_ple_xc offset:0 atIndex:0]; [e setBuffer:conv_states[ple_layer] offset:ple_st_off atIndex:1];
            [e setBytes:&cp length:sizeof(cp) atIndex:2];
            [e dispatchThreads:MTLSizeMake(NSUInteger(hc_count * dim), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        for (int l = 0; l < n_layers; ++l) {
            if (layers[l].type != 0) continue;
            Conv1dParams cp{n_acc, qkv_lin_dim, conv_k};
            set_pso(e, pso_commit_conv);
            [e setBuffer:conv_states[l] offset:0 atIndex:0];
            [e setBuffer:conv_hist[l]   offset:0 atIndex:1];
            [e setBytes:&cp length:sizeof(cp) atIndex:2];
            [e dispatchThreads:MTLSizeMake(qkv_lin_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            DeltaNetParams dp{n_acc, lin_kh, lin_vh, lin_khd, lin_vhd, rms_eps};
            set_pso(e, pso_commit_dn);
            [e setBuffer:dn_states[l]   offset:0 atIndex:0];
            [e setBuffer:dn_hist_k[l]   offset:0 atIndex:1];
            [e setBuffer:dn_hist_d[l]   offset:0 atIndex:2];
            [e setBuffer:dn_hist_dec[l] offset:0 atIndex:3];
            [e setBytes:&dp length:sizeof(dp) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(lin_vh, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        bar(e);
    }

    // Proyeksi terkuantisasi untuk M baris (M ≤ MAX_P). in_row/out_row = offset dalam BARIS (stride K / N).
    //   M=1        : qmv dual-row (decode)
    //   M=4..8     : MMA 1 tile   (verifikasi spekulatif)
    //   M=9..128   : GEMM 32×64   (prefill) — tile bobot dipakai ulang untuk 32 token, grid y = M/32
    //   lainnya    : qmv multi-token; M>8 tanpa MMA (3/8-bit) dipecah per 8 baris (kernelnya hanya 8 akumulator)
    void enc_qmv(id<MTLComputeCommandEncoder> e, int M, id<MTLBuffer> inp, const QTensor& qt, id<MTLBuffer> outp,
                 bool add_res, int in_row = 0, int out_row = 0) {
        if (qt.bits == 17) {   // KISI dense BF16 → half (+ residual): matvec for M ≤ MAX_M, MMA GEMM 64×64 for prefill
            const KisiDenseParams kp{M, qt.K, qt.N, add_res ? 1 : 0};
            const bool gemm = M > MAX_M;
            set_pso(e, gemm ? pso_kisi_dmm : pso_kisi_dmv);
            [e setBuffer:inp offset:NSUInteger(in_row) * NSUInteger(qt.K) * 2 atIndex:0];
            [e setBuffer:qt.w_buf offset:qt.w atIndex:1];
            [e setBuffer:outp offset:NSUInteger(out_row) * NSUInteger(qt.N) * 2 atIndex:4];
            [e setBytes:&kp length:sizeof(kp) atIndex:5];
            if (gemm) [e dispatchThreadgroups:MTLSizeMake((qt.N + 63) / 64, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            else      [e dispatchThreadgroups:MTLSizeMake((qt.N + 7) / 8, (M + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
        if (qt.bits == 16) {   // Qwen4 router BF16 → logit f32 (tanpa add_res; satu-satunya pemakai)
            if (q4_skip & 16) return;
            if (M > MAX_M && pso_dmm_bf16) {   // prefill: GEMM MMA 64×64 (matvec per baris membaca ulang x untuk tiap baris W)
                Q4DmmParams dp{M, qt.N, qt.K};
                set_pso(e, pso_dmm_bf16);
                [e setBuffer:inp offset:NSUInteger(in_row) * NSUInteger(qt.K) * 2 atIndex:0];
                [e setBuffer:qt.w_buf offset:qt.w atIndex:1];
                [e setBuffer:outp offset:NSUInteger(out_row) * NSUInteger(qt.N) * 4 atIndex:4];
                [e setBytes:&dp length:sizeof(dp) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake((qt.N + 63) / 64, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            QMVMultiParams p{M, qt.K, qt.N, 0};
            set_pso(e, pso_dmv_bf16);
            [e setBuffer:inp offset:NSUInteger(in_row) * NSUInteger(qt.K) * 2 atIndex:0];
            [e setBuffer:qt.w_buf offset:qt.w atIndex:1];
            [e setBuffer:outp offset:NSUInteger(out_row) * NSUInteger(qt.N) * 4 atIndex:4];
            [e setBytes:&p length:sizeof(p) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake((qt.N + 7) / 8, (M + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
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
            if (qmv_var == 1 && pso_qmv_w16[1] && w16_ok(qt)) {   // uint4 butuh 16-byte align, 32 nilai/lane dalam 1 grup
                pso = add_res ? pso_qmv_w16_add[1] : pso_qmv_w16[1]; rows_per_tg = 8;
            } else if (qt.bits == 4 && splitk_min > 0 && qt.K >= splitk_min && pso_qmv4sk) {
                pso = add_res ? pso_qmv4sk_add : pso_qmv4sk; rows_per_tg = 4;
            }
        } else if (M >= mma_min_m(qt.bits) && mma_ok) {
            pso = pso_mm[qt.bits][M > MAX_M ? 1 : 0][add_res ? 1 : 0];
            rows_per_tg = (M > MAX_M) ? 64 : 32;
            if (M > MAX_M && gemm64 && qt.bits == 4 && pso_mm64[0]) g64 = true, pso = pso_mm64[add_res ? 1 : 0];
        } else if (w16m && (M == 2 || (M == 3 && w16m3)) && qt.bits == 4 && qmv_var == 1 && pso_qmv_w16m[M] && w16_ok(qt)) {
            const bool r4 = qt.N >= w16m_r4_n && pso_qmv_w16m4[M];
            pso = r4 ? (add_res ? pso_qmv_w16m4_add[M] : pso_qmv_w16m4[M]) : (add_res ? pso_qmv_w16m_add[M] : pso_qmv_w16m[M]);
            rows_per_tg = r4 ? 16 : 8;   // 4 sg × R baris
        } else {
            pso = add_res ? pso_qmvm_add[qt.bits] : pso_qmvm[qt.bits]; rows_per_tg = 4;
            if (w16m_diag && (M == 2 || M == 3)) {   // dev6: tensor M=2..3 yang tidak lewat w16m, beserta alasannya
                static int n_diag = 0;
                if (n_diag++ < 24)
                    fprintf(stderr, "[w16m-diag] M=%d N=%d K=%d bits=%d gs_shift=%d w_off%%16=%d qmv_var=%d add_res=%d\n",
                            M, qt.N, qt.K, qt.bits, qt.gs_shift, int(qt.w % 16), qmv_var, int(add_res));
            }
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
        if (gp.bits == 17 || up.bits == 17) {   // KISI dense: g = W_gate·x, u = W_up·x, then silu(g)·u
            enc_qmv(e, M, inp, gp, b_kisi_g, false, row0, 0);
            enc_qmv(e, M, inp, up, b_kisi_u, false, row0, 0);
            bar(e);
            const int n = M * gp.N;
            set_pso(e, pso_kisi_silu);
            [e setBuffer:b_kisi_g offset:0 atIndex:0]; [e setBuffer:b_kisi_u offset:0 atIndex:1];
            [e setBuffer:outp offset:NSUInteger(row0) * NSUInteger(gp.N) * 2 atIndex:2];
            [e setBytes:&n length:sizeof(n) atIndex:3];
            [e dispatchThreads:MTLSizeMake(NSUInteger(n), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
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
            : ((M == 1 && w16_fused && pso_sw1w && w16_ok(gp) && w16_ok(up)) ? pso_sw1w
            : ((w16m && (M == 2 || (M == 3 && w16m3)) && w16_fused && gp.bits == 4 && pso_sw_w16m[M] && w16_ok(gp) && w16_ok(up)) ? pso_sw_w16m[M]
            : ((M == 1 && use_sw1 && pso_sw1[gp.bits]) ? pso_sw1[gp.bits] : pso_sw[gp.bits])));
        int rows_per_tg = use_mma ? (M > MAX_M ? 64 : 32) : 4;
        if (!use_mma && pso == pso_sw_w16m[M < 4 ? M : 0] && M >= 2) rows_per_tg = w16m_swrows;
        const bool g64 = use_mma && M > MAX_M && gemm64 && gp.bits == 4 && pso_swm64;
        if (g64) { pso = pso_swm64; rows_per_tg = 32; }
        set_pso(e, pso);
        [e setBuffer:inp offset:NSUInteger(row0) * NSUInteger(gp.K) * 2 atIndex:0];
        [e setBuffer:gp.w_buf offset:gp.w atIndex:1]; [e setBuffer:gp.s_buf offset:gp.s atIndex:2]; [e setBuffer:gp.b_buf offset:gp.b atIndex:3];
        [e setBuffer:up.w_buf offset:up.w atIndex:4]; [e setBuffer:up.s_buf offset:up.s atIndex:5]; [e setBuffer:up.b_buf offset:up.b atIndex:6];
        [e setBuffer:outp offset:NSUInteger(row0) * NSUInteger(gp.N) * 2 atIndex:7]; [e setBytes:&p length:sizeof(p) atIndex:8];
        const NSUInteger gy = g64 ? NSUInteger((M + 63) / 64) : (rows_per_tg == 64) ? NSUInteger((M + 31) / 32) : 1;
        [e dispatchThreadgroups:MTLSizeMake((gp.N + rows_per_tg - 1) / rows_per_tg, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // prefill=true: DeltaNet memakai kernel prefill (state langsung diperbarui, M bebas, tanpa commit tertunda).
    // prefill=false & M>1: verifikasi spekulatif (state hanya dibaca, riwayat untuk commit token yang diterima).
    // Proyeksi masuk DeltaNet / full-attention (dipisah agar bisa diukur microbench; isi tidak berubah)
    void enc_dn_inproj(id<MTLComputeCommandEncoder> e, int M, int l) {
        const auto& L = layers[l];
            if (L.in_qkv.bits == 4 && L.in_z.bits == 4 && L.in_a.bits == 4 && L.in_b.bits == 4 &&
                L.in_qkv.gs_shift == L.in_z.gs_shift && L.in_qkv.gs_shift == L.in_a.gs_shift &&
                L.in_qkv.gs_shift == L.in_b.gs_shift && M <= MAX_M) {
                DeltaNetInParams dp{M, dim, L.in_qkv.gs_shift, L.in_qkv.N, L.in_z.N, L.in_a.N, L.in_b.N};
                int tot_n = L.in_qkv.N + L.in_z.N + L.in_a.N + L.in_b.N;
                const bool mma = (M >= 4 && (dim % 64 == 0));
                id<MTLComputePipelineState> pso_dn = (M == 1) ? pso_dn_in4_m1 : (mma ? (M > MAX_M ? pso_dn_in4_mmaP : pso_dn_in4_mma8) : pso_dn_in4);
                if (M == 1 && w16_fused && pso_dn_in4_m1w && w16_ok(L.in_qkv) && w16_ok(L.in_z) && w16_ok(L.in_a) && w16_ok(L.in_b)) pso_dn = pso_dn_in4_m1w;
                int rpt_dn = (M == 1) ? 8 : (mma ? 32 : 4);
                set_pso(e, pso_dn);
                [e setBuffer:b_xn offset:0 atIndex:0];
                [e setBuffer:L.in_qkv.w_buf offset:L.in_qkv.w atIndex:1];  [e setBuffer:L.in_qkv.s_buf offset:L.in_qkv.s atIndex:2];  [e setBuffer:L.in_qkv.b_buf offset:L.in_qkv.b atIndex:3];
                [e setBuffer:L.in_z.w_buf   offset:L.in_z.w   atIndex:4];  [e setBuffer:L.in_z.s_buf   offset:L.in_z.s   atIndex:5];  [e setBuffer:L.in_z.b_buf   offset:L.in_z.b   atIndex:6];
                [e setBuffer:L.in_a.w_buf   offset:L.in_a.w   atIndex:7];  [e setBuffer:L.in_a.s_buf   offset:L.in_a.s   atIndex:8];  [e setBuffer:L.in_a.b_buf   offset:L.in_a.b   atIndex:9];
                [e setBuffer:L.in_b.w_buf   offset:L.in_b.w   atIndex:10]; [e setBuffer:L.in_b.s_buf   offset:L.in_b.s   atIndex:11]; [e setBuffer:L.in_b.b_buf   offset:L.in_b.b   atIndex:12];
                [e setBuffer:b_qkv offset:0 atIndex:13]; [e setBuffer:b_z offset:0 atIndex:14];
                [e setBuffer:b_a   offset:0 atIndex:15]; [e setBuffer:b_b offset:0 atIndex:16];
                [e setBytes:&dp length:sizeof(dp) atIndex:17];
                int grid_dn = mma
                    ? (((L.in_qkv.N + 31) >> 5) + ((L.in_z.N + 31) >> 5) + ((L.in_a.N + 31) >> 5) + ((L.in_b.N + 31) >> 5))
                    : ((tot_n + rpt_dn - 1) / rpt_dn);
                [e dispatchThreadgroups:MTLSizeMake(grid_dn, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                enc_qmv(e, M, b_xn, L.in_qkv, b_qkv, false);
                enc_qmv(e, M, b_xn, L.in_z,   b_z,   false);
                enc_qmv(e, M, b_xn, L.in_a,   b_a,   false);
                enc_qmv(e, M, b_xn, L.in_b,   b_b,   false);
            }
    }

    void enc_full_qkv(id<MTLComputeCommandEncoder> e, int M, int l) {
        const auto& L = layers[l];
            if (L.q.bits == 4 && L.k.bits == 4 && L.v.bits == 4 && L.q.gs_shift == L.k.gs_shift &&
                L.q.gs_shift == L.v.gs_shift && M <= MAX_M) {
                FullQKVParams qp{M, dim, L.q.gs_shift, L.q.N, L.k.N, L.v.N};
                int tot_n = L.q.N + L.k.N + L.v.N;
                const bool mma = (M >= 4 && (dim % 64 == 0));
                id<MTLComputePipelineState> pso_fq = (M == 1) ? pso_full_qkv4_m1 : (mma ? (M > MAX_M ? pso_full_qkv4_mmaP : pso_full_qkv4_mma8) : pso_full_qkv4);
                if (M == 1 && w16_fused && pso_full_qkv4_m1w && w16_ok(L.q) && w16_ok(L.k) && w16_ok(L.v)) pso_fq = pso_full_qkv4_m1w;
                int rpt_fq = (M == 1) ? 8 : (mma ? 32 : 4);
                set_pso(e, pso_fq);
                [e setBuffer:b_xn offset:0 atIndex:0];
                [e setBuffer:L.q.w_buf offset:L.q.w atIndex:1]; [e setBuffer:L.q.s_buf offset:L.q.s atIndex:2]; [e setBuffer:L.q.b_buf offset:L.q.b atIndex:3];
                [e setBuffer:L.k.w_buf offset:L.k.w atIndex:4]; [e setBuffer:L.k.s_buf offset:L.k.s atIndex:5]; [e setBuffer:L.k.b_buf offset:L.k.b atIndex:6];
                [e setBuffer:L.v.w_buf offset:L.v.w atIndex:7]; [e setBuffer:L.v.s_buf offset:L.v.s atIndex:8]; [e setBuffer:L.v.b_buf offset:L.v.b atIndex:9];
                [e setBuffer:b_q_raw offset:0 atIndex:10]; [e setBuffer:b_k offset:0 atIndex:11]; [e setBuffer:b_v offset:0 atIndex:12];
                [e setBytes:&qp length:sizeof(qp) atIndex:13];
                int grid_fq = mma
                    ? (((L.q.N + 31) >> 5) + ((L.k.N + 31) >> 5) + ((L.v.N + 31) >> 5))
                    : ((tot_n + rpt_fq - 1) / rpt_fq);
                [e dispatchThreadgroups:MTLSizeMake(grid_fq, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                enc_qmv(e, M, b_xn, L.q, b_q_raw, false);
                enc_qmv(e, M, b_xn, L.k, b_k,     false);
                enc_qmv(e, M, b_xn, L.v, b_v,     false);
            }
    }

    // ─── Qwen4 ───
    // Langkah 1 GatedResidual: perbarui aliran h (mode HCParams) baris r0.., lalu RMSNorm per grup → b_hn (baris 0..)
    void enc_q4_hc_in(id<MTLComputeCommandEncoder> e, int M, int r0, int mode, const BufSlice& w, int dn) {
        const size_t hcd = size_t(hc_count) * size_t(dim);
        if (q4_skip & 1) return;
        HCParams hp{M, dim, hc_count, hc_lowrank, dn, mode, rms_eps};
        set_pso(e, pso_hc_in);
        [e setBuffer:b_h offset:NSUInteger(r0) * hcd * 4 atIndex:0];
        [e setBuffer:b_x offset:NSUInteger(r0) * NSUInteger(dim) * 2 atIndex:1];
        [e setBuffer:b_hd offset:NSUInteger(r0) * NSUInteger(dn) * 2 atIndex:2];
        [e setBuffer:(b_ple_o ?: b_h) offset:(b_ple_o ? NSUInteger(r0) * hcd * 4 : 0) atIndex:3];
        [e setBuffer:w.buf offset:w.off atIndex:4];
        [e setBuffer:b_hn offset:0 atIndex:5];
        [e setBytes:&hp length:sizeof(hp) atIndex:6];
        // decode: 1024 thread (hanya hc TG, latensi); prefill: 256 (banyak TG → okupansi)
        const NSUInteger nt = std::min<NSUInteger>(M <= MAX_M ? 1024 : 256, pso_hc_in.maxTotalThreadsPerThreadgroup) & ~NSUInteger(31);
        [e dispatchThreadgroups:MTLSizeMake(hc_count, M, 1) threadsPerThreadgroup:MTLSizeMake(nt, 1, 1)];
        bar(e);
    }
    // Langkah 2..4: d = W_down·hn → a = silu(d[:lr]/hc) → u = W_up·a → b_xn = mean_s σ(u_s)·hn_s ; b_x = 0
    // sk (prefill split-K): hn per aliran (hc_in mode bit3), down = hc GEMM K = dim serentak → q4_hc_sumact.
    const BufSlice* inj_of(const QTensor* dn4) const {
        for (const auto& L : layers) {
            if (dn4 == L.hca_dn4) return &L.hca_inj;
            if (dn4 == L.hcm_dn4) return &L.hcm_inj;
        }
        return &hcx_inj;
    }
    // 1.8.5.dev7: juga untuk verifikasi spekulatif (M ≥ 2). Terukur M=8: down N=260 MMA-8 162 µs vs split 4×K2048 44 µs;
    // upmix fusi 104 µs vs act+up+mix terpisah 29 µs → jalur split (non-fusi) untuk M ≥ q4_sk_min; M=1 tetap fusi.
    // 1.8.5.dev7: di M=2 split-K justru paling lambat (93 µs per sub-layer vs down + upmix fusi 58 µs). Sapuan langkah
    // verifikasi (w16m): SK_MIN 2 → n2 25.3 ms (1.83×); 3 → 21.1 ms (1.54×); n4..n8 tetap paling cepat dengan split-K.
    // Tanpa w16m3: SK_MIN 3 → n3 31.4 ms (2.20×), 4 → 28.9 ms (2.08×) → split-K mulai M=4.
    int q4_sk_min = 4;
    bool q4_sk(int M, const QTensor* dn4) const { return q4_splitk && M >= q4_sk_min && dn4 && dn4[0].N > 0; }
    void enc_q4_hc_mix(id<MTLComputeCommandEncoder> e, int M, const QTensor& down, const QTensor& up, const QTensor* dn4 = nullptr) {
        const bool sk = q4_sk(M, dn4);
        HCParams hp{M, dim, hc_count, hc_lowrank, down.N, sk ? 8 : 0, rms_eps};
        if (sk) {
            const bool has_inj = down.N > hc_lowrank;
            if (!(q4_skip & 2)) {
                for (int s_ = 0; s_ < hc_count; ++s_) enc_qmv(e, M, b_hn, dn4[s_], b_hd4, false, s_ * M, s_ * M);
                if (has_inj) {   // serentak dengan GEMM (tanpa barrier di antaranya)
                    const BufSlice& wi = *inj_of(dn4);
                    set_pso(e, pso_hc_inj);
                    [e setBuffer:b_hn offset:0 atIndex:0]; [e setBuffer:wi.buf offset:wi.off atIndex:1];
                    [e setBuffer:b_inj offset:0 atIndex:2]; [e setBytes:&hp length:sizeof(hp) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                bar(e);
            }
            if (q4_skip & 4) return;
            set_pso(e, pso_hc_sumact2);
            [e setBuffer:b_hd4 offset:0 atIndex:0]; [e setBuffer:b_inj offset:0 atIndex:1]; [e setBuffer:b_hd offset:0 atIndex:2];
            [e setBuffer:b_hw offset:0 atIndex:3]; [e setBytes:&hp length:sizeof(hp) atIndex:4];
            [e dispatchThreads:MTLSizeMake(NSUInteger(down.N), M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            bar(e);
            enc_qmv(e, M, b_hw, up, b_hu, false);
            bar(e);
            set_pso(e, pso_hc_mix);
            [e setBuffer:b_hu offset:0 atIndex:0]; [e setBuffer:b_hn offset:0 atIndex:1];
            [e setBuffer:b_xn offset:0 atIndex:2]; [e setBuffer:b_x offset:0 atIndex:3]; [e setBytes:&hp length:sizeof(hp) atIndex:4];
            [e dispatchThreads:MTLSizeMake(dim, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            bar(e);
            return;
        }
        if (!(q4_skip & 2)) { enc_qmv(e, M, b_hn, down, b_hd, false); bar(e); }
        if (q4_skip & 4) return;
        if (q4_fuse && M <= MAX_M && hc_lowrank == 256 && hc_count <= 8 && up.bits == 4 && up.gs == 64 && up.K == 256) {
            set_pso(e, pso_hc_upmix);
            [e setBuffer:b_hd offset:0 atIndex:0];
            [e setBuffer:up.w_buf offset:up.w atIndex:1]; [e setBuffer:up.s_buf offset:up.s atIndex:2]; [e setBuffer:up.b_buf offset:up.b atIndex:3];
            [e setBuffer:b_hn offset:0 atIndex:4]; [e setBuffer:b_xn offset:0 atIndex:5]; [e setBuffer:b_x offset:0 atIndex:6];
            [e setBytes:&hp length:sizeof(hp) atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake((dim + 3) / 4, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            bar(e);
            return;
        }
        set_pso(e, pso_hc_act);
        [e setBuffer:b_hd offset:0 atIndex:0]; [e setBuffer:b_hw offset:0 atIndex:1]; [e setBytes:&hp length:sizeof(hp) atIndex:2];
        [e dispatchThreads:MTLSizeMake(hc_lowrank, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        bar(e);
        enc_qmv(e, M, b_hw, up, b_hu, false);
        bar(e);
        set_pso(e, pso_hc_mix);
        [e setBuffer:b_hu offset:0 atIndex:0]; [e setBuffer:b_hn offset:0 atIndex:1];
        [e setBuffer:b_xn offset:0 atIndex:2]; [e setBuffer:b_x offset:0 atIndex:3]; [e setBytes:&hp length:sizeof(hp) atIndex:4];
        [e dispatchThreads:MTLSizeMake(dim, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        bar(e);
    }
    // Sebelum cabang attention/DeltaNet (ffn=false) atau MoE (ffn=true) layer l. Layer 0 attention: h = embedding diulang.
    void enc_q4_pre(id<MTLComputeCommandEncoder> e, int M, int l, bool ffn) {
        const auto& L = layers[l];
        const int dn = hc_lowrank + hc_count;
        int mode = (l == 0 && !ffn) ? 2 : 1;
        if (!ffn && l == ple_layer && !(q4_skip & 8)) {
            // PLE: query = norm_query(h) (sesudah injeksi layer sebelumnya), kunci/nilai dari embedding n-gram (CPU)
            enc_q4_hc_in(e, M, 0, mode, ple_nq, dn);
            enc_qmv(e, M, b_ple_emb, ple_key, b_hu, false);
            enc_qmv(e, M, b_ple_emb, ple_val, b_ple_v, false);
            bar(e);
            HCParams hp{M, dim, hc_count, hc_lowrank, dn, 0, rms_eps};
            set_pso(e, pso_ple_gate);
            [e setBuffer:b_hu offset:0 atIndex:0]; [e setBuffer:ple_nk.buf offset:ple_nk.off atIndex:1];
            [e setBuffer:b_hn offset:0 atIndex:2]; [e setBuffer:b_ple_v offset:0 atIndex:3];
            [e setBuffer:ple_nc.buf offset:ple_nc.off atIndex:4]; [e setBuffer:b_ple_o offset:0 atIndex:5];
            [e setBuffer:b_ple_xc offset:0 atIndex:6]; [e setBytes:&hp length:sizeof(hp) atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake(hc_count, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            bar(e);
            PLEConvParams cp{M, hc_count * dim, ple_ck, ng_n};
            set_pso(e, pso_ple_conv);
            [e setBuffer:b_ple_xc offset:0 atIndex:0]; [e setBuffer:conv_states[l] offset:ple_st_off atIndex:1];
            [e setBuffer:ple_cw.buf offset:ple_cw.off atIndex:2]; [e setBuffer:b_ple_o offset:0 atIndex:3];
            [e setBytes:&cp length:sizeof(cp) atIndex:4];
            [e dispatchThreads:MTLSizeMake(NSUInteger(hc_count * dim), M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            bar(e);
            if (!q4_spec_step) {   // verifikasi spekulatif: state di-commit nanti dengan n_acc baris (enc_commit_deltanet)
                set_pso(e, pso_ple_state);
                [e setBuffer:b_ple_xc offset:0 atIndex:0]; [e setBuffer:conv_states[l] offset:ple_st_off atIndex:1];
                [e setBytes:&cp length:sizeof(cp) atIndex:2];
                [e dispatchThreads:MTLSizeMake(NSUInteger(hc_count * dim), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            mode = 4;   // h += keluaran PLE (injeksi sudah dilakukan di atas)
        }
        const QTensor* dn4 = ffn ? L.hcm_dn4 : L.hca_dn4;
        enc_q4_hc_in(e, M, 0, mode | (q4_sk(M, dn4) ? 8 : 0), ffn ? L.hcm_norm : L.hca_norm, dn);
        enc_q4_hc_mix(e, M, ffn ? L.hcm_down : L.hca_down, ffn ? L.hcm_up : L.hca_up, dn4);
    }
    // BIHABA_Q4_MB=1 (--ids-gen): waktu GPU tiap komponen Qwen4 terisolasi, M = 1 dan 512 (isi buffer apa adanya).
    void q4_microbench() {
        const RepRowsParams rp{};
        (void)rp;
        const auto& L = layers[0];
        const int dn = hc_lowrank + hc_count;
        int Mp = 512;   // BIHABA_Q4_MB_M: M prefill (pakai panjang chunk prefill terakhir agar routing b_top_ids nyata)
        if (const char* v = getenv("BIHABA_Q4_MB_M")) Mp = std::max(2, std::min(MAX_P, atoi(v)));   // 2..8 = verifikasi spekulatif
        for (int M : {1, Mp}) {
            auto tm = [&](auto&& fn) {
                double best = 1e30;
                for (int t = 0; t < 4; ++t) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    for (int r = 0; r < 10; ++r) { fn(e); bar(e); }
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    if (t > 0) best = std::min(best, (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / 10);
                }
                return best;
            };
            const bool fz = q4_fuse;
            printf("▸ Qwen4 microbench M=%d (µs GPU per panggilan; ×81 per token/chunk):\n", M);
            printf("   hc_in            %8.1f\n", tm([&](id<MTLComputeCommandEncoder> e) { enc_q4_hc_in(e, M, 0, 1, L.hca_norm, dn); }));
            printf("   down (N=%d)     %8.1f\n", L.hca_down.N, tm([&](id<MTLComputeCommandEncoder> e) { enc_qmv(e, M, b_hn, L.hca_down, b_hd, false); }));
            if (q4_sk(M, L.hca_dn4))
                printf("   down split-K     %8.1f  (+ sumact+up+mix)\n", tm([&](id<MTLComputeCommandEncoder> e) { enc_q4_hc_mix(e, M, L.hca_down, L.hca_up, L.hca_dn4); }));
            q4_fuse = false;
            printf("   act+up+mix       %8.1f\n", tm([&](id<MTLComputeCommandEncoder> e) { q4_skip |= 2; enc_q4_hc_mix(e, M, L.hca_down, L.hca_up); q4_skip &= ~2; }));
            printf("     up saja        %8.1f\n", tm([&](id<MTLComputeCommandEncoder> e) { enc_qmv(e, M, b_hw, L.hca_up, b_hu, false); }));
            q4_fuse = fz;
            if (M <= MAX_M)
                printf("   upmix (fusi)     %8.1f\n", tm([&](id<MTLComputeCommandEncoder> e) { q4_skip |= 2; enc_q4_hc_mix(e, M, L.hca_down, L.hca_up); q4_skip &= ~2; }));
            if (M > 1 && M <= MAX_M) {   // verifikasi spekulatif: komponen per layer untuk M kecil
                if (L.hca_dn4[0].N > 0)
                    printf("   down split 4×K2048 %6.1f  (alternatif, + inj)\n", tm([&](id<MTLComputeCommandEncoder> e) {
                        for (int s_ = 0; s_ < hc_count; ++s_) enc_qmv(e, M, b_hn, L.hca_dn4[s_], b_hd4, false, s_ * M, s_ * M);
                    }));
                printf("   layer attn utuh  %8.1f  (HC + attention/DeltaNet, layer 0 = DeltaNet)\n", tm([&](id<MTLComputeCommandEncoder> e) { enc_layer_attn(e, M, 0, 64, false); }));
                int la = 3; for (int l2 = 0; l2 < n_layers; ++l2) if (layers[l2].type == 1) { la = l2; break; }
                printf("   layer attn full  %8.1f  (layer %d)\n", tm([&](id<MTLComputeCommandEncoder> e) { enc_layer_attn(e, M, la, 64, false); }), la);
            }
            printf("   router BF16      %8.1f\n", tm([&](id<MTLComputeCommandEncoder> e) { enc_qmv(e, M, b_xn, L.router, b_router_f, false); }));
            // 1.8.5.dev7: diagnosis GEMM (N=260 vs 256, split-K, 4-bit vs padat BF16) → inject terpisah (q4_hc_inj); lihat CHANGELOG
            if (M > MAX_M && is_moe && moe_group == 2 && pso_moe_sw_t16) {   // prefill MoE: routing nyata dari prefill terakhir
                const auto& Lm = layers[n_layers - 1];
                const bool dense_tiles = moe_t32_force == 1 || (moe_t32_force < 0 && M * top_k >= 32 * num_experts);
                const bool t32 = moe_t32 && dense_tiles;
                TopKParams gp{M, num_experts, top_k};
                auto grp = [&](id<MTLComputeCommandEncoder> e) {
                    set_pso(e, t32 ? pso_moe_group32 : pso_moe_group);
                    [e setBuffer:b_top_ids offset:0 atIndex:0]; [e setBuffer:b_g_cnt offset:0 atIndex:1];
                    [e setBuffer:b_g_off offset:0 atIndex:2];   [e setBuffer:b_g_pairs offset:0 atIndex:3];
                    [e setBytes:&gp length:sizeof(gp) atIndex:4]; [e setBuffer:b_g_tiles offset:0 atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(512, (t32 ? pso_moe_group32 : pso_moe_group).maxTotalThreadsPerThreadgroup), 1, 1)];
                };
                MoEProjParams swp{M, Lm.moe_gp.K, Lm.moe_gp.N, top_k, Lm.moe_gp.gs_shift, Lm.moe_gp.stride_w, Lm.moe_gp.stride_s};
                MoEProjParams dnp{M, Lm.moe_dp.K, Lm.moe_dp.N, top_k, Lm.moe_dp.gs_shift, Lm.moe_dp.stride_w, Lm.moe_dp.stride_s};
                const int tsz = t32 ? 32 : 16;
                const NSUInteger max_tiles = NSUInteger((M * top_k + tsz - 1) / tsz + num_experts);
                const NSUInteger tthr = t32 ? 128 : 64;
                auto sw = [&](id<MTLComputeCommandEncoder> e) {
                    set_pso(e, t32 ? pso_moe_sw_t32 : pso_moe_sw_t16);
                    [e setBuffer:b_xn offset:0 atIndex:0]; [e setBuffer:b_g_cnt offset:0 atIndex:1];
                    [e setBuffer:b_g_off offset:0 atIndex:2]; [e setBuffer:b_g_pairs offset:0 atIndex:3]; [e setBuffer:b_g_tiles offset:0 atIndex:4];
                    [e setBuffer:Lm.moe_gp.w_buf offset:Lm.moe_gp.w atIndex:5]; [e setBuffer:Lm.moe_gp.s_buf offset:Lm.moe_gp.s atIndex:6]; [e setBuffer:Lm.moe_gp.b_buf offset:Lm.moe_gp.b atIndex:7];
                    [e setBuffer:Lm.moe_up.w_buf offset:Lm.moe_up.w atIndex:8]; [e setBuffer:Lm.moe_up.s_buf offset:Lm.moe_up.s atIndex:9]; [e setBuffer:Lm.moe_up.b_buf offset:Lm.moe_up.b atIndex:10];
                    [e setBuffer:b_moe_h offset:0 atIndex:11]; [e setBytes:&swp length:sizeof(swp) atIndex:12];
                    [e dispatchThreadgroups:MTLSizeMake((Lm.moe_gp.N + 31) / 32, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(tthr, 1, 1)];
                };
                auto dn = [&](id<MTLComputeCommandEncoder> e) {
                    set_pso(e, t32 ? pso_moe_dn_t32 : pso_moe_dn_t16);
                    [e setBuffer:b_moe_h offset:0 atIndex:0]; [e setBuffer:b_g_cnt offset:0 atIndex:1];
                    [e setBuffer:b_g_off offset:0 atIndex:2]; [e setBuffer:b_g_pairs offset:0 atIndex:3]; [e setBuffer:b_g_tiles offset:0 atIndex:4];
                    [e setBuffer:Lm.moe_dp.w_buf offset:Lm.moe_dp.w atIndex:5]; [e setBuffer:Lm.moe_dp.s_buf offset:Lm.moe_dp.s atIndex:6]; [e setBuffer:Lm.moe_dp.b_buf offset:Lm.moe_dp.b atIndex:7];
                    [e setBuffer:b_moe_out offset:0 atIndex:8]; [e setBytes:&dnp length:sizeof(dnp) atIndex:9];
                    [e dispatchThreadgroups:MTLSizeMake((Lm.moe_dp.N + 31) / 32, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(tthr, 1, 1)];
                };
                const double fsw = 2.0 * 2.0 * double(M) * top_k * Lm.moe_gp.K * Lm.moe_gp.N;   // gate + up
                const double fdn = 2.0 * double(M) * top_k * Lm.moe_dp.K * Lm.moe_dp.N;
                printf("   ── MoE prefill (routing nyata layer terakhir, ubin %d) ──\n", tsz);
                {   // sebaran routing: berapa expert terpakai, seberapa timpang, berapa ubin (menentukan biaya dekuantisasi)
                    std::vector<int> cnt(size_t(num_experts), 0);
                    const int32_t* ti = (const int32_t*)[b_top_ids contents];
                    for (int i = 0; i < M * top_k; ++i) if (ti[i] >= 0 && ti[i] < num_experts) cnt[size_t(ti[i])]++;
                    int used = 0, mx = 0, t8 = 0, t16 = 0, t32 = 0, le2 = 0, le4 = 0, le8 = 0;
                    for (int c : cnt) {
                        if (!c) continue;
                        used++; mx = std::max(mx, c); t8 += (c + 7) / 8; t16 += (c + 15) / 16; t32 += (c + 31) / 32;
                        le2 += c <= 2; le4 += c <= 4; le8 += c <= 8;
                    }
                    printf("   routing: %d pasangan → %d/%d expert terpakai, maks %d token/expert | expert ≤2: %d, ≤4: %d, ≤8: %d | ubin t8 %d, t16 %d (isi %.0f%%), t32 %d\n",
                           M * top_k, used, num_experts, mx, le2, le4, le8, t8, t16, 100.0 * M * top_k / std::max(1, 16 * t16), t32);
                }
                printf("   moe_group (1 TG)       %8.1f µs\n", tm(grp));
                printf("   moe_group paralel      %8.1f µs\n", tm([&](id<MTLComputeCommandEncoder> e) { enc_moe_group(e, M, t32); }));
                double us = tm(sw);
                printf("   expert gate+up         %8.1f µs  %5.2f TFLOPS\n", us, fsw / (us * 1e6));
                us = tm(dn);
                printf("   expert down            %8.1f µs  %5.2f TFLOPS\n", us, fdn / (us * 1e6));
                if (t32 && pso_moe_sw_n64 && pso_moe_dn_n64) {
                    us = tm([&](id<MTLComputeCommandEncoder> e) {
                        set_pso(e, pso_moe_sw_n64);
                        [e setBuffer:b_xn offset:0 atIndex:0]; [e setBuffer:b_g_cnt offset:0 atIndex:1];
                        [e setBuffer:b_g_off offset:0 atIndex:2]; [e setBuffer:b_g_pairs offset:0 atIndex:3]; [e setBuffer:b_g_tiles offset:0 atIndex:4];
                        [e setBuffer:Lm.moe_gp.w_buf offset:Lm.moe_gp.w atIndex:5]; [e setBuffer:Lm.moe_gp.s_buf offset:Lm.moe_gp.s atIndex:6]; [e setBuffer:Lm.moe_gp.b_buf offset:Lm.moe_gp.b atIndex:7];
                        [e setBuffer:Lm.moe_up.w_buf offset:Lm.moe_up.w atIndex:8]; [e setBuffer:Lm.moe_up.s_buf offset:Lm.moe_up.s atIndex:9]; [e setBuffer:Lm.moe_up.b_buf offset:Lm.moe_up.b atIndex:10];
                        [e setBuffer:b_moe_h offset:0 atIndex:11]; [e setBytes:&swp length:sizeof(swp) atIndex:12];
                        [e dispatchThreadgroups:MTLSizeMake((Lm.moe_gp.N + 63) / 64, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    });
                    printf("   expert gate+up n64     %8.1f µs  %5.2f TFLOPS\n", us, fsw / (us * 1e6));
                    us = tm([&](id<MTLComputeCommandEncoder> e) {
                        set_pso(e, pso_moe_dn_n64);
                        [e setBuffer:b_moe_h offset:0 atIndex:0]; [e setBuffer:b_g_cnt offset:0 atIndex:1];
                        [e setBuffer:b_g_off offset:0 atIndex:2]; [e setBuffer:b_g_pairs offset:0 atIndex:3]; [e setBuffer:b_g_tiles offset:0 atIndex:4];
                        [e setBuffer:Lm.moe_dp.w_buf offset:Lm.moe_dp.w atIndex:5]; [e setBuffer:Lm.moe_dp.s_buf offset:Lm.moe_dp.s atIndex:6]; [e setBuffer:Lm.moe_dp.b_buf offset:Lm.moe_dp.b atIndex:7];
                        [e setBuffer:b_moe_out offset:0 atIndex:8]; [e setBytes:&dnp length:sizeof(dnp) atIndex:9];
                        [e dispatchThreadgroups:MTLSizeMake((Lm.moe_dp.N + 63) / 64, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    });
                    printf("   expert down n64        %8.1f µs  %5.2f TFLOPS\n", us, fdn / (us * 1e6));
                }
                us = tm([&](id<MTLComputeCommandEncoder> e) { enc_swiglu(e, M, b_xn, Lm.sh_gp, Lm.sh_up, b_sh_h); });
                printf("   shared gate+up         %8.1f µs  %5.2f TFLOPS\n", us, 4.0 * M * Lm.sh_gp.K * Lm.sh_gp.N / (us * 1e6));
                us = tm([&](id<MTLComputeCommandEncoder> e) { enc_qmv(e, M, b_sh_h, Lm.sh_dp, b_sh_out, false); });
                printf("   shared down            %8.1f µs  %5.2f TFLOPS\n", us, 2.0 * M * Lm.sh_dp.K * Lm.sh_dp.N / (us * 1e6));
                us = tm([&](id<MTLComputeCommandEncoder> e) {
                    TopKParams tp{M, num_experts, top_k};
                    set_pso(e, pso_topk_f32);
                    [e setBuffer:b_router_f offset:0 atIndex:0]; [e setBuffer:b_sh_gl offset:0 atIndex:1];
                    [e setBuffer:b_top_ids offset:0 atIndex:2];  [e setBuffer:b_top_w offset:0 atIndex:3];
                    [e setBuffer:b_sh_g offset:0 atIndex:4];     [e setBytes:&tp length:sizeof(tp) atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                });
                printf("   topk (router f32)      %8.1f µs\n", us);
                us = tm([&](id<MTLComputeCommandEncoder> e) {
                    TopKParams cp{M, dim >> 2, top_k};
                    set_pso(e, pso_combine);
                    [e setBuffer:b_moe_out offset:0 atIndex:0]; [e setBuffer:b_top_w offset:0 atIndex:1];
                    [e setBuffer:b_sh_out offset:0 atIndex:2];  [e setBuffer:b_sh_g offset:0 atIndex:3];
                    [e setBuffer:b_hu offset:0 atIndex:4];      [e setBytes:&cp length:sizeof(cp) atIndex:5];
                    [e dispatchThreads:MTLSizeMake(dim >> 2, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                });
                printf("   combine                %8.1f µs\n", us);
            }
            // BIHABA_Q4_MB_POS = posisi chunk prefill terakhir (mis. 6144 untuk prompt 8192, chunk 2048): attention QSA
            if (M > MAX_M && qsa && getenv("BIHABA_Q4_MB_POS")) {
                const int qpos = atoi(getenv("BIHABA_Q4_MB_POS"));
                int la = -1;
                for (int l2 = n_layers - 1; l2 >= 0; --l2) if (layers[l2].type == 1) { la = l2; break; }
                if (la >= 0 && qpos + M <= max_seq && qpos + M > qsa_budget) {
                    const int kend = qpos + M, qw = qsa_words;
                    // statistik bitmask (chunk terakhir prefill nyata; baris 0 mungkin tertimpa decode)
                    const uint32_t* mk = (const uint32_t*)[b_imask contents];
                    double sel = 0; long tiles_on = 0, tiles_all = 0;
                    for (int m = 1; m < M; ++m) for (int w = 0; w < qw; ++w) sel += __builtin_popcount(mk[size_t(m) * qw + w]);
                    for (int g = 0; g < M; g += 32) {
                        const int kg = std::min(kend, qpos + std::min(M, g + 32));
                        for (int k0 = 0; k0 < kg; k0 += 16) {
                            uint32_t u = 0;
                            for (int m = std::max(g, 1); m < std::min(M, g + 32); ++m) u |= mk[size_t(m) * qw + (k0 >> 7)];
                            tiles_all++;
                            if ((u >> ((k0 >> 2) & 31)) & 0xFu) tiles_on++;
                        }
                    }
                    printf("   ── QSA prefill: chunk %d query di posisi %d..%d, layer %d ──\n", M, qpos, kend - 1, la);
                    printf("   blok terpilih/query     %8.1f (dari ±%d blok)\n", sel / double(M - 1), (qpos + M / 2) / qsa_r);
                    printf("   ubin dihitung           %8.1f %%  (gabungan 32 query, ubin 16 kunci)\n", 100.0 * double(tiles_on) / double(std::max(tiles_all, 1L)));
                    GQA256Params gp{M, n_heads, n_kv_heads, qpos, max_seq};
                    auto att = [&](id<MTLComputePipelineState> ps, bool msk) {
                        return tm([&](id<MTLComputeCommandEncoder> e) {
                            set_pso(e, ps);
                            [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_gate offset:0 atIndex:1];
                            [e setBuffer:k_caches[la] offset:0 atIndex:2]; [e setBuffer:v_caches[la] offset:0 atIndex:3];
                            [e setBuffer:b_att offset:0 atIndex:4]; [e setBytes:&gp length:sizeof(gp) atIndex:5];
                            if (msk) { [e setBuffer:b_imask offset:0 atIndex:6]; [e setBytes:&qw length:sizeof(qw) atIndex:7]; }
                            [e dispatchThreadgroups:MTLSizeMake((M + 31) / 32, n_heads, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                        });
                    };
                    const double fl = 4.0 * double(n_heads) * 256.0 * double(M) * (double(qpos) + M / 2.0);   // causal padat
                    double us;
                    if (pso_qsa_pf_w) { us = att(pso_qsa_pf_w, true); printf("   attn QSA (_w_pf + mask) %8.1f µs  (×10 layer)\n", us); }
                    if (pso_qsa_gather) {
                        IdxParams ipl{M, qpos, qsa_nh, qsa_hd, rope_dim / 2, max_seq, qsa_r, n_kv_heads * max_seq, kend / qsa_r, 0, qsa_words, 1, rms_eps};
                        {   id<MTLCommandBuffer> cb = [queue commandBuffer];
                            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                            set_pso(e, pso_idx_list);
                            [e setBuffer:b_imask offset:0 atIndex:0]; [e setBuffer:b_ilist offset:0 atIndex:1]; [e setBuffer:b_icnt offset:0 atIndex:2];
                            [e setBytes:&ipl length:sizeof(ipl) atIndex:3]; [e setBytes:&qsa_lcap length:sizeof(qsa_lcap) atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [e endEncoding]; [cb commit]; [cb waitUntilCompleted]; }
                        us = tm([&](id<MTLComputeCommandEncoder> e) {
                            set_pso(e, pso_qsa_gather);
                            [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_gate offset:0 atIndex:1];
                            [e setBuffer:k_caches[la] offset:0 atIndex:2]; [e setBuffer:v_caches[la] offset:0 atIndex:3];
                            [e setBuffer:b_att offset:0 atIndex:4]; [e setBytes:&gp length:sizeof(gp) atIndex:5];
                            [e setBuffer:b_ilist offset:0 atIndex:6]; [e setBuffer:b_icnt offset:0 atIndex:7]; [e setBytes:&qsa_lcap length:sizeof(qsa_lcap) atIndex:8];
                            [e dispatchThreadgroups:MTLSizeMake(M, n_kv_heads, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        });
                        printf("   attn QSA gather         %8.1f µs\n", us);
                    }
                    id<MTLComputePipelineState> dps = pso_pf_w_pre ?: pso_pf_w;
                    if (dps) { us = att(dps, false); printf("   attn padat produksi     %8.1f µs  %5.2f TFLOPS (rujukan, tanpa seleksi)\n", us, fl / (us * 1e6)); }
                    IdxParams ip{M, qpos, qsa_nh, qsa_hd, rope_dim / 2, max_seq, qsa_r, n_kv_heads * max_seq, kend / qsa_r, 0, qsa_words, 1, rms_eps};
                    ip.k = std::min(qsa_budget / qsa_r, ip.nb);
                    us = tm([&](id<MTLComputeCommandEncoder> e) {
                        set_pso(e, pso_idx_score);
                        [e setBuffer:k_caches[la] offset:0 atIndex:0]; [e setBuffer:b_iq offset:0 atIndex:1]; [e setBuffer:b_isc offset:0 atIndex:2];
                        [e setBytes:&ip length:sizeof(ip) atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake((ip.nb + 31) / 32, (M + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    });
                    printf("   indexer skor            %8.1f µs\n", us);
                    if (pso_idx_score_mma) {
                        us = tm([&](id<MTLComputeCommandEncoder> e) {
                            set_pso(e, pso_idx_score_mma);
                            [e setBuffer:k_caches[la] offset:0 atIndex:0]; [e setBuffer:b_iq offset:0 atIndex:1]; [e setBuffer:b_isc offset:0 atIndex:2];
                            [e setBytes:&ip length:sizeof(ip) atIndex:3];
                            [e dispatchThreadgroups:MTLSizeMake((ip.nb + 63) / 64, (M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        });
                        printf("   indexer skor MMA        %8.1f µs\n", us);
                    }
                    us = tm([&](id<MTLComputeCommandEncoder> e) {
                        set_pso(e, pso_idx_topk);
                        [e setBuffer:b_isc offset:0 atIndex:0]; [e setBuffer:b_imask offset:0 atIndex:1]; [e setBytes:&ip length:sizeof(ip) atIndex:2];
                        [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    });
                    printf("   indexer top-k           %8.1f µs\n", us);
                }
            }
            printf("   layer ffn utuh   %8.1f  (HC + MoE)\n", tm([&](id<MTLComputeCommandEncoder> e) { enc_layer_ffn(e, M, 0); }));
        }
    }

    // Embedding n-gram PLE di CPU (16 baris acak dari tabel ±11 GB 4-bit per token; ter-mmap, zero-copy) → b_ple_emb.
    // Hash = _ngram_tokens + splitmix64 (layers.py NGramEmbedding); riwayat 2 token disimpan sebagai token ^ eos (nol = EOS).
    void q4_ple_embed(const int32_t* ids, int M, bool commit = true) {
        int32_t* hist = (int32_t*)((uint8_t*)[conv_states[ple_layer] contents] + ple_hist_off);
        const int n = ng_n, nh = (n - 1) * ng_hp, hd = ng_hd;
        const int64_t eos = ng_eos;
        int64_t prev[8];
        for (int i = 0; i < n - 1; ++i) prev[i] = int64_t(hist[i] ^ ng_eos);   // prev[n−2] = token terakhir
        uint16_t* out = (uint16_t*)[b_ple_emb contents];
        const int words = hd / 8, groups = hd / 64;
        for (int m = 0; m < M; ++m) {
            int64_t tok[8];
            tok[0] = ids[m];
            tok[1] = prev[n - 2];
            for (int sft = 2; sft < n; ++sft) tok[sft] = (tok[sft - 1] == eos) ? eos : prev[n - 1 - sft];
            uint64_t mixed = uint64_t(tok[0]) * ng_mult[0];
            for (int sft = 1; sft < n; ++sft) {
                mixed ^= uint64_t(tok[sft]) * ng_mult[sft];
                for (int j = 0; j < ng_hp; ++j) {
                    const int h = (sft - 1) * ng_hp + j;
                    const NgTab& t = ng_tabs[size_t(h)];
                    const uint64_t row = mixed % t.rows;
                    const uint32_t* wr = t.w + row * uint64_t(words);
                    uint16_t* o = out + size_t(m) * size_t(ple_dim) + size_t(h) * size_t(hd);
                    for (int g = 0; g < groups; ++g) {
                        const uint16_t sr = t.s[row * uint64_t(groups) + uint64_t(g)], br = t.b[row * uint64_t(groups) + uint64_t(g)];
                        const float sc = t.sbf ? bf16_to_f32(sr) : f16_bits_to_f32(sr);
                        const float bi = t.bbf ? bf16_to_f32(br) : f16_bits_to_f32(br);
                        for (int k = g * 64; k < g * 64 + 64; ++k) {
                            const uint32_t q = (wr[k >> 3] >> (4 * (k & 7))) & 15u;
                            o[k] = f32_to_f16_bits(bf16_to_f32(f32_to_bf16_bits(fmaf(float(q), sc, bi))));
                        }
                    }
                }
            }
            (void)nh;
            for (int i = 0; i < n - 2; ++i) prev[i] = prev[i + 1];
            prev[n - 2] = ids[m];
        }
        if (commit) for (int i = 0; i < n - 1; ++i) hist[i] = int32_t(prev[i]) ^ ng_eos;
        else q4_spec_ids.assign(ids, ids + M);
    }
    // Commit riwayat n-gram dengan n token pertama langkah verifikasi (CPU; sebelum embedding langkah berikutnya).
    void q4_commit_hist(int n_acc) {
        if (!q4 || ple_layer < 0 || n_acc <= 0 || q4_spec_ids.empty()) return;
        int32_t* hist = (int32_t*)((uint8_t*)[conv_states[ple_layer] contents] + ple_hist_off);
        const int n = ng_n;
        int64_t prev[8];
        for (int i = 0; i < n - 1; ++i) prev[i] = int64_t(hist[i] ^ ng_eos);
        for (int m = 0; m < std::min(n_acc, int(q4_spec_ids.size())); ++m) {
            for (int i = 0; i < n - 2; ++i) prev[i] = prev[i + 1];
            prev[n - 2] = q4_spec_ids[size_t(m)];
        }
        for (int i = 0; i < n - 1; ++i) hist[i] = int32_t(prev[i]) ^ ng_eos;
        q4_spec_ids.clear();
    }

    void enc_layer_attn(id<MTLComputeCommandEncoder> e, int M, int l, int pos, bool prefill = false) {
        const auto& L = layers[l];
        if (q4) enc_q4_pre(e, M, l, false);
        else {
        NormParams np{dim, rms_eps};
        set_pso(e, pso_rms);
        [e setBuffer:b_x offset:0 atIndex:0]; [e setBuffer:L.in_norm.buf offset:L.in_norm.off atIndex:1];
        [e setBuffer:b_xn offset:0 atIndex:2]; [e setBytes:&np length:sizeof(np) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bar(e);
        }

        if (L.type == 0) {
            enc_dn_inproj(e, M, l);
            bar(e);

            Conv1dParams cp{M, qkv_lin_dim, conv_k};
            if (prefill && M > 1) {
                set_pso(e, pso_conv1d_prefill);
                [e setBuffer:b_qkv offset:0 atIndex:0]; [e setBuffer:conv_states[l] offset:0 atIndex:1];
                [e setBuffer:L.conv_w.buf offset:L.conv_w.off atIndex:2]; [e setBytes:&cp length:sizeof(cp) atIndex:3];
                [e dispatchThreads:MTLSizeMake(qkv_lin_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (M == 1 && pipe_pp) {   // decode berpipa: state lama tetap utuh, state baru ke conv_alt
                set_pso(e, pso_conv1d_m1_pp);
                [e setBuffer:b_qkv offset:0 atIndex:0]; [e setBuffer:conv_states[l] offset:0 atIndex:1];
                [e setBuffer:L.conv_w.buf offset:L.conv_w.off atIndex:2]; [e setBytes:&cp length:sizeof(cp) atIndex:3];
                [e setBuffer:conv_alt[l] offset:0 atIndex:4];
                [e dispatchThreads:MTLSizeMake(qkv_lin_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (M == 1) {
                set_pso(e, pso_conv1d_m1);
                [e setBuffer:b_qkv offset:0 atIndex:0]; [e setBuffer:conv_states[l] offset:0 atIndex:1];
                [e setBuffer:L.conv_w.buf offset:L.conv_w.off atIndex:2]; [e setBytes:&cp length:sizeof(cp) atIndex:3];
                [e dispatchThreads:MTLSizeMake(qkv_lin_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                set_pso(e, pso_conv1d_spec);
                [e setBuffer:b_qkv offset:0 atIndex:0]; [e setBuffer:conv_states[l] offset:0 atIndex:1];
                [e setBuffer:L.conv_w.buf offset:L.conv_w.off atIndex:2]; [e setBuffer:conv_hist[l] offset:0 atIndex:3];
                [e setBytes:&cp length:sizeof(cp) atIndex:4];
                [e dispatchThreads:MTLSizeMake(qkv_lin_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            bar(e);

            DeltaNetParams dp{M, lin_kh, lin_vh, lin_khd, lin_vhd, rms_eps};
            const bool scan = dn_scan && prefill && M > 1 && pso_dn_pf_scan && b_dn_y && lin_khd == 128 && lin_vhd <= 128
                              && (lin_vhd % 4) == 0 && lin_kh > 0 && (lin_vh % lin_kh) == 0 && (lin_vh / lin_kh) <= 128;
            if (scan) {
                set_pso(e, pso_dn_pf_prep);
                [e setBuffer:b_qkv offset:0 atIndex:0]; [e setBuffer:b_a offset:0 atIndex:1]; [e setBuffer:b_b offset:0 atIndex:2];
                [e setBuffer:L.A_log.buf offset:L.A_log.off atIndex:3]; [e setBuffer:L.dt_bias.buf offset:L.dt_bias.off atIndex:4];
                [e setBuffer:b_dn_qn offset:0 atIndex:5]; [e setBuffer:b_dn_kn offset:0 atIndex:6];
                [e setBuffer:b_dn_dec offset:0 atIndex:7]; [e setBuffer:b_dn_bet offset:0 atIndex:8]; [e setBytes:&dp length:sizeof(dp) atIndex:9];
                [e dispatchThreadgroups:MTLSizeMake(lin_kh, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                bar(e);
                set_pso(e, pso_dn_pf_scan);
                [e setBuffer:b_qkv offset:0 atIndex:0]; [e setBuffer:b_dn_qn offset:0 atIndex:1]; [e setBuffer:b_dn_kn offset:0 atIndex:2];
                [e setBuffer:b_dn_dec offset:0 atIndex:3]; [e setBuffer:b_dn_bet offset:0 atIndex:4];
                [e setBuffer:dn_states[l] offset:0 atIndex:5]; [e setBuffer:b_dn_y offset:0 atIndex:6]; [e setBytes:&dp length:sizeof(dp) atIndex:7];
                [e dispatchThreadgroups:MTLSizeMake((lin_vh * lin_vhd + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                bar(e);
                set_pso(e, pso_dn_pf_gate);
                [e setBuffer:b_dn_y offset:0 atIndex:0]; [e setBuffer:b_z offset:0 atIndex:1];
                [e setBuffer:L.dn_norm.buf offset:L.dn_norm.off atIndex:2]; [e setBuffer:b_dn_out offset:0 atIndex:3];
                [e setBytes:&dp length:sizeof(dp) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(lin_vh, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (M == 1 && pipe_pp) {   // decode berpipa: baca dn_states, tulis dn_alt (buffer 10)
                set_pso(e, pso_dn_m1_pp);
                [e setBuffer:b_qkv offset:0 atIndex:0]; [e setBuffer:b_z offset:0 atIndex:1];
                [e setBuffer:b_a offset:0 atIndex:2];   [e setBuffer:b_b offset:0 atIndex:3];
                [e setBuffer:L.A_log.buf offset:L.A_log.off atIndex:4]; [e setBuffer:L.dt_bias.buf offset:L.dt_bias.off atIndex:5];
                [e setBuffer:L.dn_norm.buf offset:L.dn_norm.off atIndex:6]; [e setBuffer:dn_states[l] offset:0 atIndex:7];
                [e setBuffer:b_dn_out offset:0 atIndex:8]; [e setBytes:&dp length:sizeof(dp) atIndex:9];
                [e setBuffer:dn_alt[l] offset:0 atIndex:10];
                [e dispatchThreadgroups:MTLSizeMake(lin_vh, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (M == 1 || prefill) {
                set_pso(e, (M == 1 ? pso_dn_m1 : pso_dn_prefill));
                [e setBuffer:b_qkv offset:0 atIndex:0]; [e setBuffer:b_z offset:0 atIndex:1];
                [e setBuffer:b_a offset:0 atIndex:2];   [e setBuffer:b_b offset:0 atIndex:3];
                [e setBuffer:L.A_log.buf offset:L.A_log.off atIndex:4]; [e setBuffer:L.dt_bias.buf offset:L.dt_bias.off atIndex:5];
                [e setBuffer:L.dn_norm.buf offset:L.dn_norm.off atIndex:6]; [e setBuffer:dn_states[l] offset:0 atIndex:7];
                [e setBuffer:b_dn_out offset:0 atIndex:8]; [e setBytes:&dp length:sizeof(dp) atIndex:9];
                [e dispatchThreadgroups:MTLSizeMake(lin_vh, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                set_pso(e, pso_dn_spec);
                [e setBuffer:b_qkv offset:0 atIndex:0]; [e setBuffer:b_z offset:0 atIndex:1];
                [e setBuffer:b_a offset:0 atIndex:2];   [e setBuffer:b_b offset:0 atIndex:3];
                [e setBuffer:L.A_log.buf offset:L.A_log.off atIndex:4]; [e setBuffer:L.dt_bias.buf offset:L.dt_bias.off atIndex:5];
                [e setBuffer:L.dn_norm.buf offset:L.dn_norm.off atIndex:6]; [e setBuffer:dn_states[l] offset:0 atIndex:7];
                [e setBuffer:b_dn_out offset:0 atIndex:8];
                [e setBuffer:dn_hist_k[l] offset:0 atIndex:9]; [e setBuffer:dn_hist_d[l] offset:0 atIndex:10];
                [e setBuffer:dn_hist_dec[l] offset:0 atIndex:11];
                [e setBytes:&dp length:sizeof(dp) atIndex:12];
                [e dispatchThreadgroups:MTLSizeMake(lin_vh, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            bar(e);

            enc_qmv(e, M, b_dn_out, L.out_p, b_x, true);
            bar(e);
        } else {
            enc_full_qkv(e, M, l);
            const bool qsa_on = qsa && L.idx_qk.N > 0;
            const bool qsa_act = qsa_on && pos + M > qsa_budget;   // mlx-lm: seleksi hanya bila KV > budget
            IdxParams ip{M, pos, qsa_nh, qsa_hd, rope_dim / 2, max_seq, qsa_r, n_kv_heads * max_seq,
                         (pos + M) / qsa_r, 0, qsa_words, qsa_act ? 1 : 0, rms_eps};
            ip.k = std::min(qsa_budget / qsa_r, ip.nb);
            if (cur_mrope && b_ipos) { ip.mrope = 1; ip.mr_hlim = mr_hlim; ip.mr_wlim = mr_wlim; }
            id<MTLBuffer> ipb = b_ipos ?: b_iq;
            if (qsa_on) enc_qmv(e, M, b_xn, L.idx_qk, b_iqk, false);   // serentak dengan proyeksi q/k/v
            bar(e);
            if (qsa_on && M == 1) {   // decode: satu kernel, serentak dengan qk_rope di bawah (tanpa barrier sendiri)
                set_pso(e, pso_idx_dec);
                [e setBuffer:b_iqk offset:0 atIndex:0]; [e setBuffer:k_caches[l] offset:0 atIndex:1]; [e setBuffer:b_iq offset:0 atIndex:2];
                [e setBuffer:L.idx_qn.buf offset:L.idx_qn.off atIndex:3]; [e setBuffer:L.idx_kn.buf offset:L.idx_kn.off atIndex:4];
                [e setBuffer:cos_s.buf offset:cos_s.off atIndex:5]; [e setBuffer:sin_s.buf offset:sin_s.off atIndex:6];
                [e setBytes:&ip length:sizeof(ip) atIndex:7]; [e setBuffer:ipb offset:0 atIndex:8];
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(qsa_hd, 1, 1)];
            } else if (qsa_on) {
                set_pso(e, pso_idx_prep);
                [e setBuffer:b_iqk offset:0 atIndex:0]; [e setBuffer:k_caches[l] offset:0 atIndex:1]; [e setBuffer:b_iq offset:0 atIndex:2];
                [e setBuffer:L.idx_qn.buf offset:L.idx_qn.off atIndex:3];
                [e setBuffer:cos_s.buf offset:cos_s.off atIndex:4]; [e setBuffer:sin_s.buf offset:sin_s.off atIndex:5];
                [e setBytes:&ip length:sizeof(ip) atIndex:6]; [e setBuffer:ipb offset:0 atIndex:7];
                [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(qsa_hd, 1, 1)];
                bar(e);
                set_pso(e, pso_idx_block);
                [e setBuffer:k_caches[l] offset:0 atIndex:0]; [e setBuffer:L.idx_kn.buf offset:L.idx_kn.off atIndex:1];
                [e setBuffer:cos_s.buf offset:cos_s.off atIndex:2]; [e setBuffer:sin_s.buf offset:sin_s.off atIndex:3];
                [e setBytes:&ip length:sizeof(ip) atIndex:4]; [e setBuffer:ipb offset:0 atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(qsa_hd, 1, 1)];
            }
            if (qsa_act) {
                bar(e);   // kunci blok & query indexer selesai
                const bool smma = pso_idx_score_mma && M > MAX_M;   // prefill: MMA; decode: skalar (1 query)
                set_pso(e, smma ? pso_idx_score_mma : pso_idx_score);
                [e setBuffer:k_caches[l] offset:0 atIndex:0]; [e setBuffer:b_iq offset:0 atIndex:1]; [e setBuffer:b_isc offset:0 atIndex:2];
                [e setBytes:&ip length:sizeof(ip) atIndex:3];
                if (smma) [e dispatchThreadgroups:MTLSizeMake((ip.nb + 63) / 64, (M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                else      [e dispatchThreadgroups:MTLSizeMake((ip.nb + 31) / 32, (M + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(e);
                set_pso(e, pso_idx_topk);
                [e setBuffer:b_isc offset:0 atIndex:0]; [e setBuffer:b_imask offset:0 atIndex:1]; [e setBytes:&ip length:sizeof(ip) atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if ((M <= MAX_M && pso_qsa_split) || (M > MAX_M && pso_qsa_gather)) {   // daftar blok: decode (split) / prefill (gather)
                    bar(e);
                    set_pso(e, pso_idx_list);
                    [e setBuffer:b_imask offset:0 atIndex:0]; [e setBuffer:b_ilist offset:0 atIndex:1]; [e setBuffer:b_icnt offset:0 atIndex:2];
                    [e setBytes:&ip length:sizeof(ip) atIndex:3]; [e setBytes:&qsa_lcap length:sizeof(qsa_lcap) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
            // qk_rope tidak bergantung pada indexer (slot cache berbeda) → serentak; barrier sesudah qk_rope menutup keduanya

            QKNormRopeParams qp{M, n_heads, n_kv_heads, head_dim, rope_dim, pos, max_seq, rms_eps};
            if (cur_mrope) { qp.mrope = 1; qp.mr_hlim = mr_hlim; qp.mr_wlim = mr_wlim; }
            set_pso(e, pso_qk_rope);
            [e setBuffer:b_q_raw offset:0 atIndex:0]; [e setBuffer:b_k offset:0 atIndex:1]; [e setBuffer:b_v offset:0 atIndex:2];
            [e setBuffer:b_q offset:0 atIndex:3]; [e setBuffer:b_gate offset:0 atIndex:4];
            [e setBuffer:k_caches[l] offset:0 atIndex:5]; [e setBuffer:v_caches[l] offset:0 atIndex:6];
            [e setBuffer:cos_s.buf offset:cos_s.off atIndex:7]; [e setBuffer:sin_s.buf offset:sin_s.off atIndex:8];
            [e setBuffer:L.q_norm.buf offset:L.q_norm.off atIndex:9]; [e setBuffer:L.k_norm.buf offset:L.k_norm.off atIndex:10];
            [e setBytes:&qp length:sizeof(qp) atIndex:11];
            [e setBuffer:b_mpos offset:0 atIndex:12];
            [e dispatchThreadgroups:MTLSizeMake(n_heads, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            bar(e);

            if (qsa_act && M <= MAX_M && pso_qsa_split) {   // Qwen4 QSA decode: daftar blok, 16 TG per head + merge
                const int nblk = 16;
                AttnSplitParams ap{M, n_heads, n_kv_heads, pos, max_seq, nblk};
                set_pso(e, pso_qsa_split);
                [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:k_caches[l] offset:0 atIndex:1]; [e setBuffer:v_caches[l] offset:0 atIndex:2];
                [e setBuffer:b_part_ml offset:0 atIndex:3]; [e setBuffer:b_part_o offset:0 atIndex:4]; [e setBytes:&ap length:sizeof(ap) atIndex:5];
                [e setBuffer:b_ilist offset:0 atIndex:6]; [e setBuffer:b_icnt offset:0 atIndex:7]; [e setBytes:&qsa_lcap length:sizeof(qsa_lcap) atIndex:8];
                [e dispatchThreadgroups:MTLSizeMake(n_heads, nblk, M) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(e);
                set_pso(e, pso_attn_merge);
                [e setBuffer:b_part_ml offset:0 atIndex:0]; [e setBuffer:b_part_o offset:0 atIndex:1]; [e setBuffer:b_gate offset:0 atIndex:2];
                [e setBuffer:b_att offset:0 atIndex:3]; [e setBytes:&ap length:sizeof(ap) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(n_heads, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                bar(e);
            } else if (qsa_act && M > MAX_M && pso_qsa_gather) {   // Qwen4 QSA prefill: gather per query (8 head GQA = ubin MMA)
                GQA256Params gp{M, n_heads, n_kv_heads, pos, max_seq};
                set_pso(e, pso_qsa_gather);
                [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_gate offset:0 atIndex:1];
                [e setBuffer:k_caches[l] offset:0 atIndex:2]; [e setBuffer:v_caches[l] offset:0 atIndex:3];
                [e setBuffer:b_att offset:0 atIndex:4]; [e setBytes:&gp length:sizeof(gp) atIndex:5];
                [e setBuffer:b_ilist offset:0 atIndex:6]; [e setBuffer:b_icnt offset:0 atIndex:7]; [e setBytes:&qsa_lcap length:sizeof(qsa_lcap) atIndex:8];
                [e dispatchThreadgroups:MTLSizeMake(M, n_kv_heads, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(e);
            } else if (qsa_act) {   // Qwen4 QSA: attention hanya ke blok terpilih (bitmask per query)
                GQA256Params gp{M, n_heads, n_kv_heads, pos, max_seq};
                const int qw = qsa_words;
                const bool pfw = M > MAX_M && pso_qsa_pf_w;
                set_pso(e, M <= MAX_M ? pso_qsa_attn : (pfw ? pso_qsa_pf_w : pso_qsa_pf));
                [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_gate offset:0 atIndex:1];
                [e setBuffer:k_caches[l] offset:0 atIndex:2]; [e setBuffer:v_caches[l] offset:0 atIndex:3];
                [e setBuffer:b_att offset:0 atIndex:4]; [e setBytes:&gp length:sizeof(gp) atIndex:5];
                [e setBuffer:b_imask offset:0 atIndex:6]; [e setBytes:&qw length:sizeof(qw) atIndex:7];
                if (M <= MAX_M)
                    [e dispatchThreadgroups:MTLSizeMake(n_heads, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                else
                    [e dispatchThreadgroups:MTLSizeMake((M + 31) / 32, n_heads, 1) threadsPerThreadgroup:MTLSizeMake(pfw ? 512 : 256, 1, 1)];
                bar(e);
            } else if (M <= MAX_M && pos + M >= attn_split_min && pso_attn_split) {
                // Konteks panjang: bagi sekuens ke n_blk threadgroup per head (≈256 token per blok), lalu gabungkan.
                const int nblk = std::min(int(ATTN_MAX_BLK), (pos + M + 255) / 256);
                AttnSplitParams ap{M, n_heads, n_kv_heads, pos, max_seq, nblk};
                set_pso(e, split_g ? pso_attn_split_g : pso_attn_split);
                [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:k_caches[l] offset:0 atIndex:1]; [e setBuffer:v_caches[l] offset:0 atIndex:2];
                [e setBuffer:b_part_ml offset:0 atIndex:3]; [e setBuffer:b_part_o offset:0 atIndex:4]; [e setBytes:&ap length:sizeof(ap) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(split_g ? NSUInteger(n_heads / 2) : NSUInteger(n_heads), nblk, M)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(e);
                set_pso(e, pso_attn_merge);
                [e setBuffer:b_part_ml offset:0 atIndex:0]; [e setBuffer:b_part_o offset:0 atIndex:1]; [e setBuffer:b_gate offset:0 atIndex:2];
                [e setBuffer:b_att offset:0 atIndex:3]; [e setBytes:&ap length:sizeof(ap) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(n_heads, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                bar(e);
            } else if (pf_flash && M > MAX_M && pos + M >= pf_min) {
                GQA256Params gp{M, n_heads, n_kv_heads, pos, max_seq};
                set_pso(e, pf_w ? ((pf_pre && pso_pf_w_pre) ? pso_pf_w_pre : pso_pf_w)
                                : (pf_q4 ? pso_pf_q4 : (pf_pre ? pso_pf_flash_pre : pso_pf_flash)));
                [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_gate offset:0 atIndex:1];
                [e setBuffer:k_caches[l] offset:0 atIndex:2]; [e setBuffer:v_caches[l] offset:0 atIndex:3];
                [e setBuffer:b_att offset:0 atIndex:4]; [e setBytes:&gp length:sizeof(gp) atIndex:5];
                const int qt = (pf_q4 && !pf_w) ? 16 : 32;   // posisi query per TG
                [e dispatchThreadgroups:MTLSizeMake((M + qt - 1) / qt, n_heads, 1) threadsPerThreadgroup:MTLSizeMake(pf_w ? 512 : 256, 1, 1)];
                bar(e);
            } else {
                GQA256Params gp{M, n_heads, n_kv_heads, pos, max_seq};
                set_pso(e, pso_gqa256);
                [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_gate offset:0 atIndex:1];
                [e setBuffer:k_caches[l] offset:0 atIndex:2]; [e setBuffer:v_caches[l] offset:0 atIndex:3];
                [e setBuffer:b_att offset:0 atIndex:4]; [e setBytes:&gp length:sizeof(gp) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(n_heads, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(e);
            }

            enc_qmv(e, M, b_att, L.o, b_x, true);
            bar(e);
        }
    }

    // Pengelompokan pasangan token–expert untuk prefill MoE (g_cnt, g_off, g_pairs, g_tiles). Tanpa barrier akhir.
    // overlap: kernel 1 TG lama berjalan serentak dengan shared expert swiglu (core GPU lain) — gratis selama pemindaian
    // serial (∝ M·top_k) lebih pendek dari swiglu (∝ M). Terukur: top-4 (Qwen3.6, 512 tok) 719 lama vs 711 paralel;
    // top-8 (Qwen4) paralel menang (2048 tok: 3.05 ms → 0.17 ms per layer). Rasio keduanya praktis ditentukan top-k.
    void enc_moe_group(id<MTLComputeCommandEncoder> e, int M, bool t32, bool overlap = false) {
        TopKParams gp{M, num_experts, top_k};
        if (moe_grp_par && num_experts <= 512 && top_k <= 16 && (!overlap || top_k >= 6)) {
            const int nch = (M * top_k + 255) / 256, tsz = t32 ? 32 : 16;
            const NSUInteger nt = std::min<NSUInteger>(512, pso_grp_count.maxTotalThreadsPerThreadgroup);
            set_pso(e, pso_grp_count);
            [e setBuffer:b_top_ids offset:0 atIndex:0]; [e setBuffer:b_g_cc offset:0 atIndex:1]; [e setBytes:&gp length:sizeof(gp) atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(nch, 1, 1) threadsPerThreadgroup:MTLSizeMake(nt, 1, 1)];
            bar(e);
            set_pso(e, pso_grp_scan);
            [e setBuffer:b_g_cc offset:0 atIndex:0]; [e setBuffer:b_g_cnt offset:0 atIndex:1]; [e setBuffer:b_g_off offset:0 atIndex:2];
            [e setBuffer:b_g_tiles offset:0 atIndex:3]; [e setBytes:&gp length:sizeof(gp) atIndex:4]; [e setBytes:&tsz length:sizeof(tsz) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(512, pso_grp_scan.maxTotalThreadsPerThreadgroup), 1, 1)];
            bar(e);
            set_pso(e, pso_grp_scatter);
            [e setBuffer:b_top_ids offset:0 atIndex:0]; [e setBuffer:b_g_cc offset:0 atIndex:1]; [e setBuffer:b_g_pairs offset:0 atIndex:2];
            [e setBytes:&gp length:sizeof(gp) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(nch, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(512, pso_grp_scatter.maxTotalThreadsPerThreadgroup), 1, 1)];
            return;
        }
        set_pso(e, t32 ? pso_moe_group32 : pso_moe_group);
        [e setBuffer:b_top_ids offset:0 atIndex:0]; [e setBuffer:b_g_cnt offset:0 atIndex:1];
        [e setBuffer:b_g_off offset:0 atIndex:2];   [e setBuffer:b_g_pairs offset:0 atIndex:3];
        [e setBytes:&gp length:sizeof(gp) atIndex:4]; [e setBuffer:b_g_tiles offset:0 atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(512, (t32 ? pso_moe_group32 : pso_moe_group).maxTotalThreadsPerThreadgroup), 1, 1)];
    }

    void enc_layer_ffn(id<MTLComputeCommandEncoder> e, int M, int l) {
        const auto& L = layers[l];
        if (q4) enc_q4_pre(e, M, l, true);
        else {
        NormParams np{dim, rms_eps};
        set_pso(e, pso_rms);
        [e setBuffer:b_x offset:0 atIndex:0]; [e setBuffer:L.post_norm.buf offset:L.post_norm.off atIndex:1];
        [e setBuffer:b_xn offset:0 atIndex:2]; [e setBytes:&np length:sizeof(np) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bar(e);
        }

        if (is_moe) {
            const bool grp = moe_group >= 1 && M > MAX_M && pso_moe_group && L.moe_gp.bits == 4 && L.moe_up.bits == 4
                             && L.moe_dp.bits == 4 && top_k <= 16 && num_experts <= 512;
            // 1.7.4.dev3: shared expert pindah ke gelombang moe_group (swiglu) dan expert swiglu (down); kernel & data sama
            const bool ov = moe_overlap && grp && moe_group == 2 && pso_moe_sw_t16 && (L.moe_gp.K % 32) == 0 && (L.moe_dp.K % 32) == 0;
            // Wave 1 (Concurrent): Router+ShGate + Shared-Expert SwiGLU
            if (L.router.bits == L.sh_gate.bits && (L.router.bits == 8 || L.router.bits == 4) && L.router.gs_shift == L.sh_gate.gs_shift) {
                // kernel router hanya punya 8 akumulator token → pecah per 8 baris saat prefill
                for (int r0 = 0; r0 < M; r0 += MAX_M) {
                    const int mb = std::min(MAX_M, M - r0);
                    QMVMultiParams qp{mb, L.router.K, L.router.N, L.router.gs_shift};
                    set_pso(e, (L.router.bits == 8 ? pso_router_sh8 : pso_router_sh4));
                    [e setBuffer:b_xn offset:NSUInteger(r0) * NSUInteger(L.router.K) * 2 atIndex:0];
                    [e setBuffer:L.router.w_buf  offset:L.router.w  atIndex:1]; [e setBuffer:L.router.s_buf  offset:L.router.s  atIndex:2]; [e setBuffer:L.router.b_buf  offset:L.router.b  atIndex:3];
                    [e setBuffer:L.sh_gate.w_buf offset:L.sh_gate.w atIndex:4]; [e setBuffer:L.sh_gate.s_buf offset:L.sh_gate.s atIndex:5]; [e setBuffer:L.sh_gate.b_buf offset:L.sh_gate.b atIndex:6];
                    [e setBuffer:b_router_l offset:NSUInteger(r0) * NSUInteger(L.router.N) * 2 atIndex:7];
                    [e setBuffer:b_sh_gl offset:NSUInteger(r0) * 2 atIndex:8];
                    [e setBytes:&qp length:sizeof(qp) atIndex:9];
                    [e dispatchThreadgroups:MTLSizeMake((L.router.N + 3) / 4 + 1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            } else {
                enc_qmv(e, M, b_xn, L.router,  L.router.bits == 16 ? b_router_f : b_router_l, false);
                enc_qmv(e, M, b_xn, L.sh_gate, b_sh_gl,    false);
            }
            if (!ov) enc_swiglu(e, M, b_xn, L.sh_gp, L.sh_up, b_sh_h);
            bar(e);

            // Wave 2 (Concurrent): TopK+Softmax + Shared-Expert Down
            TopKParams tp{M, num_experts, top_k};
            set_pso(e, L.router.bits == 16 ? pso_topk_f32 : pso_topk);
            [e setBuffer:(L.router.bits == 16 ? b_router_f : b_router_l) offset:0 atIndex:0]; [e setBuffer:b_sh_gl offset:0 atIndex:1];
            [e setBuffer:b_top_ids offset:0 atIndex:2];  [e setBuffer:b_top_w offset:0 atIndex:3];
            [e setBuffer:b_sh_g offset:0 atIndex:4];     [e setBytes:&tp length:sizeof(tp) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            if (!ov) enc_qmv(e, M, b_sh_h, L.sh_dp, b_sh_out, false);
            bar(e);

            // 1.7.0.dev10: prefill → expert berkelompok (bobot expert dibaca sekali per ≤4 token), bit-identik
            if (grp) {
                const bool dense_tiles = moe_t32_force == 1 || (moe_t32_force < 0 && M * top_k >= 32 * num_experts);
                const bool t32 = moe_t32 && dense_tiles && moe_group == 2 && pso_moe_sw_t16 && (L.moe_gp.K % 32) == 0 && (L.moe_dp.K % 32) == 0;
                enc_moe_group(e, M, t32, ov);
                if (ov) enc_swiglu(e, M, b_xn, L.sh_gp, L.sh_up, b_sh_h);   // moe_group = 1 threadgroup → GPU diisi shared swiglu
                bar(e);
                MoEProjParams swp{M, L.moe_gp.K, L.moe_gp.N, top_k, L.moe_gp.gs_shift, L.moe_gp.stride_w, L.moe_gp.stride_s};
                MoEProjParams dnp{M, L.moe_dp.K, L.moe_dp.N, top_k, L.moe_dp.gs_shift, L.moe_dp.stride_w, L.moe_dp.stride_s};
                const int tsz = t32 ? 32 : 16;
                const NSUInteger max_tiles = NSUInteger((M * top_k + tsz - 1) / tsz + num_experts);
                const NSUInteger tthr = t32 ? 128 : 64;
                if (moe_group == 2 && pso_moe_sw_t16 && (L.moe_gp.K % 32) == 0 && (L.moe_dp.K % 32) == 0) {
                    const int swv = t32 ? moe_sw_var : -1, dnv = t32 ? moe_dn_var : -1;
                    const bool hyb = !t32 && moe_small > 0 && pso_moe_sw_g4 && pso_moe_dn_g4;
                    if (hyb) { swp.small = moe_small; dnp.small = moe_small; }
                    set_pso(e, swv == 1 ? pso_moe_sw_n64 : (t32 ? pso_moe_sw_t32 : pso_moe_sw_t16));
                    [e setBuffer:b_xn offset:0 atIndex:0]; [e setBuffer:b_g_cnt offset:0 atIndex:1];
                    [e setBuffer:b_g_off offset:0 atIndex:2]; [e setBuffer:b_g_pairs offset:0 atIndex:3]; [e setBuffer:b_g_tiles offset:0 atIndex:4];
                    [e setBuffer:L.moe_gp.w_buf offset:L.moe_gp.w atIndex:5]; [e setBuffer:L.moe_gp.s_buf offset:L.moe_gp.s atIndex:6]; [e setBuffer:L.moe_gp.b_buf offset:L.moe_gp.b atIndex:7];
                    [e setBuffer:L.moe_up.w_buf offset:L.moe_up.w atIndex:8]; [e setBuffer:L.moe_up.s_buf offset:L.moe_up.s atIndex:9]; [e setBuffer:L.moe_up.b_buf offset:L.moe_up.b atIndex:10];
                    [e setBuffer:b_moe_h offset:0 atIndex:11]; [e setBytes:&swp length:sizeof(swp) atIndex:12];
                    [e dispatchThreadgroups:MTLSizeMake(swv == 1 ? (L.moe_gp.N + 63) / 64 : (L.moe_gp.N + 31) / 32, max_tiles, 1)
                      threadsPerThreadgroup:MTLSizeMake(swv == 1 ? 256 : tthr, 1, 1)];
                    if (hyb) {   // expert sepi: serentak dengan ubin MMA (pasangan berbeda → baris keluaran berbeda)
                        set_pso(e, pso_moe_sw_g4);
                        [e setBuffer:b_xn offset:0 atIndex:0]; [e setBuffer:b_g_cnt offset:0 atIndex:1];
                        [e setBuffer:b_g_off offset:0 atIndex:2]; [e setBuffer:b_g_pairs offset:0 atIndex:3];
                        [e setBuffer:L.moe_gp.w_buf offset:L.moe_gp.w atIndex:4]; [e setBuffer:L.moe_gp.s_buf offset:L.moe_gp.s atIndex:5]; [e setBuffer:L.moe_gp.b_buf offset:L.moe_gp.b atIndex:6];
                        [e setBuffer:L.moe_up.w_buf offset:L.moe_up.w atIndex:7]; [e setBuffer:L.moe_up.s_buf offset:L.moe_up.s atIndex:8]; [e setBuffer:L.moe_up.b_buf offset:L.moe_up.b atIndex:9];
                        [e setBuffer:b_moe_h offset:0 atIndex:10]; [e setBytes:&swp length:sizeof(swp) atIndex:11];
                        [e dispatchThreadgroups:MTLSizeMake((L.moe_gp.N + 7) / 8, num_experts, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    if (ov) enc_qmv(e, M, b_sh_h, L.sh_dp, b_sh_out, false);   // shared down mengisi ekor expert swiglu
                    bar(e);
                    set_pso(e, dnv == 1 ? pso_moe_dn_n64 : (t32 ? pso_moe_dn_t32 : pso_moe_dn_t16));
                    [e setBuffer:b_moe_h offset:0 atIndex:0]; [e setBuffer:b_g_cnt offset:0 atIndex:1];
                    [e setBuffer:b_g_off offset:0 atIndex:2]; [e setBuffer:b_g_pairs offset:0 atIndex:3]; [e setBuffer:b_g_tiles offset:0 atIndex:4];
                    [e setBuffer:L.moe_dp.w_buf offset:L.moe_dp.w atIndex:5]; [e setBuffer:L.moe_dp.s_buf offset:L.moe_dp.s atIndex:6]; [e setBuffer:L.moe_dp.b_buf offset:L.moe_dp.b atIndex:7];
                    [e setBuffer:b_moe_out offset:0 atIndex:8]; [e setBytes:&dnp length:sizeof(dnp) atIndex:9];
                    [e dispatchThreadgroups:MTLSizeMake(dnv == 1 ? (L.moe_dp.N + 63) / 64 : (L.moe_dp.N + 31) / 32, max_tiles, 1)
                      threadsPerThreadgroup:MTLSizeMake(dnv == 1 ? 256 : tthr, 1, 1)];
                    if (hyb) {
                        set_pso(e, pso_moe_dn_g4);
                        [e setBuffer:b_moe_h offset:0 atIndex:0]; [e setBuffer:b_g_cnt offset:0 atIndex:1];
                        [e setBuffer:b_g_off offset:0 atIndex:2]; [e setBuffer:b_g_pairs offset:0 atIndex:3];
                        [e setBuffer:L.moe_dp.w_buf offset:L.moe_dp.w atIndex:4]; [e setBuffer:L.moe_dp.s_buf offset:L.moe_dp.s atIndex:5]; [e setBuffer:L.moe_dp.b_buf offset:L.moe_dp.b atIndex:6];
                        [e setBuffer:b_moe_out offset:0 atIndex:7]; [e setBytes:&dnp length:sizeof(dnp) atIndex:8];
                        [e dispatchThreadgroups:MTLSizeMake((L.moe_dp.N + 15) / 16, num_experts, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    bar(e);
                } else {
                set_pso(e, pso_moe_sw_g4);
                [e setBuffer:b_xn offset:0 atIndex:0]; [e setBuffer:b_g_cnt offset:0 atIndex:1];
                [e setBuffer:b_g_off offset:0 atIndex:2]; [e setBuffer:b_g_pairs offset:0 atIndex:3];
                [e setBuffer:L.moe_gp.w_buf offset:L.moe_gp.w atIndex:4]; [e setBuffer:L.moe_gp.s_buf offset:L.moe_gp.s atIndex:5]; [e setBuffer:L.moe_gp.b_buf offset:L.moe_gp.b atIndex:6];
                [e setBuffer:L.moe_up.w_buf offset:L.moe_up.w atIndex:7]; [e setBuffer:L.moe_up.s_buf offset:L.moe_up.s atIndex:8]; [e setBuffer:L.moe_up.b_buf offset:L.moe_up.b atIndex:9];
                [e setBuffer:b_moe_h offset:0 atIndex:10]; [e setBytes:&swp length:sizeof(swp) atIndex:11];
                [e dispatchThreadgroups:MTLSizeMake((L.moe_gp.N + 7) / 8, num_experts, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                bar(e);
                set_pso(e, pso_moe_dn_g4);
                [e setBuffer:b_moe_h offset:0 atIndex:0]; [e setBuffer:b_g_cnt offset:0 atIndex:1];
                [e setBuffer:b_g_off offset:0 atIndex:2]; [e setBuffer:b_g_pairs offset:0 atIndex:3];
                [e setBuffer:L.moe_dp.w_buf offset:L.moe_dp.w atIndex:4]; [e setBuffer:L.moe_dp.s_buf offset:L.moe_dp.s atIndex:5]; [e setBuffer:L.moe_dp.b_buf offset:L.moe_dp.b atIndex:6];
                [e setBuffer:b_moe_out offset:0 atIndex:7]; [e setBytes:&dnp length:sizeof(dnp) atIndex:8];
                [e dispatchThreadgroups:MTLSizeMake((L.moe_dp.N + 15) / 16, num_experts, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                bar(e);
                }
            } else {
            // Unified High-Occupancy Low-Register 3D Contiguous-Expert MoE (M=1..8!)
            MoEProjParams swp{M, L.moe_gp.K, L.moe_gp.N, top_k, L.moe_gp.gs_shift, L.moe_gp.stride_w, L.moe_gp.stride_s};
            set_pso(e, pso_moe_sw1[L.moe_gp.bits]);
            [e setBuffer:b_xn offset:0 atIndex:0]; [e setBuffer:b_top_ids offset:0 atIndex:1];
            [e setBuffer:L.moe_gp.w_buf offset:L.moe_gp.w atIndex:2]; [e setBuffer:L.moe_gp.s_buf offset:L.moe_gp.s atIndex:3]; [e setBuffer:L.moe_gp.b_buf offset:L.moe_gp.b atIndex:4];
            [e setBuffer:L.moe_up.w_buf offset:L.moe_up.w atIndex:5]; [e setBuffer:L.moe_up.s_buf offset:L.moe_up.s atIndex:6]; [e setBuffer:L.moe_up.b_buf offset:L.moe_up.b atIndex:7];
            [e setBuffer:b_moe_h offset:0 atIndex:8]; [e setBytes:&swp length:sizeof(swp) atIndex:9];
            [e dispatchThreadgroups:MTLSizeMake((L.moe_gp.N + 7) / 8, top_k, M) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            bar(e);

            MoEProjParams dnp{M, L.moe_dp.K, L.moe_dp.N, top_k, L.moe_dp.gs_shift, L.moe_dp.stride_w, L.moe_dp.stride_s};
            set_pso(e, pso_moe_dn1[L.moe_dp.bits]);
            [e setBuffer:b_moe_h offset:0 atIndex:0]; [e setBuffer:b_top_ids offset:0 atIndex:1];
            [e setBuffer:L.moe_dp.w_buf offset:L.moe_dp.w atIndex:2]; [e setBuffer:L.moe_dp.s_buf offset:L.moe_dp.s atIndex:3]; [e setBuffer:L.moe_dp.b_buf offset:L.moe_dp.b atIndex:4];
            [e setBuffer:b_moe_out offset:0 atIndex:5]; [e setBytes:&dnp length:sizeof(dnp) atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake((L.moe_dp.N + 15) / 16, top_k, M) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            bar(e);
            }

            TopKParams cp{M, dim >> 2, top_k};
            set_pso(e, pso_combine);
            [e setBuffer:b_moe_out offset:0 atIndex:0]; [e setBuffer:b_top_w offset:0 atIndex:1];
            [e setBuffer:b_sh_out offset:0 atIndex:2];  [e setBuffer:b_sh_g offset:0 atIndex:3];
            [e setBuffer:b_x offset:0 atIndex:4];       [e setBytes:&cp length:sizeof(cp) atIndex:5];
            [e dispatchThreads:MTLSizeMake(dim >> 2, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            bar(e);
        } else {
            enc_swiglu(e, M, b_xn, L.gate, L.up, b_dense_h);
            bar(e);
            enc_qmv(e, M, b_dense_h, L.down, b_x, true);
            bar(e);
        }
    }

    // Satu langkah = satu command buffer untuk seluruh model.
    //   prefill        : DeltaNet memperbarui state langsung (M bebas ≤ MAX_P)
    //   head_last_only : lm_head + argmax/top-64 HANYA untuk baris terakhir (prefill tidak butuh logits baris lain;
    //                    head 248K vocab untuk 32 baris adalah kerja sia-sia). Hasil ada di indeks 0.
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
        if (pending_dn_commit > 0) q4_commit_hist(pending_dn_commit);   // riwayat n-gram dulu (GPU commit di awal encoder)
        q4_spec_step = q4 && M > 1 && !prefill;
        if (q4 && ple_layer >= 0 && !(q4_skip & 32)) q4_ple_embed(ids, M, !q4_spec_step);
        // vision: posisi MRoPE per baris (teks sebelum gambar: s; token gambar: pos3; sesudah gambar: s + delta)
        cur_mrope = vis.active;
        if (cur_mrope) {
            int32_t* mp = (int32_t*)[b_mpos contents];
            for (int m = 0; m < M; ++m) {
                const int s_ = pos + m;
                if (s_ < vis.plen) {
                    const size_t k = size_t(s_) * 3;
                    mp[m * 3] = vis.pos3[k]; mp[m * 3 + 1] = vis.pos3[k + 1]; mp[m * 3 + 2] = vis.pos3[k + 2];
                } else { mp[m * 3] = mp[m * 3 + 1] = mp[m * 3 + 2] = s_ + vis.delta; }
            }
            if (q4 && qsa && b_ipos) {   // indexer QSA: 3 baris sebelum chunk (token pertama blok yang selesai di chunk ini)
                int32_t* ipp = (int32_t*)[b_ipos contents];
                for (int r = 0; r < M + 3; ++r) {
                    const int s2 = pos - 3 + r;
                    if (s2 < 0) { ipp[r * 3] = ipp[r * 3 + 1] = ipp[r * 3 + 2] = 0; continue; }
                    if (s2 < vis.plen) { const size_t k = size_t(s2) * 3; ipp[r * 3] = vis.pos3[k]; ipp[r * 3 + 1] = vis.pos3[k + 1]; ipp[r * 3 + 2] = vis.pos3[k + 2]; }
                    else ipp[r * 3] = ipp[r * 3 + 1] = ipp[r * 3 + 2] = s2 + vis.delta;
                }
            }
        }
        @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        if (pending_dn_commit > 0) {
            enc_commit_deltanet(e, pending_dn_commit);
            pending_dn_commit = 0;
        }

        if (embed.bits == 17) {   // KISI: dense BF16 embedding table
            const int D = dim;
            set_pso(e, pso_kisi_embed);
            if (pipe_in) [e setBuffer:b_ring offset:pipe_in_off atIndex:0];
            else         [e setBuffer:b_tok offset:0 atIndex:0];
            [e setBuffer:embed.w_buf offset:embed.w atIndex:1]; [e setBuffer:b_x offset:0 atIndex:4];
            [e setBytes:&D length:sizeof(D) atIndex:5];
            [e dispatchThreads:MTLSizeMake(dim, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
        QMVParams ep{dim, vocab, embed.gs_shift};
        int ebits = embed.bits;
        set_pso(e, pso_embed);
        if (pipe_in) [e setBuffer:b_ring offset:pipe_in_off atIndex:0];   // decode berpipa: token = argmax langkah sebelumnya
        else         [e setBuffer:b_tok offset:0 atIndex:0];
        [e setBuffer:embed.w_buf offset:embed.w atIndex:1]; [e setBuffer:embed.s_buf offset:embed.s atIndex:2]; [e setBuffer:embed.b_buf offset:embed.b atIndex:3];
        [e setBuffer:b_x offset:0 atIndex:4]; [e setBytes:&ep length:sizeof(ep) atIndex:5]; [e setBytes:&ebits length:sizeof(ebits) atIndex:6];
        [e dispatchThreads:MTLSizeMake(dim, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        bar(e);
        if (vis.active && vis.emb) {   // embedding gambar menimpa baris token pad yang masuk chunk ini
            bool any = false;
            for (const VisSpan& sp : vis.spans) {
                if (!(pos < sp.start + sp.count && pos + M > sp.start)) continue;
                const int r0 = std::max(pos, sp.start), r1 = std::min(pos + M, sp.start + sp.count);
                const int ip[4] = {dim, sp.row0 + (r0 - sp.start), r0 - pos, r1 - r0};
                set_pso(e, pso_vis_inject);
                [e setBuffer:vis.emb offset:0 atIndex:0]; [e setBuffer:b_x offset:0 atIndex:1]; [e setBytes:ip length:sizeof(ip) atIndex:2];
                [e dispatchThreads:MTLSizeMake(NSUInteger(dim), NSUInteger(r1 - r0), 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                any = true;
            }
            if (any) bar(e);
        }

        // BIHABA_Q4_DUMP=FILE (Qwen4, prefill pertama): aliran h baris terakhir [hc·dim] f32 sesudah tiap titik GatedResidual
        //   (A_l = masukan HC attention sesudah PLE, B_l = masukan HC MoE) → scripts/cek_qwen4_lapis.py
        static FILE* q4_dump = nullptr;
        static bool q4_dump_done = false;
        //   BIHABA_Q4_DUMP_STEP=k: instead the k-th decode step (M = 1, counted from 1), for divergence that starts in decode
        static int q4_dump_dec = 0;
        static const char* q4_dump_step = getenv("BIHABA_Q4_DUMP_STEP");
        if (q4 && !prefill && M == 1 && q4_dump_step) ++q4_dump_dec;
        const bool dump_now = q4 && !q4_dump_done && getenv("BIHABA_Q4_DUMP") &&
                              (q4_dump_step ? (!prefill && M == 1 && q4_dump_dec == atoi(q4_dump_step)) : prefill);
        if (dump_now) q4_dump = fopen(getenv("BIHABA_Q4_DUMP"), "wb");
        auto dump_point = [&]() {
            if (!dump_now || !q4_dump) return;
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            const size_t hcd = size_t(hc_count) * size_t(dim);
            fwrite((const float*)[b_h contents] + size_t(M - 1) * hcd, sizeof(float), hcd, q4_dump);
            cb = [queue commandBufferWithUnretainedReferences];
            e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        };
        // BIHABA_PF_LAYERS=1 (diagnosis, prefill): waktu GPU per sub-layer tanpa melewati kernel apa pun
        //   (routing MoE tetap nyata) — command buffer dipotong per sub-layer, jadi totalnya sedikit lebih besar
        static const bool pf_layers = getenv("BIHABA_PF_LAYERS") != nullptr;
        const bool tick_on = pf_layers && prefill && M > 1;
        double t_dn = 0, t_fa = 0, t_ffn = 0, t_ffn_max = 0; int l_ffn_max = -1;
        auto tick = [&]() -> double {
            if (!tick_on) return 0.0;
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            const double g = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
            cb = [queue commandBufferWithUnretainedReferences];
            e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            return g;
        };
        const double t_pre = tick();
        for (int l = 0; l < n_layers; ++l) {
            enc_layer_attn(e, M, l, pos, prefill);
            dump_point();
            const double ta = tick();
            (layers[l].type == 0 ? t_dn : t_fa) += ta;
            enc_layer_ffn(e, M, l);
            dump_point();
            if (dump_now && q4_dump && getenv("BIHABA_Q4_DUMP_MOE")) {   // diagnosis: MoE internals of the last row, per layer
                const size_t m = size_t(M - 1);
                fwrite((const float*)[b_router_f contents] + m * size_t(num_experts), sizeof(float), size_t(num_experts), q4_dump);
                fwrite((const int32_t*)[b_top_ids contents] + m * size_t(top_k), sizeof(int32_t), size_t(top_k), q4_dump);
                fwrite((const float*)[b_top_w contents] + m * size_t(top_k), sizeof(float), size_t(top_k), q4_dump);
                fwrite((const float*)[b_sh_g contents] + m, sizeof(float), 1, q4_dump);
                fwrite((const uint16_t*)[b_sh_out contents] + m * size_t(dim), 2, size_t(dim), q4_dump);
                fwrite((const uint16_t*)[b_xn contents] + m * size_t(dim), 2, size_t(dim), q4_dump);
            }
            const double tf = tick(); t_ffn += tf;
            if (tf > t_ffn_max) { t_ffn_max = tf; l_ffn_max = l; }
        }
        if (tick_on)
            printf("▸ pf-layers M=%d%s: embed/PLE %.1f ms | attn DeltaNet %.1f | attn penuh %.1f | ffn (HC+MoE) %.1f (maks %.2f di layer %d) | jumlah %.1f ms\n",
                   M, cur_mrope ? " +gambar" : "", t_pre, t_dn, t_fa, t_ffn, t_ffn_max, l_ffn_max, t_pre + t_dn + t_fa + t_ffn);
        if (dump_now && q4_dump) { fclose(q4_dump); q4_dump = nullptr; q4_dump_done = true; }

        const int HM = head_last_only ? 1 : M;
        if (run_head && q4) {   // Qwen4: injeksi MoE layer terakhir + mixer aliran (tanpa norm akhir) → b_xn baris 0..HM−1
            enc_q4_hc_in(e, HM, M - HM, 1 | (q4_sk(HM, hcx_dn4) ? 8 : 0), hcx_norm, hc_lowrank + hc_count);
            enc_q4_hc_mix(e, HM, hcx_down, hcx_up, hcx_dn4);
        } else if (run_head) {
            NormParams np{dim, rms_eps};
            set_pso(e, pso_rms);
            [e setBuffer:b_x offset:(head_last_only ? NSUInteger(M - 1) * NSUInteger(dim) * 2 : 0) atIndex:0];
            [e setBuffer:fnorm_s.buf offset:fnorm_s.off atIndex:1];
            [e setBuffer:b_xn offset:0 atIndex:2]; [e setBytes:&np length:sizeof(np) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(HM, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            bar(e);
        }
        if (run_head) {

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
                    [e setBuffer:b_logits offset:0 atIndex:0];
                    [e setBuffer:b_top64_ids offset:0 atIndex:1];
                    [e setBuffer:b_top64_vals offset:0 atIndex:2];
                    [e setBytes:&vocab length:sizeof(vocab) atIndex:3];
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
        if (is_moe) printf("▸ Overhead/token [kelas: qwen35 MoE, E=%d topK=%d] (decode M=1, %d tok): %ld dispatch, %ld barrier per step\n", num_experts, top_k, n, nd, nb);
        else        printf("▸ Overhead/token [kelas: qwen35 dense] (decode M=1, %d tok): %ld dispatch, %ld barrier per step\n", n, nd, nb);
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
        printf("   (g) barrier SESUDAH kelompok dilewati -> batas atas untung fusi ke kernel berikutnya (a-g)\n");
        for (int g = 0; g < G_N; ++g) {
            if (ng[g] == 0) continue;
            ovh_grp = g; const R f = run(5); ovh_grp = -1;
            const double ms = a.gpu - f.gpu;
            printf("       %-13s %4ld disp : %7.3f ms (%3.0f%%) | %.2f us/barrier\n", G_NAMES[g], ng[g], ms,
                   a.gpu > 0 ? 100.0 * ms / a.gpu : 0.0, 1e3 * ms / double(ng[g]));
        }
        // 1.7.5: A/B decode 128 token — tidur (waitUntilCompleted) vs spin (token dibandingkan)
        {
            const bool ss = spin_wait;
            std::vector<int32_t> seq[2]; double tps[2] = {0, 0};
            for (int rnd = 0; rnd < 2; ++rnd)
            for (int v = 0; v < 2; ++v) {
                spin_wait = (v == 1); reset_states();
                int32_t t = 9707; std::vector<int32_t> sq;
                for (int i = 0; i < 4; ++i) run_step_m(&t, 1, i, &t, true, rp);
                reset_states(); t = 9707;
                const auto ta = std::chrono::steady_clock::now();
                for (int i = 0; i < 128; ++i) { run_step_m(&t, 1, i, &t, true, rp); sq.push_back(t); }
                tps[v] = std::max(tps[v], 128000.0 / std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta).count());
                seq[v] = sq;
            }
            int same = 0; while (same < 128 && seq[1][size_t(same)] == seq[0][size_t(same)]) same++;
            printf("   decode A/B tunggu (128 tok, terbaik dari 2): tidur %.2f | spin %.2f tok/s (%+.1f%%, identik %d/128)\n",
                   tps[0], tps[1], 100.0 * (tps[1] / tps[0] - 1.0), same);
            spin_wait = ss; reset_states();
        }
    }

    // ─── 1.7.0.dev5: microbench kernel M=1 pada tensor ASLI model (bandingkan dengan scripts/bench_mlx_kernels.py) ───
    // R dispatch dalam satu command buffer, barrier di antaranya (serial seperti decode), waktu GPU / R.
    void bench_kernels() {
        int ld = -1, la = -1;
        for (int l = 0; l < n_layers; ++l) {
            if (ld < 0 && !is_moe && layers[size_t(l)].gate.N > 0) ld = l;
            if (la < 0 && layers[size_t(l)].type == 0 && layers[size_t(l)].out_p.N > 0) la = l;
        }
        const int R = 100;
        auto timeit = [&](auto&& fn) {
            double best = 1e30;
            for (int t = 0; t < 4; ++t) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                for (int r = 0; r < R; ++r) { fn(e); bar(e); }
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (t > 0) best = std::min(best, (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / R);
            }
            return best;
        };
        auto rep = [&](const char* nm, const QTensor& a, const QTensor* b2, double us) {
            const double bytes = qt_bytes(a) + (b2 ? qt_bytes(*b2) : 0.0);
            printf("   %-20s N=%-6d K=%-6d %db : %8.1f us  %5.0f GB/s\n", nm, a.N, a.K, a.bits, us, bytes / (us * 1e3));
        };
        // 1.7.3.dev3: BIHABA_BENCH_KERNELS=2 → microbench PREFILL (M=512) per tensor, pembanding scripts/bench_mlx_kernels.py --m 512
        if (const char* kv = getenv("BIHABA_BENCH_KERNELS"); kv && atoi(kv) == 2) {
            const int M = 512, RP = 10;   // tetap 512 (pembanding bench_mlx_kernels.py --m 512), bukan MAX_P
            auto timeitP = [&](auto&& fn) {
                double best = 1e30;
                for (int t = 0; t < 4; ++t) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    for (int r = 0; r < RP; ++r) { fn(e); bar(e); }
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    if (t > 0) best = std::min(best, (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / RP);
                }
                return best;
            };
            auto repP = [&](const char* nm, int N, int K, double us) {
                printf("   %-22s N=%-6d K=%-6d : %9.1f us  %6.2f TFLOPS\n", nm, N, K, us, 2.0 * M * double(N) * K / (us * 1e6));
            };
            printf("▸ Kernel microbench PREFILL bihaba (M=%d, R=%d, waktu GPU):\n", M, RP);
            if (ld >= 0) {
                const auto& L = layers[size_t(ld)];
                repP("ffn gate+up", 2 * L.gate.N, L.gate.K, timeitP([&](id<MTLComputeCommandEncoder> e) { enc_swiglu(e, M, b_xn, L.gate, L.up, b_dense_h); }));
                repP("ffn down", L.down.N, L.down.K, timeitP([&](id<MTLComputeCommandEncoder> e) { enc_qmv(e, M, b_dense_h, L.down, b_x, false); }));
            }
            if (la >= 0) {
                const auto& L = layers[size_t(la)];
                repP("deltanet in_proj(4)", L.in_qkv.N + L.in_z.N + L.in_a.N + L.in_b.N, L.in_qkv.K,
                     timeitP([&](id<MTLComputeCommandEncoder> e) { enc_dn_inproj(e, M, la); }));
                repP("deltanet out_proj", L.out_p.N, L.out_p.K, timeitP([&](id<MTLComputeCommandEncoder> e) { enc_qmv(e, M, b_dn_out, L.out_p, b_x, false); }));
            }
            for (int l = 0; l < n_layers; ++l) if (layers[size_t(l)].type == 1) {
                const auto& L = layers[size_t(l)];
                repP("attn q+k+v", L.q.N + L.k.N + L.v.N, L.q.K, timeitP([&](id<MTLComputeCommandEncoder> e) { enc_full_qkv(e, M, l); }));
                repP("attn o_proj", L.o.N, L.o.K, timeitP([&](id<MTLComputeCommandEncoder> e) { enc_qmv(e, M, b_att, L.o, b_x, false); }));
                break;
            }
            // prefill penuh 512 token A/B untuk satu flag; logit token terakhir dibandingkan bit per bit
            auto ab_prefill = [&](const char* nm, bool& flag) {
                const bool saved = flag;
                std::vector<int32_t> pp(512);
                for (size_t i = 0; i < pp.size(); ++i) pp[i] = int32_t((i * 7919u + 13u) % uint32_t(std::min(vocab, 150000)));
                std::vector<uint16_t> lg[2]; double ms[2] = {1e30, 1e30};
                const int saved_chunk = prefill_chunk;
                prefill_chunk = MAX_P;
                for (int v = 0; v < 2; ++v) {
                    flag = (v == 1);
                    for (int it = 0; it < 2; ++it) {
                        reset_states(); ram_snap = StateSnapshot{};
                        int pos = 0; int32_t o = 0;
                        auto ta = std::chrono::high_resolution_clock::now();
                        prefill_range(pp, 0, pp.size(), pos, true, false, &o, nullptr, nullptr);
                        ms[v] = std::min(ms[v], std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - ta).count());
                    }
                    const uint16_t* Lg = (const uint16_t*)[b_logits contents];
                    lg[v].assign(Lg, Lg + vocab);
                }
                prefill_chunk = saved_chunk;
                flag = saved;
                int diff = 0; for (int i = 0; i < vocab; ++i) diff += lg[0][size_t(i)] != lg[1][size_t(i)];
                printf("   prefill 512 A/B %s: mati %.1f ms (%.0f tok/s) | nyala %.1f ms (%.0f tok/s, %+.1f%%) | logit berbeda %d/%d%s\n",
                       nm, ms[0], 512000.0 / ms[0], ms[1], 512000.0 / ms[1], 100.0 * (ms[0] / ms[1] - 1.0), diff, vocab,
                       diff == 0 ? " (bit-identik)" : "");
            };
            if (is_moe && moe_group == 2) ab_prefill("moe_overlap", moe_overlap);
            if (pso_dn_pf_scan && lin_vh > 0) ab_prefill("dn_scan", dn_scan);
            // 1.7.3.dev5: GEMM tile 64 token — per tensor + prefill penuh A/B (logit token terakhir dibandingkan bit per bit)
            if (pso_mm64[0]) {
                const bool sg64 = gemm64;
                gemm64 = true;
                if (ld >= 0) {
                    const auto& L = layers[size_t(ld)];
                    repP("ffn gate+up (g64)", 2 * L.gate.N, L.gate.K, timeitP([&](id<MTLComputeCommandEncoder> e) { enc_swiglu(e, M, b_xn, L.gate, L.up, b_dense_h); }));
                    repP("ffn down (g64)", L.down.N, L.down.K, timeitP([&](id<MTLComputeCommandEncoder> e) { enc_qmv(e, M, b_dense_h, L.down, b_x, false); }));
                }
                if (la >= 0) {
                    const auto& L = layers[size_t(la)];
                    repP("deltanet out_proj (g64)", L.out_p.N, L.out_p.K, timeitP([&](id<MTLComputeCommandEncoder> e) { enc_qmv(e, M, b_dn_out, L.out_p, b_x, false); }));
                }
                gemm64 = sg64;
                ab_prefill("g64", gemm64);
            }
            reset_states();
            return;
        }
        printf("▸ Kernel microbench bihaba (M=1, R=%d, barrier di antara, waktu GPU):\n", R);
        if (ld >= 0) {
            const auto& L = layers[size_t(ld)];
            const bool sw_saved = use_sw1;
            use_sw1 = false;
            rep("ffn gate+up (lama)", L.gate, &L.up, timeit([&](id<MTLComputeCommandEncoder> e) { enc_swiglu(e, 1, b_xn, L.gate, L.up, b_dense_h); }));
            use_sw1 = true;
            rep("ffn gate+up (m1)", L.gate, &L.up, timeit([&](id<MTLComputeCommandEncoder> e) { enc_swiglu(e, 1, b_xn, L.gate, L.up, b_dense_h); }));
            use_sw1 = sw_saved;
            rep("ffn down", L.down, nullptr, timeit([&](id<MTLComputeCommandEncoder> e) { enc_qmv(e, 1, b_dense_h, L.down, b_x, false); }));
        }
        if (la >= 0) {
            const auto& L = layers[size_t(la)];
            const double us = timeit([&](id<MTLComputeCommandEncoder> e) { enc_dn_inproj(e, 1, la); });
            QTensor all = L.in_qkv; all.N = L.in_qkv.N + L.in_z.N + L.in_a.N + L.in_b.N;
            rep("deltanet in_proj(4)", all, nullptr, us);
        }
        {
            int lf = -1;
            for (int l = 0; l < n_layers; ++l) if (layers[size_t(l)].type == 1) { lf = l; break; }
            if (lf >= 0) {
                const auto& L = layers[size_t(lf)];
                const double us = timeit([&](id<MTLComputeCommandEncoder> e) { enc_full_qkv(e, 1, lf); });
                QTensor all = L.q; all.N = L.q.N + L.k.N + L.v.N;
                rep("attn q+k+v", all, nullptr, us);
                rep("attn o_proj", L.o, nullptr, timeit([&](id<MTLComputeCommandEncoder> e) { enc_qmv(e, 1, b_att, L.o, b_x, false); }));
            }
        }
        if (la >= 0) {
            const auto& L = layers[size_t(la)];
            rep("deltanet out_proj", L.out_p, nullptr, timeit([&](id<MTLComputeCommandEncoder> e) { enc_qmv(e, 1, b_dn_out, L.out_p, b_x, false); }));
        }
        rep("lm_head", lm_head, nullptr, timeit([&](id<MTLComputeCommandEncoder> e) { enc_qmv(e, 1, b_xn, lm_head, b_logits, false); }));

        // 1.7.2.dev2: pembanding kernel lama (qmv w16 sekarang default) + proyeksi fusi w16 (opt-in) + decode A/B
        if (pso_qmv_w16[1] && lm_head.bits == 4) {
            const int sv = qmv_var; const bool sf = w16_fused;
            qmv_var = 0;
            rep("lm_head (lama)", lm_head, nullptr, timeit([&](id<MTLComputeCommandEncoder> e) { enc_qmv(e, 1, b_xn, lm_head, b_logits, false); }));
            if (ld >= 0) { const auto& L = layers[size_t(ld)];
                rep("ffn down (lama)", L.down, nullptr, timeit([&](id<MTLComputeCommandEncoder> e) { enc_qmv(e, 1, b_dense_h, L.down, b_x, false); })); }
            qmv_var = sv;
            w16_fused = true;
            if (ld >= 0) { const auto& L = layers[size_t(ld)];
                rep("ffn gate+up (w16)", L.gate, &L.up, timeit([&](id<MTLComputeCommandEncoder> e) { enc_swiglu(e, 1, b_xn, L.gate, L.up, b_dense_h); })); }
            if (la >= 0) { const auto& L = layers[size_t(la)];
                QTensor all = L.in_qkv; all.N = L.in_qkv.N + L.in_z.N + L.in_a.N + L.in_b.N;
                rep("deltanet in_proj(w16)", all, nullptr, timeit([&](id<MTLComputeCommandEncoder> e) { enc_dn_inproj(e, 1, la); })); }
            for (int l = 0; l < n_layers; ++l) if (layers[size_t(l)].type == 1) {
                const auto& L = layers[size_t(l)];
                QTensor all = L.q; all.N = L.q.N + L.k.N + L.v.N;
                rep("attn q+k+v (w16)", all, nullptr, timeit([&](id<MTLComputeCommandEncoder> e) { enc_full_qkv(e, 1, l); }));
                break;
            }
            const int qv[3] = {0, 1, 1}; const bool fv[3] = {false, false, true};
            const char* vn[3] = {"lama", "w16", "w16+fusi"};
            std::vector<int32_t> seq[3]; double tps[3] = {0, 0, 0};
            for (int v = 0; v < 3; ++v) {
                qmv_var = qv[v]; w16_fused = fv[v]; reset_states();
                int32_t t = 9707;
                auto ta = std::chrono::high_resolution_clock::now();
                for (int i = 0; i < 128; ++i) { run_step_m(&t, 1, i, &t, true, RepRowsParams{}); seq[v].push_back(t); }
                tps[v] = 128000.0 / std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - ta).count();
            }
            printf("   decode A/B w16:");
            for (int v = 0; v < 3; ++v) {
                int same = 0; while (same < 128 && seq[v][size_t(same)] == seq[0][size_t(same)]) same++;
                printf(" %s %.2f tok/s (identik %d/128)%s", vn[v], tps[v], same, v < 2 ? " |" : "\n");
            }
            qmv_var = sv; w16_fused = sf; reset_states();
        }

        // split-K (sejak 1.7.2 hanya cadangan untuk bentuk yang tidak lolos w16_ok); decode A/B-nya dibuang
        if (pso_qmv4sk && ld >= 0 && layers[size_t(ld)].down.bits == 4) {
            const int saved = splitk_min, sv = qmv_var;
            const auto& L = layers[size_t(ld)];
            splitk_min = 1; qmv_var = 0;
            rep("ffn down (split-K)", L.down, nullptr, timeit([&](id<MTLComputeCommandEncoder> e) { enc_qmv(e, 1, b_dense_h, L.down, b_x, false); }));
            splitk_min = saved; qmv_var = sv;
        }
        reset_states();
    }

    // ─── 1.7.0.dev12: atribusi waktu PREFILL per kelompok kernel (512 token, chunk = prefill_chunk) ───
    // BIHABA_BENCH_PREFILL=1: atribusi prefill 512 token per kelompok kernel (kelompok dikosongkan → selisih waktu).
    // 1.8.1.dev1: BIHABA_BENCH_PFCTX="0,2048,4096,8192" → 512 token itu diprefill SETELAH riwayat C token (tidak diukur),
    // seperti ekor percakapan panjang; plus waktu ekor 64 token. Butuh --max-seq ≥ C + 512.
    void bench_prefill_attr() {
        std::vector<int> ctxs = {0};
        if (const char* cv = getenv("BIHABA_BENCH_PFCTX")) {
            ctxs.clear();
            for (const char* q = cv; *q; ) { ctxs.push_back(atoi(q)); while (*q && *q != ',') ++q; if (*q) ++q; }
        }
        const int vmax = std::min(vocab, 150000);
        int seg = 512;   // 1.8.2.dev13: BIHABA_BENCH_PFSEG — panjang bagian yang diatribusi (MoE: 2048 = chunk default)
        if (const char* sv = getenv("BIHABA_BENCH_PFSEG")) seg = std::max(64, std::min(atoi(sv), int(MAX_P)));
        std::vector<int32_t> pp(static_cast<size_t>(seg));
        for (size_t i = 0; i < pp.size(); ++i) pp[i] = int32_t((i * 7919u + 13u) % uint32_t(vmax));
        std::vector<int32_t> tail64(pp.begin(), pp.begin() + 64);
        for (const int C : ctxs) {
            if (C + seg > max_seq) { printf("▸ Atribusi prefill: konteks %d dilewati (max_seq %d; pakai --max-seq %d)\n", C, max_seq, C + seg); continue; }
            std::vector<int32_t> hist(size_t(std::max(C, 0)));
            for (size_t i = 0; i < hist.size(); ++i) hist[i] = int32_t((i * 104729u + 7u) % uint32_t(vmax));
            // riwayat C token (tidak diukur, jalur produksi), lalu bagian yang diukur dengan mode instrumen
            auto prep = [&](int& pos) {
                reset_states(); pos = 0; int32_t o = 0;
                if (C > 0) prefill_range(hist, 0, hist.size(), pos, false, false, &o, nullptr, nullptr);
            };
            auto run = [&](int mode, const std::vector<int32_t>& seg) {
                double best = 1e30;
                for (int it = 0; it < 2; ++it) {
                    int pos = 0; int32_t o = 0;
                    prep(pos);
                    ovh_mode = mode;
                    const auto a = std::chrono::high_resolution_clock::now();
                    prefill_range(seg, 0, seg.size(), pos, true, false, &o, nullptr, nullptr);
                    best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - a).count());
                    ovh_mode = 0;
                }
                reset_states();
                return best;
            };
            long ng[G_N] = {0};
            {   for (int g = 0; g < G_N; ++g) n_disp_grp[g] = 0;
                int pos = 0; int32_t o = 0;
                prep(pos);
                ovh_count = true;
                prefill_range(pp, 0, pp.size(), pos, true, false, &o, nullptr, nullptr);
                ovh_count = false;
                for (int g = 0; g < G_N; ++g) ng[g] = n_disp_grp[g];
                reset_states(); }
            const double a = run(0, pp), e = run(3, pp);
            printf("▸ Atribusi prefill [%s] (%d tok setelah konteks %d, chunk %d): total %.1f ms = %.0f tok/s | tanpa barrier %.1f ms (barrier+drain %.0f%%)\n",
                   is_moe ? "qwen35 MoE" : "qwen35 dense", seg, C, prefill_chunk, a, seg * 1000.0 / a, e, 100.0 * (a - e) / a);
            for (int g = 0; g < G_N; ++g) {
                if (ng[g] == 0) continue;
                ovh_grp = g; const double f = run(4, pp); ovh_grp = -1;
                printf("       %-13s %5ld disp : %8.1f ms (%3.0f%%)\n", G_NAMES[g], ng[g], a - f, 100.0 * (a - f) / a);
            }
            if (C > 0) {
                const double t = run(0, tail64);
                ovh_grp = G_ATTN; const double ta = run(4, tail64); ovh_grp = -1;
                printf("       ekor 64 token setelah %d: %.1f ms (attention %.1f ms = %.0f%%)\n", C, t, t - ta, 100.0 * (t - ta) / t);
            }
            // A/B attention prefill: lama | flash | flash + split-K (ambang pf_min dinolkan selama A/B)
            if (pso_pf_flash) {
                const bool sv_f = pf_flash, sv_p = pf_pre; const int sv_min = pf_min;
                pf_min = 0;
                const int NV = pso_pf_flash_pre ? 3 : 2;
                double tm[3] = {0, 0, 0}, tt[3] = {0, 0, 0}; std::vector<float> lg[3];
                for (int v = 0; v < NV; ++v) {
                    pf_flash = v >= 1; pf_pre = v == 2;
                    tm[v] = run(0, pp);
                    { int pos = 0; int32_t o = 0; prep(pos); prefill_range(pp, 0, pp.size(), pos, true, false, &o, nullptr, nullptr); }
                    const __fp16* Lg = (const __fp16*)[b_logits contents];
                    lg[v].assign(Lg, Lg + vocab);
                    reset_states();
                    tt[v] = C > 0 ? run(0, tail64) : 0.0;
                }
                pf_flash = sv_f; pf_pre = sv_p; pf_min = sv_min;
                printf("       A/B %d tok: lama %.1f | flash %.1f ms (%+.0f%%) | +prefetch %.1f ms", seg, tm[0], tm[1], 100.0 * (tm[0] / tm[1] - 1.0), tm[2]);
                if (C > 0) printf(" || ekor 64: lama %.1f | flash %.1f | +prefetch %.1f ms", tt[0], tt[1], tt[2]);
                printf("\n");
                for (int v = 1; v < NV; ++v) {
                    int a0 = 0, a1 = 0, nd = 0; float mx = 0.0f;
                    for (int i = 0; i < vocab; ++i) {
                        if (lg[0][size_t(i)] > lg[0][size_t(a0)]) a0 = i;
                        if (lg[v][size_t(i)] > lg[v][size_t(a1)]) a1 = i;
                        const float d = std::fabs(lg[0][size_t(i)] - lg[v][size_t(i)]);
                        nd += d != 0.0f; mx = std::max(mx, d);
                    }
                    printf("       A/B logit %s vs lama: top1 %s | beda %d/%d, maks |Δ| %.4f\n", v == 1 ? "flash         " : "flash+prefetch",
                           a0 == a1 ? "sama" : "BEDA", nd, vocab, mx);
                }
                if (NV == 3) {
                    int nd = 0; for (int i = 0; i < vocab; ++i) nd += lg[1][size_t(i)] != lg[2][size_t(i)];
                    printf("       A/B logit flash+prefetch vs flash: beda %d/%d%s\n", nd, vocab, nd == 0 ? " (bit-identik)" : "");
                }
            }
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

    // 2-Level Prefix State Reuse:
    //   Level 1: Live multi-turn `cached_ids` (0ms restore!)
    //   Level 2: Baked in-RAM / disk `ram_snap` (0.4ms restore for stateless multi-user API sharing a system prompt!)
    //   Auto-captures `ram_snap` at `prefix_len` whenever a new shared system prompt is seen!
    void prefill_range(const std::vector<int32_t>& pids, size_t start, size_t end, int& pos,
                       bool run_last_head, bool want_top64, int32_t* last_out_id,
                       int32_t* last_top64_ids, float* last_top64_vals, int cap_at = -1) {
        const RepRowsParams no_rp{};
        const int chunk_max = std::max(1, std::min(prefill_chunk, int(MAX_P)));
        int32_t out_id = 0;
        int32_t t64_i[64];
        float   t64_v[64];
        for (size_t i = start; i < end; i += size_t(chunk_max)) {
            const int chunk = int(std::min<size_t>(size_t(chunk_max), end - i));
            const bool is_last = run_last_head && (i + size_t(chunk) == end);
            if (cap_at >= 0 && pos == cap_at) {   // checkpoint per pesan: salin state SEBELUM chunk ini
                StateSnapshot s;
                capture_snapshot(s, std::vector<int32_t>(pids.begin(), pids.begin() + cap_at), pos);
                ckpt_add(std::move(s));
                cap_at = -1;
            }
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

    int32_t prefill_incremental(const std::vector<int32_t>& pids, int prefix_len, int& pos_out, int& reused_out,
                                bool want_top64 = false, int32_t* last_top64_ids = nullptr, float* last_top64_vals = nullptr) {
        // Check Level 1: exact match against live cached_ids
        size_t lcp_live = 0;
        while (lcp_live < cached_ids.size() && lcp_live < pids.size() && cached_ids[lcp_live] == pids[lcp_live]) lcp_live++;
        bool hit_live = (lcp_live == cached_ids.size() && lcp_live > 0 && lcp_live < pids.size());

        // Check Level 2: exact match against baked ram_snap
        size_t lcp_snap = 0;
        if (ram_snap.valid()) {
            while (lcp_snap < ram_snap.ids.size() && lcp_snap < pids.size() && ram_snap.ids[lcp_snap] == pids[lcp_snap]) lcp_snap++;
        }
        bool hit_snap = (ram_snap.valid() && lcp_snap == ram_snap.ids.size() && lcp_snap > 0 && lcp_snap < pids.size());

        // Level 3: checkpoint per pesan — terpanjang yang id-nya prefix dari prompt baru
        const int ck_at = pending_ckpt_at; pending_ckpt_at = -1;
        last_ckpt_hit = 0;
        if (dk_on()) {   // 1.8.6.dev4: tingkat disk — hanya bila lebih panjang dari live / bake / checkpoint RAM
            size_t have = std::max(hit_live ? lcp_live : size_t(0), hit_snap ? lcp_snap : size_t(0));
            for (const auto& c : ckpts)
                if (c.ids.size() < pids.size() && c.ids.size() > have && std::equal(c.ids.begin(), c.ids.end(), pids.begin()))
                    have = c.ids.size();
            dk_promote(pids, have);
        }
        int best_c = -1; size_t lcp_ck = 0;
        for (size_t c = 0; c < ckpts.size(); ++c) {
            const auto& s = ckpts[c];
            if (s.ids.size() >= pids.size() || s.ids.size() <= lcp_ck) continue;
            if (std::equal(s.ids.begin(), s.ids.end(), pids.begin())) { best_c = int(c); lcp_ck = s.ids.size(); }
        }
        const size_t live_v = hit_live ? lcp_live : 0, snap_v = hit_snap ? lcp_snap : 0;

        size_t start = 0;
        if (hit_live && live_v >= snap_v && live_v >= lcp_ck) {
            start = lcp_live;
            reused_out = int(lcp_live);
        } else if (best_c >= 0 && lcp_ck > snap_v) {
            restore_snapshot(ckpts[size_t(best_c)]);
            ckpt_used[size_t(best_c)] = ++ckpt_clock;
            if (dk_on()) dk_touch(ckpts[size_t(best_c)].ids);
            start = lcp_ck;
            reused_out = int(lcp_ck);
            last_ckpt_hit = int(lcp_ck);
        } else if (hit_snap) {
            restore_snapshot(ram_snap);
            start = lcp_snap;
            reused_out = int(lcp_snap);
        } else {
            reset_states();
            start = 0;
            reused_out = 0;
        }

        int pos = int(start);
        int32_t out_tok = 0;

        // If caller marked a reusable system prefix (`prefix_len`) that isn't snapshotted yet, prefill to `prefix_len` and snapshot!
        if (prefix_len > 0 && size_t(prefix_len) < pids.size() && size_t(prefix_len) > start && !hit_snap) {
            prefill_range(pids, start, size_t(prefix_len), pos, false, false, nullptr, nullptr, nullptr);
            std::vector<int32_t> pfx_ids(pids.begin(), pids.begin() + prefix_len);
            capture_snapshot(ram_snap, pfx_ids, pos);
            start = size_t(prefix_len);
        }

        int cap = -1;   // titik grid chunk ≤ awal jawaban asisten, dihitung dari awal segmen jalur penuh (O)
        if (ck_at > 0 && ckpt_budget > 0) {
            const int chunk = std::max(1, std::min(prefill_chunk, int(MAX_P)));
            const int O = prefix_len > 0 && size_t(prefix_len) < pids.size() ? prefix_len : 0;
            const int b = std::min(ck_at, int(pids.size()) - 1);
            if (b > O) {
                const int g = O + ((b - O) / chunk) * chunk;
                if (g > O && g >= int(start) && (g - int(start)) % chunk == 0) cap = g;
            }
        }
        prefill_range(pids, start, pids.size(), pos, true, want_top64, &out_tok, last_top64_ids, last_top64_vals, cap);
        pos_out = pos;
        return out_tok;
    }

    void measure_step_costs(double cost[9]) {
        int32_t d_in[8] = {16, 11, 220, 17, 11, 220, 18, 11}, d_out[8];
        const RepRowsParams no_rp{};
        for (int w = 0; w < 2; ++w) { run_step_m(d_in, 4, 32, d_out, true, no_rp); pending_dn_commit = 0; }
        for (int m : {1, 2, 3, 4, 6, 8}) {   // dev9: n3 diukur (dulu interpolasi n2–n4; w16m membuat M=3 jauh di bawah garis itu)
            std::vector<double> ts;
            for (int it = 0; it < 5; ++it) {
                auto a = std::chrono::high_resolution_clock::now();
                run_step_m(d_in, m, 32, d_out, true, no_rp);
                pending_dn_commit = 0;
                ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - a).count());
            }
            std::sort(ts.begin(), ts.end());
            cost[m] = ts[ts.size() / 2];
        }
        for (int m = 5; m <= 7; m += 2) cost[m] = 0.5 * (cost[m-1] + cost[m+1]);
        reset_states();
    }

    // ─── --qmv-bench: biaya qmv 4-bit jalur PRODUKSI untuk M = 1..4 (alat untuk eksperimen kernel verifikasi) ───
    // Memutar tensor yang sama dari semua layer (bobot dari DRAM seperti decode; satu tensor berulang dilayani cache SLC
    // 48 MB → terlalu cepat). Identik: keluaran dibandingkan bit demi bit dengan jalur M=1 per baris.
    // B3 (diukur, ditolak): w16t (x di threadgroup) 2.05× / 3.00× / 4.43× dan w16m MM=3/4 9.5× / 12.8× vs produksi
    // 1.43× / 2.77× / 3.28× (27B). Varian dikeluarkan; tambahkan kembali di enc_var bila menguji desain baru.
    id<MTLLibrary> lib_keep = nil;
    void bench_qmv() {
        if (!lib_keep) return;
        struct Kind { const char* name; std::vector<const QTensor*> ts; };
        std::vector<Kind> kinds;
        auto pick = [&](const char* nm, const QTensor LayerMeta::* f) {
            Kind k{nm, {}};
            for (const auto& L : layers) { const QTensor& q = L.*f; if (q.N > 0 && q.bits == 4 && w16_ok(q)) k.ts.push_back(&q); }
            if (!k.ts.empty()) kinds.push_back(k);
        };
        pick("gate", &LayerMeta::gate); pick("up", &LayerMeta::up); pick("down", &LayerMeta::down);
        pick("q", &LayerMeta::q); pick("o", &LayerMeta::o); pick("in_qkv", &LayerMeta::in_qkv); pick("out_p", &LayerMeta::out_p);
        pick("sh_gp", &LayerMeta::sh_gp); pick("sh_dp", &LayerMeta::sh_dp);
        if (kinds.empty()) { printf("▸ qmv-bench: tidak ada tensor 4-bit w16 di model ini\n"); return; }
        int maxK = 0, maxN = 0;
        for (const auto& k : kinds) for (const QTensor* t : k.ts) { maxK = std::max(maxK, t->K); maxN = std::max(maxN, t->N); }
        auto nb = [&](size_t n) { return [dev newBufferWithLength:n options:MTLResourceStorageModeShared]; };   // mkbuf hanya ada di load()
        id<MTLBuffer> bx = nb(size_t(4) * size_t(maxK) * 2), bo = nb(size_t(4) * size_t(maxN) * 2), br = nb(size_t(4) * size_t(maxN) * 2);
        {   uint32_t st = 12345u; __fp16* xh = (__fp16*)[bx contents];
            for (size_t i = 0; i < size_t(4) * size_t(maxK); ++i) { st = st * 1664525u + 1013904223u; xh[i] = __fp16(float(int(st >> 9) % 2001 - 1000) / 4000.0f); } }
        // varian: 0 = jalur produksi (enc_qmv). Desain kernel baru: tambahkan cabang var ≥ 1 di sini (lihat riwayat B3).
        auto enc_var = [&](id<MTLComputeCommandEncoder> e, int var, int M, const QTensor& qt, id<MTLBuffer> out) -> bool {
            if (var != 0) return false;
            enc_qmv(e, M, bx, qt, out, false);
            return true;
        };
        // ms per dispatch (terbaik dari 3), memutar semua layer jenis ini; −1 bila varian tidak ada
        auto timed = [&](const Kind& k, int var, int M) -> double {
            double best = 1e30;
            for (int t = 0; t < 4; ++t) {   // t = 0: pemanasan
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                const int reps = std::max(1, 192 / int(k.ts.size()));
                for (int r = 0; r < reps; ++r) for (const QTensor* qt : k.ts) if (!enc_var(e, var, M, *qt, bo)) { [e endEncoding]; return -1; }
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (t > 0) best = std::min(best, ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0 / double(reps * int(k.ts.size())));
            }
            return best;
        };
        // identik: varian vs M=1 per baris, tensor layer pertama
        auto same = [&](const Kind& k, int var, int M) -> int {   // 1 identik, 0 beda, −1 tidak ada
            const QTensor& qt = *k.ts[0];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            for (int m = 0; m < M; ++m) enc_qmv(e, 1, bx, qt, br, false, m, m);
            const bool ok = enc_var(e, var, M, qt, bo);
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (!ok) return -1;
            return memcmp([bo contents], [br contents], size_t(M) * size_t(qt.N) * 2) == 0 ? 1 : 0;
        };
        const char* vn[1] = {"produksi"};
        const int NV = 1;
        printf("▸ qmv-bench 4-bit (memutar semua layer → bobot dari DRAM; µs per tensor, × = terhadap M=1, '=' identik bit dengan M=1 per baris):\n");
        double gsum[5][1] = {{0}}; int gcnt[5][1] = {{0}};
        for (const auto& k : kinds) {
            const QTensor& q0 = *k.ts[0];
            const double t1 = timed(k, 0, 1);
            const double mb = (double(q0.N) * q0.K / 2 + 2.0 * q0.N * (q0.K >> q0.gs_shift) * 2) / 1e6;
            printf("  %-7s N=%-6d K=%-6d ×%-3zu  M=1 %8.1f µs (%5.0f GB/s)\n", k.name, q0.N, q0.K, k.ts.size(), t1 * 1000, mb / t1);
            for (int M = 2; M <= 4; ++M) {
                printf("            M=%d", M);
                for (int var = 0; var < NV; ++var) {
                    const double tm = timed(k, var, M);
                    if (tm < 0) { printf("  %s —", vn[var]); continue; }
                    const int sm = same(k, var, M);
                    printf("  %s %7.1f (%4.2f×%s)", vn[var], tm * 1000, tm / t1, sm == 1 ? " =" : " ≠");
                    gsum[M][var] += std::log(tm / t1); gcnt[M][var]++;
                }
                printf("\n");
            }
        }
        printf("▸ rata-rata geometris × terhadap M=1 (semua jenis tensor):\n");
        for (int M = 2; M <= 4; ++M) {
            printf("    M=%d", M);
            for (int var = 0; var < NV; ++var) if (gcnt[M][var]) printf("  %s %.2f×", vn[var], std::exp(gsum[M][var] / gcnt[M][var]));
            printf("\n");
        }
    }

    void profile_xray(const double cost[9]) {
        const RepRowsParams no_rp{};
        int32_t d_in[8] = {16, 11, 220, 17, 11, 220, 18, 11}, o_out[8];
        for (int w = 0; w < 2; ++w) { run_step_m(d_in, 8, 32, o_out, true, no_rp); pending_dn_commit = 0; }

        auto tm = [&](auto fn) {
            for (int w = 0; w < 2; ++w) { auto cb = [queue commandBuffer]; auto e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; fn(e); [e endEncoding]; [cb commit]; [cb waitUntilCompleted]; }
            std::vector<double> ts;
            for (int it = 0; it < 9; ++it) {
                auto cb = [queue commandBuffer]; auto e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                fn(e); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                ts.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1000.0);
            }
            std::sort(ts.begin(), ts.end());
            return ts[ts.size() / 2];
        };

        double t_dn = tm([&](id<MTLComputeCommandEncoder> e){ for (int l=0;l<n_layers;++l) if (layers[l].type==0) enc_layer_attn(e, 1, l, 128); });
        double t_fa = tm([&](id<MTLComputeCommandEncoder> e){ for (int l=0;l<n_layers;++l) if (layers[l].type==1) enc_layer_attn(e, 1, l, 128); });
        double t_ff = tm([&](id<MTLComputeCommandEncoder> e){ for (int l=0;l<n_layers;++l) enc_layer_ffn(e, 1, l); });
        double t_hd = tm([&](id<MTLComputeCommandEncoder> e){ enc_qmv(e, 1, b_xn, lm_head, b_logits, false); });

        // 1.8.4.dev5: baris M=2 (verifikasi draft 1 token) — mencari komponen penyebab n2 ≈ 1.8 × n1
        double t_dn2 = tm([&](id<MTLComputeCommandEncoder> e){ for (int l=0;l<n_layers;++l) if (layers[l].type==0) enc_layer_attn(e, 2, l, 128); });
        double t_fa2 = tm([&](id<MTLComputeCommandEncoder> e){ for (int l=0;l<n_layers;++l) if (layers[l].type==1) enc_layer_attn(e, 2, l, 128); });
        double t_ff2 = tm([&](id<MTLComputeCommandEncoder> e){ for (int l=0;l<n_layers;++l) enc_layer_ffn(e, 2, l); });
        double t_hd2 = tm([&](id<MTLComputeCommandEncoder> e){ enc_qmv(e, 2, b_xn, lm_head, b_logits, false); });
        double t_dn8 = tm([&](id<MTLComputeCommandEncoder> e){ for (int l=0;l<n_layers;++l) if (layers[l].type==0) enc_layer_attn(e, 8, l, 128); });
        double t_fa8 = tm([&](id<MTLComputeCommandEncoder> e){ for (int l=0;l<n_layers;++l) if (layers[l].type==1) enc_layer_attn(e, 8, l, 128); });
        double t_ff8 = tm([&](id<MTLComputeCommandEncoder> e){ for (int l=0;l<n_layers;++l) enc_layer_ffn(e, 8, l); });
        double t_hd8 = tm([&](id<MTLComputeCommandEncoder> e){ enc_qmv(e, 8, b_xn, lm_head, b_logits, false); });

        printf("\n▸ bihaba-serve GPU X-Ray Profile (ALL %dL @ M=1 & M=8 3D-MoE+MMA, pos=128, topK=%d):\n", n_layers, top_k);
        printf("   M=1 (Burst)  : DeltaNet=%.2fms | FullAttn-256=%.2fms | %s=%.2fms | Head(%dK)=%.2fms  (sum=%.2fms)\n",
               t_dn, t_fa, is_moe ? "MoE(256-Exp)" : "Dense-FFN", t_ff, vocab / 1000, t_hd, t_dn + t_fa + t_ff + t_hd);
        printf("   M=2 (Verify) : DeltaNet=%.2fms | FullAttn-256=%.2fms | %s=%.2fms | Head(%dK)=%.2fms  (sum=%.2fms)\n",
               t_dn2, t_fa2, is_moe ? "MoE(256-Exp)" : "Dense-FFN", t_ff2, vocab / 1000, t_hd2, t_dn2 + t_fa2 + t_ff2 + t_hd2);
        printf("   M=8 (3D-MMA) : DeltaNet=%.2fms | FullAttn-256=%.2fms | %s=%.2fms | Head(%dK)=%.2fms  (sum=%.2fms)\n",
               t_dn8, t_fa8, is_moe ? "MoE(256-Exp)" : "Dense-FFN", t_ff8, vocab / 1000, t_hd8, t_dn8 + t_fa8 + t_ff8 + t_hd8);
        {   // dev12: atribusi M=3
            double t_dn3 = tm([&](id<MTLComputeCommandEncoder> e){ for (int l=0;l<n_layers;++l) if (layers[l].type==0) enc_layer_attn(e, 3, l, 128); });
            double t_fa3 = tm([&](id<MTLComputeCommandEncoder> e){ for (int l=0;l<n_layers;++l) if (layers[l].type==1) enc_layer_attn(e, 3, l, 128); });
            double t_ff3 = tm([&](id<MTLComputeCommandEncoder> e){ for (int l=0;l<n_layers;++l) enc_layer_ffn(e, 3, l); });
            double t_hd3 = tm([&](id<MTLComputeCommandEncoder> e){ enc_qmv(e, 3, b_xn, lm_head, b_logits, false); });
            printf("   M=3 (Verify) : DeltaNet=%.2fms | FullAttn-256=%.2fms | %s=%.2fms | Head(%dK)=%.2fms  (sum=%.2fms)\n",
                   t_dn3, t_fa3, is_moe ? "MoE(256-Exp)" : "Dense-FFN", t_ff3, vocab / 1000, t_hd3, t_dn3 + t_fa3 + t_ff3 + t_hd3);
        }
        printf("▸ Zero-Copy Speculative Chunked Step Latency (M=1..8):\n   ");
        for (int m : {1, 2, 3, 4, 6, 8}) {
            printf("n%d=%.2fms(%.2f×, ceil %.0f tok/s)  ", m, cost[m], cost[m] / cost[1], m * 1000.0 / cost[m]);
        }
        printf("\n\n");
        reset_states();
    }
};

struct SpecStats {
    std::vector<int32_t> tokens;
    double prefill_ms = 0.0, decode_ms = 0.0;
    double gpu_ms = 0.0, enc_ms = 0.0;   // decode: jumlah durasi GPU command buffer + waktu CPU encode per langkah
    int reused = 0, steps = 0, proposed = 0, accepted = 0;
};

static int choose_best_k(double alpha, const double cost[9], int max_k) {
    int best_k = 0;
    double best_tps = 1.0 / cost[1];
    for (int k = 1; k <= max_k; ++k) {
        double et = (alpha >= 0.999) ? (k + 1.0) : (1.0 - std::pow(alpha, k + 1)) / (1.0 - alpha);
        double tps = et / cost[k + 1];
        if (tps > best_tps) { best_tps = tps; best_k = k; }
    }
    return best_k;
}

// Compute filtered target distribution over sorted Top-64 logits (temperature, top_k, min_p, top_p)
static void build_target_probs(const float vals[64], const SamplingConfig& sc, float probs[64]) {
    if (sc.temperature <= 1e-4f) {
        probs[0] = 1.0f;
        for (int i = 1; i < 64; ++i) probs[i] = 0.0f;
        return;
    }
    const float inv_t = 1.0f / sc.temperature;
    const float mx = vals[0];
    float sum = 0.0f;
    for (int i = 0; i < 64; ++i) {
        float p = (vals[i] > -1e20f) ? std::exp((vals[i] - mx) * inv_t) : 0.0f;
        probs[i] = p;
        sum += p;
    }
    const float inv_s = 1.0f / std::max(sum, 1e-12f);
    for (int i = 0; i < 64; ++i) probs[i] *= inv_s;

    int k_lim = (sc.top_k > 0 && sc.top_k < 64) ? sc.top_k : 64;
    for (int i = k_lim; i < 64; ++i) probs[i] = 0.0f;

    if (sc.min_p > 0.0f) {
        float thresh = probs[0] * sc.min_p;
        for (int i = 1; i < k_lim; ++i) if (probs[i] < thresh) probs[i] = 0.0f;
    }
    if (sc.top_p > 0.0f && sc.top_p < 1.0f) {
        float csum = 0.0f;
        bool cut = false;
        for (int i = 0; i < k_lim; ++i) {
            if (cut) { probs[i] = 0.0f; continue; }
            csum += probs[i];
            if (csum >= sc.top_p) cut = true;
        }
    }
    float fsum = 0.0f;
    for (int i = 0; i < 64; ++i) fsum += probs[i];
    if (fsum <= 1e-12f) {
        probs[0] = 1.0f;
        for (int i = 1; i < 64; ++i) probs[i] = 0.0f;
    } else {
        float inv_f = 1.0f / fsum;
        for (int i = 0; i < 64; ++i) probs[i] *= inv_f;
    }
}

static int32_t sample_categorical(const int32_t ids[64], const float probs[64], std::mt19937& rng, int exclude_idx = -1) {
    float total = 0.0f;
    for (int i = 0; i < 64; ++i) if (i != exclude_idx) total += probs[i];
    if (total <= 1e-12f) return ids[0];
    std::uniform_real_distribution<float> dist(0.0f, total);
    float r = dist(rng), acc = 0.0f;
    for (int i = 0; i < 64; ++i) {
        if (i == exclude_idx) continue;
        acc += probs[i];
        if (r <= acc) return ids[i];
    }
    return ids[0];
}

// 1.9.1.dev: salinan generate_lockstep engine transformer (API engine sama: prefill_incremental/run_step_m top-64).
// Tanpa spekulasi/pipa/checkpoint. Constrained decoding (lockstep, response_format JSON / tool call): tiap langkah engine mengirim top-64 kandidat
// {"cand":[id…],"lv":[logit…]} lalu MENUNGGU satu baris dari Python: {"allow":[indeks…]} (hanya kandidat itu yang
// boleh — sampling dengan kode yang sama: suhu/top-k/top-p/min-p/seed; greedy = kandidat sah tertinggi),
// {"force":id} (token di luar top-64, mis. karakter struktural wajib), atau {"stop":true}. Token terpilih dikirim
// {"tok":id}. Tanpa spekulasi/pipa (tiap token butuh keputusan grammar). Kembali jumlah token.
static int generate_lockstep(Qwen35Engine& eng, const std::vector<int32_t>& pids, int prefix_len, int max_tokens,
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

static SpecStats generate_adaptive(
    Qwen35Engine& eng, const std::vector<int32_t>& pids, int prefix_len, int max_tokens,
    int max_spec, const SamplingConfig& sc, const double cost[9], bool stream_stdout, bool ignore_eos = false)
{
    SpecStats st;
    const bool do_sample = (sc.temperature > 1e-4f);
    std::mt19937 rng(sc.seed ? sc.seed : uint32_t(std::chrono::high_resolution_clock::now().time_since_epoch().count()));
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    int pos = 0;
    int32_t t64_ids[8 * 64];
    float   t64_vals[8 * 64];

    auto tp0 = std::chrono::high_resolution_clock::now();
    int32_t nxt = eng.prefill_incremental(pids, prefix_len, pos, st.reused, do_sample, t64_ids, t64_vals);
    st.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tp0).count();

    if (do_sample) {
        float probs[64];
        build_target_probs(t64_vals, sc, probs);
        nxt = sample_categorical(t64_ids, probs, rng);
    }

    FastSuffixSpeculator sfx;
    for (int32_t t : pids) sfx.push(t);
    sfx.push(nxt);

    st.tokens.push_back(nxt);
    if (stream_stdout) { printf("{\"tok\":%d}\n", nxt); fflush(stdout); }

    OrderAlpha oa_local;
    const bool carry_oa = stream_stdout && !g_req_fresh_oa;
    if (carry_oa) g_daemon_oa.forget(0.95);
    OrderAlpha& oa = carry_oa ? g_daemon_oa : oa_local;   // daemon: dibawa antar-permintaan; bench: segar (deterministik)
    int32_t batch[8], out_ids[8];
    auto td0 = std::chrono::high_resolution_clock::now();

    while ((ignore_eos || !eng.is_eos(nxt)) && int(st.tokens.size()) < max_tokens && pos < eng.max_seq - 9 && !g_cancel.load(std::memory_order_relaxed)) {
        int rem = max_tokens - int(st.tokens.size());
        const int ord = (max_spec > 0) ? sfx.match_order() : 0;
        // 1.8.4.dev10: orde tanpa bukti (A+R < 1: belum pernah dicoba di proses ini, atau sudah meluruh) → percobaan
        // pertama dibatasi k ≤ explore_k (2). Prior 0.85 dulu langsung memilih k = 7 (n8 ±55 ms): satu tebakan gagal = ±37 ms.
        // Dengan w16m (dev9) k = 2 hanya ±+13 ms; bila diterima, A naik dan langkah berikutnya memakai k penuh.
        const int explore_k = g_explore_k;
        const int kmax = (ord && oa.A[ord] + oa.R[ord] < 1.0) ? std::min(max_spec, explore_k) : max_spec;
        const int kk = ord ? std::min(choose_best_k(oa.alpha(ord), cost, kmax), rem) : 0;
        auto draft = sfx.propose(kk);
        int M = 1 + int(draft.size());
        batch[0] = nxt;
        for (int i = 0; i < int(draft.size()); ++i) batch[1 + i] = draft[i];
        st.proposed += (M - 1);

        const RepRowsParams rp = build_rep_rows(st.tokens, batch, M, eng.vocab, sc.rep_pen);
        if (eng.pipe_ready() && !do_sample && M == 1 && !rep_active(rp) && rem >= 2) {
            // 1.8.6.dev2: rantai greedy berpipa (salinan pola engine transformer 1.8.4.dev18). Tiap langkah = konsumsi
            // nxt di pos → satu token; langkah berikutnya sudah dikirim sebelum token itu dibaca CPU. Keluar ke loop biasa
            // bila spekulasi punya draf. Berhenti (EOS/max/cancel/yield): langkah yang sedang jalan dibuang lewat
            // pipe_discard → state DeltaNet/conv kembali ke sebelum langkah itu, jadi cached_ids, snap_end dan
            // kelanjutan setelah yield sama persis dengan jalur tanpa pipa.
            auto want_draft_after = [&]() -> bool {
                const int o = (max_spec > 0) ? sfx.match_order() : 0;
                if (!o) return false;
                const int km = (oa.A[o] + oa.R[o] < 1.0) ? std::min(max_spec, g_explore_k) : max_spec;
                return choose_best_k(oa.alpha(o), cost, km) > 0;
            };
            int slot = 0;
            eng.pipe_submit(&nxt, 0, pos, slot);
            while (true) {
                const bool chain = int(st.tokens.size()) + 1 < max_tokens && pos + 1 < eng.max_seq - 9;
                if (chain) eng.pipe_submit(nullptr, slot, pos + 1, slot ^ 1);
                const int32_t tok = eng.pipe_wait(slot);
                st.steps++; st.gpu_ms += eng.last_gpu_ms; st.enc_ms += eng.last_enc_ms;
                eng.cached_ids.push_back(nxt); pos += 1;
                st.tokens.push_back(tok); sfx.push(tok); nxt = tok;
                if (stream_stdout) { printf("{\"tok\":%d}\n", tok); fflush(stdout); }
                if (!chain) break;
                const bool stop = (!ignore_eos && eng.is_eos(tok)) || int(st.tokens.size()) >= max_tokens
                               || g_cancel.load(std::memory_order_relaxed);
                if (stop) { eng.pipe_discard(slot ^ 1); break; }   // state kembali; KV di pos (di luar cached_ids) tertimpa nanti
                const bool draft_next = want_draft_after();
                slot ^= 1;
                if (draft_next) {                                    // selesaikan langkah yang sedang jalan, lalu ke loop biasa
                    const int32_t t2 = eng.pipe_wait(slot);
                    st.steps++; st.gpu_ms += eng.last_gpu_ms; st.enc_ms += eng.last_enc_ms;
                    eng.cached_ids.push_back(nxt); pos += 1;
                    st.tokens.push_back(t2); sfx.push(t2); nxt = t2;
                    if (stream_stdout) { printf("{\"tok\":%d}\n", t2); fflush(stdout); }
                    break;
                }
            }
            continue;
        }
        eng.run_step_m(batch, M, pos, out_ids, true, rp, nullptr, do_sample, t64_ids, t64_vals);
        st.steps++; st.gpu_ms += eng.last_gpu_ms; st.enc_ms += eng.last_enc_ms;

        std::vector<int32_t> emitted;
        int acc = 0;
        bool was_rejected = false;

        if (!do_sample) {
            while (acc < M - 1 && batch[1 + acc] == out_ids[acc]) {
                emitted.push_back(out_ids[acc]);
                acc++;
            }
            emitted.push_back(out_ids[acc]);
            was_rejected = (acc < M - 1);
        } else {
            // 100% Lossless Speculative Rejection Sampling for Deterministic Draft (q(d) = 1)!
            bool rejected = false;
            for (int i = 0; i < M - 1; ++i) {
                float probs[64];
                build_target_probs(t64_vals + i * 64, sc, probs);
                int32_t d_tok = batch[1 + i];
                int d_idx = -1;
                for (int j = 0; j < 64; ++j) if (t64_ids[i * 64 + j] == d_tok) { d_idx = j; break; }
                float p_d = (d_idx >= 0) ? probs[d_idx] : 0.0f;
                if (u01(rng) < p_d) {
                    emitted.push_back(d_tok);
                    acc++;
                } else {
                    int32_t corr = sample_categorical(t64_ids + i * 64, probs, rng, d_idx);
                    emitted.push_back(corr);
                    rejected = true;
                    was_rejected = true;
                    break;
                }
            }
            if (!rejected) {
                // Bonus token from position M-1!
                float probs[64];
                build_target_probs(t64_vals + (M - 1) * 64, sc, probs);
                emitted.push_back(sample_categorical(t64_ids + (M - 1) * 64, probs, rng));
            }
        }

        st.accepted += acc;
        int n_emit = int(emitted.size());
        int n_keep = n_emit;
        for (int i = 0; i < n_emit; ++i) {
            if ((!ignore_eos && eng.is_eos(emitted[i])) || int(st.tokens.size()) + i + 1 >= max_tokens) {
                n_keep = i + 1;
                break;
            }
        }

        if (M > 1) eng.pending_dn_commit = n_keep;
        if (ord > 0 && M > 1) oa.update(ord, acc, was_rejected);

        for (int i = 0; i < n_keep; ++i) eng.cached_ids.push_back(batch[i]);

        for (int i = 0; i < n_keep; ++i) {
            int32_t tok = emitted[i];
            st.tokens.push_back(tok);
            sfx.push(tok);
            nxt = tok;
            if (stream_stdout) { printf("{\"tok\":%d}\n", tok); fflush(stdout); }
        }
        pos += n_keep;
    }

    st.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - td0).count();
    return st;
}

#include "vision.h"

// ── vision V4: siapkan konteks gambar untuk satu permintaan ──
// pids berisi SATU token pad per gambar (urutan = urutan paths). Tiap gambar: preprocess + ViT (cache per path),
// token pad diekspansi menjadi N/4 token, posisi MRoPE dihitung seperti get_rope_index mlx-vlm, embedding digabung.
struct VisEmbCache { std::vector<float> emb; int gh2 = 0, gw2 = 0; };
static std::unordered_map<std::string, VisEmbCache> g_vis_cache;
static std::vector<std::string> g_vis_cache_order;

static bool vis_prepare(Qwen35Engine& eng, VisionTower& vt, const std::string& model_dir, std::vector<int32_t>& pids,
                        const std::vector<std::string>& paths, int img_tok, std::string& err, double* vit_ms_out = nullptr) {
    int n_pad = 0;
    for (int32_t t : pids) n_pad += (t == img_tok);
    if (n_pad != int(paths.size())) { err = "jumlah token gambar (" + std::to_string(n_pad) + ") ≠ jumlah gambar (" + std::to_string(paths.size()) + ")"; return false; }
    VisionPreCfg vc; vision_read_cfg(model_dir, vc);
    double vit_ms = 0.0;
    std::vector<const VisEmbCache*> embs;
    for (const std::string& pth : paths) {
        auto it = g_vis_cache.find(pth);
        if (it == g_vis_cache.end()) {
            VisionPreOut vo;
            if (!vision_preprocess(pth, vc, vo, err)) return false;
            VisEmbCache ce; double gms = 0.0;
            if (!vt.run(vo, ce.emb, &gms)) { err = vt.err; return false; }
            vit_ms += gms;
            ce.gh2 = vo.grid_h / vc.merge; ce.gw2 = vo.grid_w / vc.merge;
            if (g_vis_cache_order.size() >= 8) { g_vis_cache.erase(g_vis_cache_order.front()); g_vis_cache_order.erase(g_vis_cache_order.begin()); }
            g_vis_cache_order.push_back(pth);
            it = g_vis_cache.emplace(pth, std::move(ce)).first;
        }
        embs.push_back(&it->second);
    }
    if (vt.out_hidden != eng.dim) { err = "out_hidden vision ≠ dim model"; return false; }
    std::vector<int32_t> ex; std::vector<int32_t> pos3;
    Qwen35Engine::VisCtx vx; vx.active = true;
    size_t total_rows = 0;
    for (auto* ce : embs) total_rows += ce->emb.size() / size_t(vt.out_hidden);
    int cur = 0, k = 0, row = 0;
    for (int32_t t : pids) {
        if (t != img_tok) { ex.push_back(t); pos3.insert(pos3.end(), {cur, cur, cur}); cur++; continue; }
        const VisEmbCache& ce = *embs[size_t(k++)];
        const int cnt = ce.gh2 * ce.gw2;
        vx.spans.push_back({int(ex.size()), cnt, row});
        vx.paths.push_back(paths[size_t(k - 1)]);
        for (int j = 0; j < cnt; ++j) { ex.push_back(img_tok); pos3.insert(pos3.end(), {cur, cur + j / ce.gw2, cur + j % ce.gw2}); }
        cur += std::max(ce.gh2, ce.gw2);
        row += cnt;
    }
    vx.plen = int(ex.size());
    vx.delta = cur - vx.plen;
    vx.pos3 = std::move(pos3);
    vx.emb = [eng.dev newBufferWithLength:std::max<size_t>(total_rows * size_t(eng.dim) * 2, 16) options:MTLResourceStorageModeShared];
    uint16_t* h = (uint16_t*)[vx.emb contents];
    size_t o = 0;
    for (auto* ce : embs) for (float v : ce->emb) h[o++] = f32_to_f16_bits(v);
    eng.vis = std::move(vx);
    pids.swap(ex);
    if (vit_ms_out) *vit_ms_out = vit_ms;
    return true;
}

int main(int argc, char** argv) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    {   // SA_RESTART: read() stdin & write() stdout yang terinterupsi dilanjutkan, bukan gagal EINTR
        struct sigaction sa{};
        sa.sa_handler = on_sigusr1; sa.sa_flags = SA_RESTART; sigemptyset(&sa.sa_mask);
        sigaction(SIGUSR1, &sa, nullptr);
        struct sigaction sy{};
        sy.sa_handler = on_sigusr2; sy.sa_flags = SA_RESTART; sigemptyset(&sy.sa_mask);
        sigaction(SIGUSR2, &sy, nullptr);
    }
    @autoreleasepool {
        if (argc < 2) {
            printf("Usage (Direct Zero-Copy ~/models/<dir>):\n");
            printf("  Profile: %s <model_dir> --profile [--bench 128] [--top-k 4] [--spec 7] [--max-seq 4096]\n", argv[0]);
            printf("  Daemon:  %s <model_dir> --daemon [--state <baked.tstate>] [--top-k 4] [--spec 7] [--rep-penalty 1.0]\n", argv[0]);
            printf("  Opsi:    --prefill-chunk 128 (1..512; 8 = perilaku lama) --max-seq 4096 --temp 0\n");
            return 1;
        }
        std::string model_path = argv[1], state_path = "";
        bool do_profile = false, daemon_mode = false, willneed = false, do_qmv_bench = false;
        int bench_toks = 0, override_topk = 0, max_spec = 7, req_max_seq = 4096, prefill_chunk = 128;
        SamplingConfig def_sc;
        for (int i = 2; i < argc; ++i) {
            if (strcmp(argv[i], "--profile") == 0) do_profile = true;
            if (strcmp(argv[i], "--qmv-bench") == 0) do_qmv_bench = true;
            else if (strcmp(argv[i], "--daemon") == 0) daemon_mode = true;
            else if (strcmp(argv[i], "--willneed") == 0) willneed = true;
            else if (strcmp(argv[i], "--bench") == 0 && i + 1 < argc) bench_toks = atoi(argv[++i]);
            else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) override_topk = atoi(argv[++i]);
            else if (strcmp(argv[i], "--spec") == 0 && i + 1 < argc) max_spec = std::min(7, std::max(0, atoi(argv[++i])));
            else if (strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) req_max_seq = atoi(argv[++i]);
            else if (strcmp(argv[i], "--state") == 0 && i + 1 < argc) state_path = argv[++i];
            else if (strcmp(argv[i], "--rep-penalty") == 0 && i + 1 < argc) def_sc.rep_pen = atof(argv[++i]);
            else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) def_sc.temperature = atof(argv[++i]);
            else if (strcmp(argv[i], "--prefill-chunk") == 0 && i + 1 < argc)
                prefill_chunk = std::min(int(Qwen35Engine::MAX_P), std::max(1, atoi(argv[++i])));
        }
        if (req_max_seq < 64) { fprintf(stderr, "--max-seq minimal 64\n"); return 1; }
        // 1.7.6.dev7 — vision V2: preprocessing + vision tower (tanpa memuat model teks)
        //   bihaba-qwen35 <model_dir> --vision-vit <gambar> <keluaran.f32>   → embedding gambar [N/4, out_hidden]
        for (int i = 2; i + 2 < argc; ++i) if (strcmp(argv[i], "--vision-vit") == 0) {
            VisionPreCfg vc; vision_read_cfg(model_path, vc);
            VisionPreOut vo; std::string err;
            if (!vision_preprocess(argv[i + 1], vc, vo, err)) { fprintf(stderr, "vision: %s\n", err.c_str()); return 1; }
            VisionTower vt;
            if (!vt.load(model_path, MTLCreateSystemDefaultDevice())) { fprintf(stderr, "vision: %s\n", vt.err.c_str()); return 1; }
            std::vector<float> emb; double gms = 0.0;
            auto t0 = std::chrono::high_resolution_clock::now();
            if (!vt.run(vo, emb, &gms)) { fprintf(stderr, "vision: %s\n", vt.err.c_str()); return 1; }
            const double wms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
            FILE* f = fopen(argv[i + 2], "wb");
            if (!f) { fprintf(stderr, "vision: tidak bisa menulis %s\n", argv[i + 2]); return 1; }
            fwrite(emb.data(), sizeof(float), emb.size(), f); fclose(f);
            printf("▸ vision-vit: grid [%d, %d, %d] → embedding [%zu, %d] | muat bobot %.0f ms | ViT GPU %.1f ms (total %.1f ms)\n",
                   vo.grid_t, vo.grid_h, vo.grid_w, emb.size() / size_t(vt.out_hidden), vt.out_hidden, vt.load_ms, gms, wms);
            return 0;
        }
        // 1.7.6.dev6 — vision V1: preprocessing saja (tanpa memuat model), untuk dicek terhadap acuan mlx-vlm
        //   bihaba-qwen35 <model_dir> --vision-pre <gambar> <keluaran.f32>
        for (int i = 2; i + 2 < argc; ++i) if (strcmp(argv[i], "--vision-pre") == 0) {
            VisionPreCfg vc; vision_read_cfg(model_path, vc);
            VisionPreOut vo; std::string err;
            auto t0 = std::chrono::high_resolution_clock::now();
            if (!vision_preprocess(argv[i + 1], vc, vo, err)) { fprintf(stderr, "vision: %s\n", err.c_str()); return 1; }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
            FILE* f = fopen(argv[i + 2], "wb");
            if (!f) { fprintf(stderr, "vision: tidak bisa menulis %s\n", argv[i + 2]); return 1; }
            fwrite(vo.pix.data(), sizeof(float), vo.pix.size(), f); fclose(f);
            printf("▸ vision-pre: %dx%d → %dx%d | grid_thw [%d, %d, %d] | pixel_values [%zu, %d] | %.1f ms\n",
                   vo.src_w, vo.src_h, vo.width, vo.height, vo.grid_t, vo.grid_h, vo.grid_w,
                   vo.pix.size() / size_t(3 * vc.temporal * vc.patch * vc.patch), 3 * vc.temporal * vc.patch * vc.patch, ms);
            return 0;
        }

        if (daemon_mode) {
            const char* av = getenv("BIHABA_KISI_AWAL");
            g_kisi_awal = av ? std::max(0, std::min(16, atoi(av))) : 0;
        }
        Qwen35Engine eng;
        eng.prefill_chunk = prefill_chunk;
        if (!eng.load(model_path, override_topk, willneed, req_max_seq)) return 1;
        eng.ckpt_disk_init();   // 1.8.6.dev4: opt-in BIHABA_CKPT_DIR

        // Bihaba engine — KISI cek_logit: --dump-logits IDS.i32 OUT.f32
        //   per-token forward (decode path) → logits of every position as f32 LE [T, vocab] for the KISI package's
        //   cek_logit.py; then a single prefill of the whole prompt (timed) whose last-position logits are compared with
        //   the per-token path (spec question C9: consistency across prefill splits).
        for (int i = 2; i + 2 < argc; ++i) if (strcmp(argv[i], "--dump-logits") == 0) {
            FILE* fi = fopen(argv[i + 1], "rb");
            if (!fi) { perror(argv[i + 1]); return 1; }
            std::vector<int32_t> ids;
            int32_t v;
            while (fread(&v, 4, 1, fi) == 1) ids.push_back(v);
            fclose(fi);
            const int T = int(ids.size());
            if (T < 1 || T > eng.max_seq - 8 || T > int(Qwen35Engine::MAX_P)) { fprintf(stderr, "panjang ids %d tidak didukung\n", T); return 1; }
            for (int32_t t : ids) if (t < 0 || t >= eng.vocab) { fprintf(stderr, "id token %d di luar vocab\n", t); return 1; }
            FILE* fo = fopen(argv[i + 2], "wb");
            if (!fo) { perror(argv[i + 2]); return 1; }
            const RepRowsParams rp{};
            std::vector<float> row(size_t(eng.vocab)), last_tok(size_t(eng.vocab));
            eng.reset_states();
            int32_t out_id = 0;
            const auto t0 = std::chrono::steady_clock::now();
            for (int t = 0; t < T; ++t) {
                eng.run_step_m(&ids[size_t(t)], 1, t, &out_id, true, rp);
                const uint16_t* lg = (const uint16_t*)[eng.b_logits contents];
                for (int k = 0; k < eng.vocab; ++k) row[size_t(k)] = f16_bits_to_f32(lg[k]);
                fwrite(row.data(), 4, row.size(), fo);
            }
            const double tok_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            fclose(fo);
            last_tok = row;
            eng.reset_states();
            const auto t1 = std::chrono::steady_clock::now();
            eng.run_step_m(ids.data(), T, 0, &out_id, true, rp, nullptr, false, nullptr, nullptr, /*prefill=*/true, /*head_last_only=*/true);
            const double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
            const uint16_t* lg = (const uint16_t*)[eng.b_logits contents];
            double dmax = 0.0; int am_tok = 0, am_pf = 0;
            for (int k = 0; k < eng.vocab; ++k) {
                const float a = last_tok[size_t(k)], b = f16_bits_to_f32(lg[k]);
                dmax = std::max(dmax, double(std::fabs(a - b)));
                if (a > last_tok[size_t(am_tok)]) am_tok = k;
                if (b > f16_bits_to_f32(lg[am_pf])) am_pf = k;
            }
            printf("{\"dump\":\"%s\",\"T\":%d,\"vocab\":%d,\"per_token_ms\":%.1f,\"per_token_tok_s\":%.1f,"
                   "\"prefill_ms\":%.1f,\"prefill_tok_s\":%.1f,\"last_pos_prefill_vs_token_max_diff\":%.4g,\"last_argmax_same\":%s}\n",
                   argv[i + 2], T, eng.vocab, tok_ms, T * 1000.0 / tok_ms, pf_ms, T * 1000.0 / pf_ms, dmax, am_tok == am_pf ? "true" : "false");
            return 0;
        }

        // Bihaba: KISI 4.3 §6 embedded state, Level 3 (S03) test modes. Prompts are token ids; logits f32 LE.
        //   --state-tf NAME IDS.i32 OUT.f32   load state, check that IDS starts with the state's ids, process
        //                                     IDS[t − 1 …] one token at a time, write every row [rows, vocab].
        //                                     IDS "-" = the state's own ids (one row: z for cek_state.py cek).
        //   --state-gen NAME IDS.i32 N_USER N OUT.i32
        //                                     load state, prefill IDS[t − 1 … t + N_USER − 1] as one batch, then N
        //                                     greedy tokens (EOS does not stop), written as i32.
        //   Row 0 is checked against cek (class 3, §6). On GAGAL the state is not used: the engine recomputes from
        //   ids one token at a time and continues from there, as §6 requires.
        //   --state-banding IDS.i32 T N_USER OUT_A.f32 OUT_A0.f32 OUT_E.f32  (patokan a and e, engine's own state)
        //     A : prefill IDS[0 … T − 2] → snapshot → reset → restore → prefill IDS[T − 1 … T + N_USER − 1]
        //     A0: the same without the snapshot round trip;  E: one prefill of IDS[0 … T + N_USER − 1]
        //     each writes the last row's logits.
        auto read_ids = [](const char* path, std::vector<int32_t>& out) -> bool {
            FILE* fi = fopen(path, "rb"); if (!fi) { perror(path); return false; }
            int32_t v; out.clear(); while (fread(&v, 4, 1, fi) == 1) out.push_back(v); fclose(fi); return true;
        };
        auto logits_row = [&](std::vector<float>& z) {
            const uint16_t* lg = (const uint16_t*)[eng.b_logits contents];
            z.resize(size_t(eng.vocab));
            for (int k = 0; k < eng.vocab; ++k) z[size_t(k)] = f16_bits_to_f32(lg[k]);
        };
        auto argmax = [](const std::vector<float>& z) { size_t a = 0; for (size_t v = 1; v < z.size(); ++v) if (z[v] > z[a]) a = v; return int32_t(a); };
        // Load state NAME; process ids[t − 1]; class-3 check of cek; on failure recompute from ids. Leaves the engine
        // at position t with z = logits after ids[t − 1]. Returns false only on a hard error.
        auto state_start = [&](const std::string& nm, std::vector<int32_t>& sids, std::vector<float>& z, bool& used) -> bool {
            StateSnapshot snap; std::vector<int32_t> cid; std::vector<float> cv; std::string why;
            const RepRowsParams rp{}; int32_t oid = 0;
            used = false;
            eng.reset_states();
            const auto t0 = std::chrono::steady_clock::now();
            if (eng.kisi_state_snapshot(nm, snap, sids, cid, cv, why)) {
                eng.restore_snapshot(snap);
                const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                eng.run_step_m(&sids[sids.size() - 1], 1, snap.pos, &oid, true, rp);
                logits_row(z);
                double worst = 0;
                const bool own = eng.kisi_state_engine_of(nm) == Qwen35Engine::KISI_STATE_ENGINE;
                bool cek_ok;
                if (own) {                                   // class 1: same engine, path and precision → bit-identical
                    cek_ok = true;
                    std::vector<int32_t> top(size_t(eng.vocab));
                    for (int v = 0; v < eng.vocab; ++v) top[size_t(v)] = v;
                    std::partial_sort(top.begin(), top.begin() + 8, top.end(), [&](int32_t a, int32_t b) {
                        return z[size_t(a)] > z[size_t(b)] || (z[size_t(a)] == z[size_t(b)] && a < b); });
                    for (int k = 0; k < 8; ++k)
                        if (top[size_t(k)] != cid[size_t(k)] || memcmp(&z[size_t(cid[size_t(k)])], &cv[size_t(k)], 4) != 0) cek_ok = false;
                    Qwen35Engine::kisi_cek_class3(z, cid, cv, &worst);
                } else {
                    cek_ok = Qwen35Engine::kisi_cek_class3(z, cid, cv, &worst);
                }
                const bool paksa = getenv("BIHABA_STATE_PAKSA") && atoi(getenv("BIHABA_STATE_PAKSA")) == 1;   // uji jalur "state dipakai"
                used = cek_ok || paksa;
                fprintf(stderr, "▸ state %s: t %zu, muat %.1f ms, cek kelas %d %s (selisih terburuk %.4f R)%s\n", nm.c_str(), sids.size(),
                        load_ms, own ? 1 : 3, cek_ok ? "LULUS" : "GAGAL", worst,
                        cek_ok ? "" : paksa ? " → BIHABA_STATE_PAKSA=1: state tetap dipakai (hanya untuk uji)"
                                            : " → state tidak dipakai, hitung ulang dari ids");
            } else {
                if (sids.empty()) { fprintf(stderr, "✗ state %s: %s\n", nm.c_str(), why.c_str()); return false; }
                fprintf(stderr, "▸ state %s ditolak (%s) → hitung ulang dari ids\n", nm.c_str(), why.c_str());
            }
            if (!used) {
                eng.reset_states();
                for (size_t p = 0; p < sids.size(); ++p) eng.run_step_m(&sids[p], 1, int(p), &oid, true, rp);
                logits_row(z);
            }
            return true;
        };
        // --state-export IDS.i32 OUTDIR: this engine computes a state for the prompt IDS (t tokens) and writes it in the
        //   layout of KISI 4.3 §6 for scripts/tanam_state_kisi.py: prefill IDS[0 … t − 2] (server path, prefill_chunk),
        //   snapshot, then IDS[t − 1] one token for cek. Files: <part>.bin (little-endian) + state.json.
        for (int i = 2; i + 2 < argc; ++i) if (strcmp(argv[i], "--state-export") == 0) {
            std::vector<int32_t> ids;
            if (!read_ids(argv[i + 1], ids)) return 1;
            const int t = int(ids.size());
            if (t < 2 || t + 8 > eng.max_seq) { fprintf(stderr, "✗ panjang ids %d tidak didukung\n", t); return 1; }
            for (int32_t v : ids) if (v < 0 || v >= eng.vocab) { fprintf(stderr, "✗ id di luar vocab\n"); return 1; }
            if (eng.qsa || eng.q4) { fprintf(stderr, "✗ state tertanam belum didukung untuk arsitektur ini\n"); return 1; }
            const std::string dir = argv[i + 2];
            mkdir(dir.c_str(), 0700);
            eng.reset_states();
            int pos = 0; int32_t oid = 0;
            const auto t0 = std::chrono::steady_clock::now();
            eng.prefill_range(ids, 0, size_t(t - 1), pos, false, false, &oid, nullptr, nullptr);
            StateSnapshot snap;
            eng.capture_snapshot(snap, std::vector<int32_t>(ids.begin(), ids.end() - 1), t - 1);
            const double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const RepRowsParams rp{};
            eng.run_step_m(&ids[size_t(t - 1)], 1, t - 1, &oid, true, rp);
            std::vector<float> z; logits_row(z);
            std::vector<int32_t> top(size_t(eng.vocab));
            for (int v = 0; v < eng.vocab; ++v) top[size_t(v)] = v;
            std::partial_sort(top.begin(), top.begin() + 8, top.end(), [&](int32_t a, int32_t b) {
                return z[size_t(a)] > z[size_t(b)] || (z[size_t(a)] == z[size_t(b)] && a < b); });
            auto wr = [&](const std::string& nm, const void* p, size_t n) {
                FILE* fo = fopen((dir + "/" + nm + ".bin").c_str(), "wb");
                if (!fo || fwrite(p, 1, n, fo) != n) { perror(nm.c_str()); exit(1); }
                fclose(fo);
            };
            std::string parts;
            auto add = [&](const std::string& nm, const char* dt, const std::vector<uint64_t>& sh) {
                parts += std::string(parts.empty() ? "" : ",") + "{\"part\":\"" + nm + "\",\"dtype\":\"" + dt + "\",\"shape\":[";
                for (size_t k = 0; k < sh.size(); ++k) parts += (k ? "," : "") + std::to_string(sh[k]);
                parts += "]}";
            };
            const int K1 = eng.conv_k - 1, C = eng.qkv_lin_dim, pos1 = t - 1;
            for (int l = 0; l < eng.n_layers; ++l) {
                const std::string L = ".L" + std::to_string(l);
                if (eng.layers[l].type == 0) {
                    const float* S = (const float*)snap.dn_data[l].data();             // [nv][dv][dk]
                    std::vector<float> d(size_t(eng.lin_vh) * eng.lin_khd * eng.lin_vhd);
                    for (int h = 0; h < eng.lin_vh; ++h)
                        for (int a = 0; a < eng.lin_khd; ++a)
                            for (int b = 0; b < eng.lin_vhd; ++b)
                                d[(size_t(h) * eng.lin_khd + a) * eng.lin_vhd + b] = S[(size_t(h) * eng.lin_vhd + b) * eng.lin_khd + a];
                    wr("delta" + L, d.data(), d.size() * 4);
                    add("delta" + L, "F32", {uint64_t(eng.lin_vh), uint64_t(eng.lin_khd), uint64_t(eng.lin_vhd)});
                    const uint16_t* cvs = (const uint16_t*)snap.conv_data[l].data();   // [K1][C]
                    std::vector<uint16_t> c(size_t(C) * K1);
                    for (int ch = 0; ch < C; ++ch) for (int r = 0; r < K1; ++r) c[size_t(ch) * K1 + r] = cvs[size_t(r) * C + ch];
                    wr("konv" + L, c.data(), c.size() * 2);
                    add("konv" + L, "F16", {uint64_t(C), uint64_t(K1)});
                } else {
                    for (int kv = 0; kv < 2; ++kv) {
                        const uint16_t* src = (const uint16_t*)(kv ? snap.v_data[l] : snap.k_data[l]).data();   // [h][pos][hd]
                        std::vector<uint16_t> o(size_t(pos1) * eng.n_kv_heads * eng.head_dim);
                        for (int p = 0; p < pos1; ++p) for (int h = 0; h < eng.n_kv_heads; ++h)
                            memcpy(&o[(size_t(p) * eng.n_kv_heads + h) * eng.head_dim],
                                   &src[(size_t(h) * pos1 + p) * eng.head_dim], size_t(eng.head_dim) * 2);
                        const std::string nm = std::string(kv ? "v" : "k") + L;
                        wr(nm, o.data(), o.size() * 2);
                        add(nm, "F16", {uint64_t(pos1), uint64_t(eng.n_kv_heads), uint64_t(eng.head_dim)});
                    }
                }
            }
            std::string js = "{\"engine\":\"" + std::string(Qwen35Engine::KISI_STATE_ENGINE) + "\",\"precision\":\"" +
                             Qwen35Engine::KISI_STATE_PRECISION + "\",\"t\":" + std::to_string(t) + ",\"ids\":[";
            for (int k = 0; k < t; ++k) js += (k ? "," : "") + std::to_string(ids[size_t(k)]);
            js += "],\"cek_ids\":[";
            for (int k = 0; k < 8; ++k) js += (k ? "," : "") + std::to_string(top[size_t(k)]);
            js += "],\"cek_f32_hex\":[";
            for (int k = 0; k < 8; ++k) { uint32_t u; memcpy(&u, &z[size_t(top[size_t(k)])], 4); char b[16]; snprintf(b, sizeof b, "\"%08x\"", u); js += (k ? "," : "") + std::string(b); }
            char tail[96]; snprintf(tail, sizeof tail, "],\"prefill_ms\":%.1f,\"parts\":[", pf_ms);
            js += tail + parts + "]}\n";
            FILE* fj = fopen((dir + "/state.json").c_str(), "wb");
            if (!fj) { perror("state.json"); return 1; }
            fwrite(js.data(), 1, js.size(), fj); fclose(fj);
            printf("{\"state_export\":\"%s\",\"t\":%d,\"prefill_ms\":%.1f,\"bytes\":%zu}\n", dir.c_str(), t, pf_ms, snap.bytes());
            return 0;
        }
        // --state-ttft NAME IDS.i32 N_USER [REPS]: time to first token, prompt = IDS[0 … t + N_USER − 1].
        //   full  : one cold prefill of the whole prompt (server path, prefill_chunk) → first token
        //   state : load state.NAME (convert + restore) + IDS[t − 1] + cek check + prefill of the user turn → first token
        //   pf_sys: prefill of IDS[0 … t − 2], what the state replaces (criterion d: load ≤ 10 % of it)
        //   Medians of REPS (default 5) after one warm-up; both paths must give the same first token.
        for (int i = 2; i + 3 < argc; ++i) if (strcmp(argv[i], "--state-ttft") == 0) {
            std::vector<int32_t> ids;
            if (!read_ids(argv[i + 2], ids)) return 1;
            const std::string nm = argv[i + 1];
            const int n_user = atoi(argv[i + 3]);
            const int reps = (i + 4 < argc && argv[i + 4][0] != '-') ? std::max(1, atoi(argv[i + 4])) : 5;
            const kisi::Tensor* ti = eng.kf ? eng.kf->find("state." + nm + ".ids") : nullptr;
            if (!ti) { fprintf(stderr, "✗ berkas tanpa state.%s\n", nm.c_str()); return 1; }
            const int t = int(ti->shape[0]);
            if (int(ids.size()) < t + n_user || memcmp(ids.data(), ti->data, size_t(t) * 4) != 0 || n_user < 1) {
                fprintf(stderr, "✗ IDS harus diawali ids state dan memuat giliran user\n"); return 1;
            }
            const RepRowsParams rp{};
            using clk = std::chrono::steady_clock;
            auto ms_since = [](clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); };
            std::vector<double> full, st, load, pfs; int32_t tok_full = -1, tok_state = -1;
            for (int r = 0; r <= reps; ++r) {
                eng.reset_states();
                int pos = 0; int32_t oid = 0;
                auto a = clk::now();
                eng.prefill_range(ids, 0, size_t(t + n_user), pos, true, false, &oid, nullptr, nullptr);
                const double f = ms_since(a); tok_full = oid;
                eng.reset_states(); pos = 0;
                a = clk::now();
                eng.prefill_range(ids, 0, size_t(t - 1), pos, false, false, &oid, nullptr, nullptr);
                const double p = ms_since(a);
                eng.reset_states();
                a = clk::now();
                StateSnapshot snap; std::vector<int32_t> sids, cid; std::vector<float> cv, z; std::string why;
                if (!eng.kisi_state_snapshot(nm, snap, sids, cid, cv, why)) { fprintf(stderr, "✗ %s\n", why.c_str()); return 1; }
                eng.restore_snapshot(snap);
                const double ld = ms_since(a);
                eng.run_step_m(&ids[size_t(t - 1)], 1, t - 1, &oid, true, rp);
                logits_row(z);
                double worst = 0;
                const bool ok = Qwen35Engine::kisi_cek_class3(z, cid, cv, &worst);
                pos = t;
                eng.cached_ids.assign(ids.begin(), ids.begin() + t);
                eng.prefill_range(ids, size_t(t), size_t(t + n_user), pos, true, false, &oid, nullptr, nullptr);
                const double s2 = ms_since(a); tok_state = oid;
                if (!ok) { fprintf(stderr, "✗ cek state gagal\n"); return 1; }
                if (r == 0) continue;                     // warm-up
                full.push_back(f); st.push_back(s2); load.push_back(ld); pfs.push_back(p);
            }
            auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
            const double F = med(full), S = med(st), L = med(load), P = med(pfs);
            printf("{\"state_ttft\":\"%s\",\"t\":%d,\"n_user\":%d,\"reps\":%d,\"prefill_chunk\":%d,\"ttft_full_ms\":%.2f,\"ttft_state_ms\":%.2f,"
                   "\"speedup\":%.2f,\"load_ms\":%.2f,\"prefill_sys_ms\":%.2f,\"load_over_prefill\":%.4f,\"same_first_token\":%s}\n",
                   nm.c_str(), t, n_user, reps, eng.prefill_chunk, F, S, F / S, L, P, L / P, tok_full == tok_state ? "true" : "false");
            return 0;
        }
        for (int i = 2; i + 3 < argc; ++i) if (strcmp(argv[i], "--state-tf") == 0) {
            std::vector<int32_t> sids, ids; std::vector<float> z; bool used = false;
            if (!state_start(argv[i + 1], sids, z, used)) return 1;
            if (strcmp(argv[i + 2], "-") == 0) ids = sids; else if (!read_ids(argv[i + 2], ids)) return 1;
            if (ids.size() < sids.size() || !std::equal(sids.begin(), sids.end(), ids.begin())) { fprintf(stderr, "✗ ids state bukan awalan IDS\n"); return 1; }
            if (int(ids.size()) + 8 > eng.max_seq) { fprintf(stderr, "✗ IDS terlalu panjang\n"); return 1; }
            for (int32_t v : ids) if (v < 0 || v >= eng.vocab) { fprintf(stderr, "✗ id di luar vocab\n"); return 1; }
            FILE* fo = fopen(argv[i + 3], "wb"); if (!fo) { perror(argv[i + 3]); return 1; }
            fwrite(z.data(), 4, z.size(), fo);
            const RepRowsParams rp{}; int32_t oid = 0;
            for (size_t p = sids.size(); p < ids.size(); ++p) {
                eng.run_step_m(&ids[p], 1, int(p), &oid, true, rp);
                logits_row(z);
                fwrite(z.data(), 4, z.size(), fo);
            }
            fclose(fo);
            printf("{\"state_tf\":\"%s\",\"state_used\":%s,\"rows\":%zu,\"vocab\":%d}\n", argv[i + 1], used ? "true" : "false",
                   ids.size() - sids.size() + 1, eng.vocab);
            return 0;
        }
        for (int i = 2; i + 5 < argc; ++i) if (strcmp(argv[i], "--state-gen") == 0) {
            std::vector<int32_t> sids, ids; std::vector<float> z; bool used = false;
            if (!state_start(argv[i + 1], sids, z, used)) return 1;
            if (!read_ids(argv[i + 2], ids)) return 1;
            const int n_user = atoi(argv[i + 3]), ngen = atoi(argv[i + 4]);
            const size_t t = sids.size();
            if (ids.size() < t + size_t(n_user) || !std::equal(sids.begin(), sids.end(), ids.begin()) || n_user < 1 || ngen < 1 ||
                int(t) + n_user + ngen + 8 > eng.max_seq) { fprintf(stderr, "✗ argumen --state-gen tidak cocok\n"); return 1; }
            const RepRowsParams rp{}; int32_t oid = 0;
            // ids[t − 1] is already processed (state_start); the user turn is one prefill batch.
            eng.run_step_m(&ids[t], n_user, int(t), &oid, true, rp, nullptr, false, nullptr, nullptr, /*prefill=*/n_user > 1, /*head_last_only=*/true);
            logits_row(z);
            std::vector<int32_t> out;
            int pos = int(t) + n_user;
            for (int g = 0; g < ngen; ++g) {
                int32_t tok = argmax(z);
                out.push_back(tok);
                if (g + 1 == ngen) break;
                eng.run_step_m(&tok, 1, pos++, &oid, true, rp);
                logits_row(z);
            }
            FILE* fo = fopen(argv[i + 5], "wb"); if (!fo) { perror(argv[i + 5]); return 1; }
            fwrite(out.data(), 4, out.size(), fo); fclose(fo);
            printf("{\"state_gen\":\"%s\",\"state_used\":%s,\"n_user\":%d,\"tokens\":%zu}\n", argv[i + 1], used ? "true" : "false", n_user, out.size());
            return 0;
        }
        for (int i = 2; i + 6 < argc; ++i) if (strcmp(argv[i], "--state-banding") == 0) {
            std::vector<int32_t> ids;
            if (!read_ids(argv[i + 1], ids)) return 1;
            const int t = atoi(argv[i + 2]), n_user = atoi(argv[i + 3]);
            const int n_all = t + n_user;
            if (t < 2 || n_user < 1 || int(ids.size()) < n_all || n_all > int(Qwen35Engine::MAX_P) || n_all + 8 > eng.max_seq) {
                fprintf(stderr, "✗ argumen --state-banding tidak cocok (T + N_USER ≤ %d)\n", int(Qwen35Engine::MAX_P)); return 1;
            }
            for (int k = 0; k < n_all; ++k) if (ids[size_t(k)] < 0 || ids[size_t(k)] >= eng.vocab) { fprintf(stderr, "✗ id di luar vocab\n"); return 1; }
            const RepRowsParams rp{}; int32_t oid = 0;
            std::vector<float> z;
            auto pf = [&](int from, int n) {
                eng.run_step_m(&ids[size_t(from)], n, from, &oid, true, rp, nullptr, false, nullptr, nullptr, /*prefill=*/n > 1, /*head_last_only=*/true);
            };
            auto save = [&](const char* path) {
                logits_row(z);
                FILE* fo = fopen(path, "wb"); if (!fo) { perror(path); exit(1); }
                fwrite(z.data(), 4, z.size(), fo); fclose(fo);
            };
            // A: the engine's own state (what bake stores), byte copy out and back in.
            eng.reset_states();
            pf(0, t - 1);
            StateSnapshot snap;
            std::vector<int32_t> pre(ids.begin(), ids.begin() + (t - 1));
            eng.capture_snapshot(snap, pre, t - 1);
            eng.reset_states();
            eng.restore_snapshot(snap);
            pf(t - 1, n_user + 1);
            save(argv[i + 4]);
            // A0: same batches, no snapshot round trip.
            eng.reset_states();
            pf(0, t - 1);
            pf(t - 1, n_user + 1);
            save(argv[i + 5]);
            // E: one prefill of the whole prompt.
            eng.reset_states();
            pf(0, n_all);
            save(argv[i + 6]);
            printf("{\"state_banding\":true,\"t\":%d,\"n_user\":%d,\"A\":\"%s\",\"A0\":\"%s\",\"E\":\"%s\"}\n", t, n_user, argv[i + 4], argv[i + 5], argv[i + 6]);
            return 0;
        }

        // Bihaba: --selftest — Level 3 (spek KISI 4.2 §19) dari seksi uji diri yang dibawa berkas .kisi4 sendiri.
        //   Teacher forcing: input_ids lalu greedy_ids[0..k−1]; di langkah k logit z dibandingkan dengan top[k]:
        //   (1) margin acuan ≥ min_margin → argmax engine harus = greedy_ids[k]; (2) |z[id] − logit| ≤ atol untuk tiap pasangan.
        //   Dilaporkan juga selisih maksimum relatif terhadap rentang logit engine (profil presisi-setengah, draf 4.3).
        //   Kasus tokenize/chat butuh tokenizer dan templat (sisi Python), bukan engine: hanya dihitung.
        for (int i = 2; i < argc; ++i) if (strcmp(argv[i], "--selftest") == 0) {
            if (!eng.kisi_mode || !eng.kf || !eng.kf->has_selftest()) { fprintf(stderr, "✗ --selftest: berkas .kisi4 tanpa seksi uji diri\n"); return 2; }
            const kisi::JVal& st = eng.kf->selftest_json();
            const kisi::JVal* ge = st.get("generate");
            const RepRowsParams rp{};
            int n_steps = 0, n_arg = 0, n_arg_ok = 0, n_pairs = 0, n_atol_ok = 0, cases_ok = 0, n_cases = 0;
            double worst_atol_frac = 0.0, worst_rel = 0.0;
            std::vector<float> z(size_t(eng.vocab));
            for (const kisi::JVal& c : (ge ? ge->a : std::vector<kisi::JVal>{})) {
                ++n_cases;
                std::vector<int32_t> seq;
                for (const kisi::JVal& v : c.get("input_ids")->a) seq.push_back(int32_t(v.i));
                const size_t n_in = seq.size();
                const auto& g = c.get("greedy_ids")->a;
                for (size_t k = 0; k + 1 < g.size(); ++k) seq.push_back(int32_t(g[k].i));
                const double min_margin = c.get("min_margin")->num(), atol = c.get("atol")->num();
                if (int(seq.size()) > eng.max_seq - 8) { fprintf(stderr, "✗ --selftest: kasus terlalu panjang\n"); return 2; }
                eng.reset_states();
                bool ok = true;
                int32_t out_id = 0;
                for (size_t t = 0; t < seq.size(); ++t) {
                    eng.run_step_m(&seq[t], 1, int(t), &out_id, true, rp);
                    if (t + 1 < n_in) continue;
                    const size_t k = t + 1 - n_in;                     // langkah uji diri
                    const uint16_t* lg = (const uint16_t*)[eng.b_logits contents];
                    float zmin = 1e30f, zmax = -1e30f; int am = 0;
                    for (int v = 0; v < eng.vocab; ++v) {
                        z[size_t(v)] = f16_bits_to_f32(lg[v]);
                        zmin = std::min(zmin, z[size_t(v)]); zmax = std::max(zmax, z[size_t(v)]);
                        if (z[size_t(v)] > z[size_t(am)]) am = v;
                    }
                    const auto& top = c.get("top")->a[k].a;
                    const double margin = top[0].a[1].num() - top[1].a[1].num();
                    ++n_steps;
                    if (margin >= min_margin) { ++n_arg; if (am == int(g[k].i)) ++n_arg_ok; else ok = false; }
                    for (const kisi::JVal& pr : top) {
                        const int id = int(pr.a[0].i);
                        const double d = std::fabs(double(z[size_t(id)]) - pr.a[1].num());
                        ++n_pairs;
                        if (d <= atol) ++n_atol_ok; else ok = false;
                        if (atol > 0) worst_atol_frac = std::max(worst_atol_frac, d / atol);
                        if (zmax > zmin) worst_rel = std::max(worst_rel, d / double(zmax - zmin));
                    }
                }
                if (ok) ++cases_ok;
            }
            const auto cnt = [&](const char* k) { const kisi::JVal* v = st.get(k); return v ? int(v->a.size()) : 0; };
            const bool pass = n_cases > 0 && cases_ok == n_cases;
            printf("{\"selftest\":\"%s\",\"generate_cases\":%d,\"cases_pass\":%d,\"steps\":%d,\"argmax_checked\":%d,\"argmax_ok\":%d,"
                   "\"pairs\":%d,\"pairs_within_atol\":%d,\"worst_diff_over_atol\":%.4f,\"worst_diff_over_logit_range\":%.5f,"
                   "\"tokenize_cases_not_run\":%d,\"chat_cases_not_run\":%d}\n",
                   pass ? "LULUS" : "GAGAL", n_cases, cases_ok, n_steps, n_arg, n_arg_ok, n_pairs, n_atol_ok, worst_atol_frac, worst_rel,
                   cnt("tokenize"), cnt("chat"));
            return pass ? 0 : 1;
        }

        // 1.7.6.dev8 — vision V3: gambar + prompt (id token sudah berisi token pad gambar) → greedy, dibandingkan dengan mlx-vlm
        //   bihaba-qwen35 <model_dir> --vision-gen <gambar> <ids.txt> [n_token]
        // 1.8.5.dev7: --ids-gen FILE [N] [TOP5_OUT] — prompt berupa id token (mis. dari scripts/cek_qwen4.py), prefill + greedy N token.
        //   TOP5_OUT: per langkah "id logit ×5" (logit baris head) untuk dibandingkan dengan oracle MLX.
        for (int i = 2; i + 1 < argc; ++i) if (strcmp(argv[i], "--ids-gen") == 0) {
            const int ngen = (i + 2 < argc && argv[i + 2][0] != '-') ? atoi(argv[i + 2]) : 64;
            const char* t5p = (i + 3 < argc && argv[i + 3][0] != '-') ? argv[i + 3] : nullptr;
            std::vector<int32_t> ids;
            if (FILE* f = fopen(argv[i + 1], "r")) { int v; while (fscanf(f, "%d", &v) == 1) ids.push_back(v); fclose(f); }
            if (ids.empty()) { fprintf(stderr, "--ids-gen: %s kosong/tidak terbaca\n", argv[i + 1]); return 1; }
            FILE* t5 = t5p ? fopen(t5p, "w") : nullptr;
            auto dump5 = [&]() {
                if (!t5) return;
                const __fp16* lg = (const __fp16*)[eng.b_logits contents];
                int best[5] = {0, 0, 0, 0, 0}; float bv[5] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
                for (int v = 0; v < eng.vocab; ++v) {
                    const float x = float(lg[v]);
                    if (x <= bv[4]) continue;
                    int j = 4; while (j > 0 && x > bv[j - 1]) { bv[j] = bv[j - 1]; best[j] = best[j - 1]; --j; }
                    bv[j] = x; best[j] = v;
                }
                for (int j = 0; j < 5; ++j) fprintf(t5, "%d %.4f ", best[j], bv[j]);
                fprintf(t5, "\n");
            };
            eng.reset_states(); eng.ram_snap = StateSnapshot{};
            int pos = 0; int32_t t = 0;
            auto ta = std::chrono::high_resolution_clock::now();
            eng.prefill_range(ids, 0, ids.size(), pos, true, false, &t, nullptr, nullptr);
            const double pms_cold = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - ta).count();
            // prefill kedua (warm) = kecepatan kernel; yang pertama memuat biaya pemakaian pertama (residency, page-in)
            eng.reset_states(); pos = 0;
            ta = std::chrono::high_resolution_clock::now();
            eng.prefill_range(ids, 0, ids.size(), pos, true, false, &t, nullptr, nullptr);
            const double pms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - ta).count();
            dump5();
            std::vector<int32_t> out{t};
            // Bihaba: BIHABA_IGNORE_EOS=1 → selalu tepat N token (benchmark adil vs mlx_lm generate_step, yang juga tidak berhenti di EOS)
            const bool ign_eos = getenv("BIHABA_IGNORE_EOS") != nullptr;
            auto tb = std::chrono::high_resolution_clock::now();
            for (int k = 1; k < ngen; ++k) {
                if (!ign_eos && !eng.q4_skip && std::find(eng.eos_ids.begin(), eng.eos_ids.end(), t) != eng.eos_ids.end()) break;
                eng.run_step_m(&t, 1, pos, &t, true, RepRowsParams{}); pos++;
                dump5();
                out.push_back(t);
            }
            const double dms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tb).count();
            if (t5) fclose(t5);
            if (getenv("BIHABA_Q4_MB") && eng.q4) eng.q4_microbench();
            printf("▸ ids-gen: prompt %zu token | prefill %.0f ms (%.0f tok/s; cold %.0f ms) | decode %zu token %.1f tok/s\n",
                   ids.size(), pms, 1000.0 * double(ids.size()) / std::max(pms, 0.01), pms_cold, out.size(),
                   out.size() > 1 ? 1000.0 * double(out.size() - 1) / dms : 0.0);
            printf("▸ ids-gen ids:");
            for (int32_t v : out) printf(" %d", v);
            printf("\n");
            return 0;
        }

        for (int i = 2; i + 2 < argc; ++i) if (strcmp(argv[i], "--vision-gen") == 0) {
            const int ngen = (i + 3 < argc && argv[i + 3][0] != '-') ? atoi(argv[i + 3]) : 48;
            std::string err;
            std::string vis_dir = model_path;
            if (eng.kisi_mode) {   // .kisi4: configs from its embedded files
                std::string why; vis_dir = eng.kisi_files_dir(why);
                if (vis_dir.empty()) { fprintf(stderr, "vision: berkas tertanam .kisi4 tidak bisa dipakai: %s\n", why.c_str()); return 1; }
            }
            VisionTower vt;
            if (!vt.load(vis_dir, eng.dev, eng.kisi_mode ? eng.kf.get() : nullptr)) { fprintf(stderr, "vision: %s\n", vt.err.c_str()); return 1; }
            double gms = 0.0;
            std::vector<int32_t> ids;
            if (FILE* f = fopen(argv[i + 2], "r")) { int v; while (fscanf(f, "%d", &v) == 1) ids.push_back(v); fclose(f); }
            int img_tok = 248056;
            if (NSData* cd = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:(vis_dir + "/config.json").c_str()]]) {
                NSDictionary* cj = [NSJSONSerialization JSONObjectWithData:cd options:0 error:nil];
                if (cj[@"image_token_id"]) img_tok = [cj[@"image_token_id"] intValue];
            }
            {   // ids acuan sudah berisi N/4 token pad → ciutkan jadi satu, lalu siapkan seperti jalur daemon
                std::vector<int32_t> c; for (size_t k = 0; k < ids.size(); ++k) if (!(ids[k] == img_tok && k > 0 && ids[k - 1] == img_tok)) c.push_back(ids[k]);
                ids.swap(c);
            }
            g_vis_cache.clear(); g_vis_cache_order.clear();
            if (!vis_prepare(eng, vt, vis_dir, ids, {std::string(argv[i + 1])}, img_tok, err, &gms)) {
                fprintf(stderr, "vision: %s\n", err.c_str()); return 1;
            }
            const int start = eng.vis.spans[0].start, count = eng.vis.spans[0].count;
            eng.reset_states(); eng.ram_snap = StateSnapshot{};
            int pos = 0; int32_t t = 0;
            auto ta = std::chrono::high_resolution_clock::now();
            eng.prefill_range(ids, 0, ids.size(), pos, true, false, &t, nullptr, nullptr);
            const double pms_cold = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - ta).count();
            // prefill kedua (warm): memisahkan biaya pemakaian pertama (page-in bobot) dari kecepatan kernel
            eng.reset_states(); pos = 0;
            ta = std::chrono::high_resolution_clock::now();
            eng.prefill_range(ids, 0, ids.size(), pos, true, false, &t, nullptr, nullptr);
            const double pms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - ta).count();
            std::vector<int32_t> out{t};
            auto tb = std::chrono::high_resolution_clock::now();
            for (int k = 1; k < ngen; ++k) {
                if (std::find(eng.eos_ids.begin(), eng.eos_ids.end(), t) != eng.eos_ids.end()) break;
                eng.run_step_m(&t, 1, pos, &t, true, RepRowsParams{}); pos++;
                out.push_back(t);
            }
            const double dms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tb).count();
            if (getenv("BIHABA_Q4_MB") && eng.q4) eng.q4_microbench();   // routing nyata dari prompt bergambar
            printf("▸ vision-gen: prompt %zu token (gambar %d token mulai %d, delta %d) | ViT %.0f ms | prefill %.0f ms (%.0f tok/s; cold %.0f ms) | decode %.1f tok/s\n",
                   ids.size(), count, start, eng.vis.delta, gms, pms, 1000.0 * double(ids.size()) / std::max(pms, 0.01), pms_cold, out.size() > 1 ? 1000.0 * double(out.size() - 1) / dms : 0.0);
            printf("▸ vision-gen ids:");
            for (int32_t v : out) printf(" %d", v);
            printf("\n");
            return 0;
        }

        if (!state_path.empty()) {
            auto ts0 = std::chrono::high_resolution_clock::now();
            if (eng.load_snapshot_file(eng.ram_snap, state_path)) {
                double sms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - ts0).count();
                fprintf(stderr, "▸ Loaded Baked State Snapshot: %s (%d prefix toks, %.1f MB in %.1f ms)\n",
                        state_path.c_str(), eng.ram_snap.pos, eng.ram_snap.bytes() / 1e6, sms);
            } else {
                fprintf(stderr, "WARNING: Failed to load state file %s\n", state_path.c_str());
            }
        }

        double cost[9] = {0};
        eng.measure_step_costs(cost);

        if (do_profile && !daemon_mode) {
            eng.profile_xray(cost);
        }
        if (do_qmv_bench && !daemon_mode) {   // B3 (uji): microbench qmv 2–4 baris
            eng.bench_qmv();
            return 0;
        }

        if (bench_toks > 0 && !daemon_mode) {
            if (const char* lv = getenv("BIHABA_BENCH_LONG")) {   // 1.8.2.dev5: adu konteks panjang ≈ mlx_lm.benchmark -p L -g T
                const int L = std::min(atoi(lv), eng.max_seq - bench_toks - 16);
                if (L > 0) {
                    const RepRowsParams rpl{};
                    std::vector<int32_t> lp(static_cast<size_t>(L));
                    for (size_t i = 0; i < lp.size(); ++i) lp[i] = int32_t((i * 7919u + 13u) % uint32_t(std::min(eng.vocab, 150000)));
                    {   // pemanasan: 1.8.5.dev7 — prompt L penuh (seperti mlx_lm.benchmark: run pemanasan dengan panjang prompt
                        // yang sama sebelum percobaan terukur). Pemanasan 256 token lama tidak menyentuh jalur konteks panjang (QSA
                        // Qwen4 aktif > 2048) maupun halaman cache KV di atas 256 → prefill 8k terukur 355–565 tok/s antar-run,
                        // sedangkan prefill kedua stabil 592. BIHABA_BENCH_LONG_WARM=256 → perilaku lama.
                        int wl = L;
                        if (const char* wv = getenv("BIHABA_BENCH_LONG_WARM")) wl = std::max(1, std::min(L, atoi(wv)));
                        std::vector<int32_t> w(lp.begin(), lp.begin() + wl);
                        eng.reset_states(); int p = 0; int32_t o = 0;
                        eng.prefill_range(w, 0, w.size(), p, true, false, &o, nullptr, nullptr);
                    }
                    eng.reset_states();
                    int lpos = 0; int32_t t = 0;
                    const auto a = std::chrono::high_resolution_clock::now();
                    eng.prefill_range(lp, 0, lp.size(), lpos, true, false, &t, nullptr, nullptr);
                    const double pf = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - a).count();
                    const auto b = std::chrono::high_resolution_clock::now();
                    for (int i = 0; i < bench_toks; ++i) { eng.run_step_m(&t, 1, lpos, &t, true, rpl); lpos++; }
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
                    if (const char* tv = getenv("BIHABA_MOE_T32_AB")) if (atoi(tv) > 0 && eng.is_moe && eng.pso_moe_sw_t32) {
                        // ubin expert 16 vs 32 token: harus identik bit (logit token terakhir prompt L) + waktu prefill
                        std::vector<float> lg[2]; double tv2[2];
                        const int s0 = eng.moe_t32_force;
                        for (int v = 0; v < 2; ++v) {
                            eng.moe_t32_force = v;
                            eng.reset_states(); int q = 0; int32_t o = 0;
                            const auto c = std::chrono::high_resolution_clock::now();
                            eng.prefill_range(lp, 0, lp.size(), q, true, false, &o, nullptr, nullptr);
                            tv2[v] = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - c).count();
                            const __fp16* Lg = (const __fp16*)[eng.b_logits contents];
                            lg[v].assign(Lg, Lg + eng.vocab);
                        }
                        eng.moe_t32_force = s0;
                        int nd = 0; for (int i = 0; i < eng.vocab; ++i) nd += lg[0][size_t(i)] != lg[1][size_t(i)];
                        printf("▸ A/B ubin expert @%d: t16 %.1f ms | t32 %.1f ms (%+.1f%%) | logit beda %d/%d%s\n",
                               L, tv2[0], tv2[1], 100.0 * (tv2[0] / tv2[1] - 1.0), nd, eng.vocab, nd == 0 ? " (identik bit)" : "");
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
            if (!eng.pipe_ready())
                printf("▸ Live Decode Bench (Greedy M=1):         %d toks in %.1f ms => %.1f tok/s\n", bench_toks, ms1, bench_toks * 1000.0 / ms1);
            else {   // 1.8.6.dev2 (BIHABA_PIPE=1): greedy berpipa vs loop biasa (token dibandingkan), terbaik dari 3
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
                // Uji buang langkah: kirim 2 langkah, buang yang kedua, lanjutkan tanpa pipa → harus sama dengan ref
                // (membuktikan ping-pong mengembalikan state DeltaNet/conv persis, jalur EOS/cancel/yield di daemon).
                int disc_same = 0;
                {
                    const int half_n = std::max(2, bench_toks / 2);
                    eng.reset_states(); tok = 9707;
                    std::vector<int32_t> dv;
                    for (int i = 0; i + 1 < half_n; ++i) { eng.run_step_m(&tok, 1, i, &tok, true, rp1); dv.push_back(tok); }
                    eng.pipe_submit(&tok, 0, half_n - 1, 0);
                    eng.pipe_submit(nullptr, 0, half_n, 1);
                    tok = eng.pipe_wait(0); dv.push_back(tok);
                    eng.pipe_discard(1);
                    for (int i = half_n; i < bench_toks; ++i) { eng.run_step_m(&tok, 1, i, &tok, true, rp1); dv.push_back(tok); }
                    while (disc_same < int(ref.size()) && disc_same < int(dv.size()) && ref[disc_same] == dv[disc_same]) ++disc_same;
                    eng.reset_states();
                }
                int same = 0; while (same < int(ref.size()) && same < int(got.size()) && ref[same] == got[same]) ++same;
                // Baris "Live Decode Bench" (dibaca uji_semua/banding_mlx) memakai angka berpipa HANYA bila tokennya
                // identik dengan loop biasa DAN uji buang langkah identik; selain itu angka loop biasa + peringatan.
                const bool ok = same == int(ref.size()) && int(got.size()) == int(ref.size()) && disc_same == int(ref.size());
                const double msb = ok ? msp : ms1;
                printf("▸ Live Decode Bench (Greedy M=1):         %d toks in %.1f ms => %.1f tok/s (%s; tanpa pipa %.1f tok/s, identik %d/%d, buang %d/%d)\n",
                       bench_toks, msb, bench_toks * 1000.0 / msb, ok ? "berpipa" : "PIPA BEDA → loop biasa",
                       bench_toks * 1000.0 / ms1, same, int(ref.size()), disc_same, int(ref.size()));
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

            if (const char* kv = getenv("BIHABA_BENCH_KERNELS")) { if (atoi(kv) > 0) eng.bench_kernels(); }
            if (const char* pv = getenv("BIHABA_BENCH_PREFILL")) { if (atoi(pv) > 0) eng.bench_prefill_attr(); }
            if (const char* ov = getenv("BIHABA_BENCH_OVERHEAD")) {   // Fase 0 (opt-in): biaya dispatch/barrier
                if (atoi(ov) > 0) {
                    // Pipa decode (bawaan sejak 1.8.6.dev2) membuat waktu GPU command buffer tidak terbaca → (a) dan semua
                    // selisih a−x jadi sampah (terukur: "GPU -26721708 ms"). Ukur selalu tanpa pipa, lalu kembalikan.
                    const bool pv = eng.pipe;
                    eng.pipe = false;
                    eng.bench_overhead(std::max(64, bench_toks / 2));
                    eng.pipe = pv;
                }
            }

            {   // Decode di konteks panjang: attention lama vs split-sequence (kebijakan B: dicek token + selisih logit)
                // 1.7.6.dev4: BIHABA_BENCH_SPLIT=1 → sapuan konteks 1024/2048/4096/8192; default satu titik 3072.
                std::vector<int> ctxs = {3072};
                if (const char* sv = getenv("BIHABA_BENCH_SPLIT")) if (atoi(sv) > 0) ctxs = {1024, 2048, 4096, 8192};
                for (int ctx0 : ctxs) {
                const int ctx = std::min(ctx0, eng.max_seq - 200);
                if (ctx < 1024 || !eng.pso_attn_split) continue;
                std::vector<int32_t> lp(static_cast<size_t>(ctx));
                for (size_t i = 0; i < lp.size(); ++i) lp[i] = int32_t((i * 7919u + 13u) % uint32_t(std::min(eng.vocab, 150000)));
                std::vector<int32_t> seqs[2];
                std::vector<float> marg[2], top1[2];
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
                        seqs[v].push_back(t); marg[v].push_back(v64[0] - v64[1]); top1[v].push_back(v64[0]); lpos++;
                    }
                    ms_v[v] = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - ta).count();
                }
                eng.attn_split_min = saved;
                int same = 0;
                while (same < 64 && seqs[0][size_t(same)] == seqs[1][size_t(same)]) same++;
                float dmax = 0.0f;   // selisih logit top-1 terbesar selama token masih sama
                for (int i = 0; i < same; ++i) dmax = std::max(dmax, std::fabs(top1[0][size_t(i)] - top1[1][size_t(i)]));
                printf("▸ Decode @%d token konteks: attention lama %.1f tok/s | split %.1f tok/s (%+.0f%%) | greedy identik %d/64 | maks |Δ logit top1| %.4f",
                       ctx, 64000.0 / ms_v[0], 64000.0 / ms_v[1], 100.0 * (ms_v[0] / ms_v[1] - 1.0), same, dmax);
                if (same < 64)
                    printf(" | top1-top2 di token %d: lama %.4f, split %.4f", same, marg[0][size_t(same)], marg[1][size_t(same)]);
                printf(" (aktif default: %s)\n", saved < (1 << 30) ? "ya" : "tidak");
                }
            }

            // Prefill A/B: chunk 8 (perilaku lama) vs chunk aktif, prompt 512 token (token acak; hanya waktu yang diukur)
            {
                std::vector<int32_t> pp(512);
                for (size_t i = 0; i < pp.size(); ++i) pp[i] = int32_t((i * 7919u + 13u) % uint32_t(std::min(eng.vocab, 150000)));
                for (int ch : {8, 32, eng.prefill_chunk}) {
                    const int saved = eng.prefill_chunk;
                    eng.prefill_chunk = ch;
                    double best = 1e30;
                    for (int it = 0; it < 2; ++it) {
                        eng.reset_states(); eng.ram_snap = StateSnapshot{};
                        int pos = 0; int32_t o = 0;
                        auto a = std::chrono::high_resolution_clock::now();
                        eng.prefill_range(pp, 0, pp.size(), pos, true, false, &o, nullptr, nullptr);
                        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - a).count());
                    }
                    eng.prefill_chunk = saved;
                    printf("▸ Prefill Bench (512 tok, chunk %2d):      %.1f ms => %.0f tok/s\n", ch, best, 512 * 1000.0 / best);
                    if (ch == eng.prefill_chunk || ch > eng.prefill_chunk) break;
                }
                // Kebenaran prefill: 32 token greedy setelah prompt yang sama, chunk 8 (jalur MMA-8 v1.0) vs chunk aktif.
                // 1.7.1.dev5: kelas MoE dengan expert MMA (kebijakan B) → cek TOLERANSI logit token terakhir prompt:
                // Batas ini untuk menangkap BUG (selisih beberapa satuan, teks rusak), bukan noise numerik: terukur
                // Δ 0.2 (top-k 8) dan 0.9 (top-k 4, batas expert ke-4/5 sensitif). Lolos bila Δ ≤ 2.0 dan argmax sama
                // atau selisih top1-top2 acuan < Δ (hampir seri).
                if (eng.prefill_chunk != 8 && eng.is_moe && eng.moe_group == 2) {
                    std::vector<float> lg[2];
                    int idx = 0;
                    for (int ch : {8, eng.prefill_chunk}) {
                        const int saved = eng.prefill_chunk; eng.prefill_chunk = ch;
                        eng.reset_states(); eng.ram_snap = StateSnapshot{};
                        int pos = 0; int32_t o = 0;
                        eng.prefill_range(pp, 0, pp.size(), pos, true, false, &o, nullptr, nullptr);
                        eng.prefill_chunk = saved;
                        const __fp16* L = (const __fp16*)[eng.b_logits contents];
                        lg[idx].assign(size_t(eng.vocab), 0.0f);
                        for (int i = 0; i < eng.vocab; ++i) lg[idx][size_t(i)] = float(L[i]);
                        idx++;
                    }
                    eng.reset_states(); eng.ram_snap = StateSnapshot{};
                    double mx = 0; int a0 = 0, a1 = 0;
                    for (int i = 0; i < eng.vocab; ++i) {
                        mx = std::max(mx, double(std::fabs(lg[1][size_t(i)] - lg[0][size_t(i)])));
                        if (lg[0][size_t(i)] > lg[0][size_t(a0)]) a0 = i;
                        if (lg[1][size_t(i)] > lg[1][size_t(a1)]) a1 = i;
                    }
                    double m2 = -1e30;
                    for (int i = 0; i < eng.vocab; ++i) if (i != a0) m2 = std::max(m2, double(lg[0][size_t(i)]));
                    const double margin = double(lg[0][size_t(a0)]) - m2;
                    // 1.8.5.dev7 Qwen4: batas 3.0. Chunk 8 lewat kernel decode (upmix fusi, router matvec), chunk besar lewat
                    // GEMM (split-K, router MMA); router Qwen4 sangat sensitif (layer 18–19: mlx bf16 pun menyimpang ±17% dari
                    // float32 di layer terakhir, cek_qwen4_lapis). Terukur Δ 2.199 dengan argmax sama. Bug tetap = beberapa satuan.
                    const double tol = eng.q4 ? 3.0 : 2.0;
                    const bool ok = mx <= tol && (a0 == a1 || margin < mx);
                    printf("▸ Prefill check (chunk %d vs 8):          %d/1 toleransi (Δlogit maks %.3f ≤ %.1f, argmax %s, selisih top1-top2 %.3f) [expert MMA, kebijakan B]\n",
                           eng.prefill_chunk, ok ? 1 : 0, mx, tol, a0 == a1 ? "sama" : "beda", margin);
                } else if (eng.prefill_chunk != 8) {
                    std::vector<int32_t> ref, got;
                    for (int ch : {8, eng.prefill_chunk}) {
                        const int saved = eng.prefill_chunk; eng.prefill_chunk = ch;
                        eng.reset_states(); eng.ram_snap = StateSnapshot{};
                        SpecStats gg = generate_adaptive(eng, pp, 0, 32, 0, SamplingConfig{}, cost, false, true);
                        eng.prefill_chunk = saved;
                        (ch == 8 ? ref : got) = gg.tokens;
                    }
                    int same = 0;
                    while (same < int(std::min(ref.size(), got.size())) && ref[size_t(same)] == got[size_t(same)]) same++;
                    printf("▸ Prefill check (chunk %d vs 8):          %d/%zu token greedy identik%s\n", eng.prefill_chunk, same, ref.size(),
                           same == int(ref.size()) ? "" : "  (selisih awal kecil bisa karena urutan penjumlahan fp16; selisih di token 0–1 = bug)");
                }

                // Expert berkelompok A/B (MoE): waktu prefill + 32 token greedy harus identik
                if (eng.is_moe) {
                    const int saved = eng.moe_group;
                    double ms[3] = {0, 0, 0}; std::vector<int32_t> toks[3]; std::vector<float> lg[3];
                    for (int v = 0; v < 3; ++v) {
                        eng.moe_group = v;
                        double best = 1e30;
                        for (int it = 0; it < 2; ++it) {
                            eng.reset_states(); eng.ram_snap = StateSnapshot{};
                            int pos = 0; int32_t o = 0;
                            auto a = std::chrono::high_resolution_clock::now();
                            eng.prefill_range(pp, 0, pp.size(), pos, true, false, &o, nullptr, nullptr);
                            best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - a).count());
                        }
                        ms[v] = best;
                        {   // logit token terakhir prompt (prefill penuh sekali lagi, head aktif)
                            eng.reset_states(); eng.ram_snap = StateSnapshot{};
                            int pos = 0; int32_t o = 0;
                            eng.prefill_range(pp, 0, pp.size(), pos, true, false, &o, nullptr, nullptr);
                            const __fp16* L = (const __fp16*)[eng.b_logits contents];
                            lg[v].assign(size_t(eng.vocab), 0.0f);
                            for (int i = 0; i < eng.vocab; ++i) lg[v][size_t(i)] = float(L[i]);
                        }
                        eng.reset_states(); eng.ram_snap = StateSnapshot{};
                        toks[v] = generate_adaptive(eng, pp, 0, 32, 0, SamplingConfig{}, cost, false, true).tokens;
                    }
                    eng.moe_group = saved; eng.reset_states(); eng.ram_snap = StateSnapshot{};
                    const char* nm[3] = {"lama", "kelompok", "MMA16"};
                    printf("▸ MoE expert (prefill 512, chunk %d, topK=%d):", eng.prefill_chunk, eng.top_k);
                    for (int v = 0; v < 3; ++v) {
                        int same = 0;
                        while (same < int(std::min(toks[0].size(), toks[v].size())) && toks[0][size_t(same)] == toks[v][size_t(same)]) same++;
                        double mx = 0; int a0 = 0, a1 = 0;
                        for (int i = 0; i < eng.vocab; ++i) {
                            mx = std::max(mx, double(std::fabs(lg[v][size_t(i)] - lg[0][size_t(i)])));
                            if (lg[0][size_t(i)] > lg[0][size_t(a0)]) a0 = i;
                            if (lg[v][size_t(i)] > lg[v][size_t(a1)]) a1 = i;
                        }
                        printf(" %s %.0f tok/s", nm[v], 512000.0 / ms[v]);
                        double m2 = -1e30;   // selisih top1-top2 acuan: argmax boleh terbalik bila < Δlogit
                        for (int i = 0; i < eng.vocab; ++i) if (i != a0) m2 = std::max(m2, double(lg[0][size_t(i)]));
                        if (v) printf(" (identik %d/%zu, Δlogit maks %.3f, argmax %s, selisih top1-top2 acuan %.3f)", same, toks[0].size(), mx,
                                      a0 == a1 ? "sama" : "BEDA", double(lg[0][size_t(a0)]) - m2);
                        if (v < 2) printf(" |");
                    }
                    printf(" (default mode %d)\n", saved);
                }
            }

            // Speculative Greedy vs Sampling + Auto System-Prompt Snapshot TTFT Benchmark!
            // CATATAN: prompt ini pola sintetis (deret angka berulang) → hampir semua draft cocok.
            // Angka spekulatif di bawah adalah BATAS ATAS; ukur juga di prompt nyata.
            std::vector<int32_t> pattern = {16, 11, 220, 17, 11, 220, 18, 11, 220, 19, 11, 220, 20, 11, 220, 21, 11, 220, 22, 11, 220, 23, 198};
            std::vector<int32_t> prompt;
            for (int r = 0; r < 16; ++r) prompt.insert(prompt.end(), pattern.begin(), pattern.end()); // 368-token prompt
            int sys_len = 320;

            SamplingConfig sc_greedy{};
            eng.reset_states(); eng.ram_snap = StateSnapshot{};
            SpecStats g0 = generate_adaptive(eng, prompt, 0, bench_toks, 0, sc_greedy, cost, false, true);

            eng.reset_states(); eng.ram_snap = StateSnapshot{};
            SpecStats gs = generate_adaptive(eng, prompt, sys_len, bench_toks, max_spec, sc_greedy, cost, false, true);
            int match = 0, lim = int(std::min(g0.tokens.size(), gs.tokens.size()));
            while (match < lim && g0.tokens[match] == gs.tokens[match]) match++;
            int n_dec = std::max(0, int(gs.tokens.size()) - 1);
            printf("▸ Live Speculative Bench (Greedy k=%d, pola sintetis): %d toks in %.1f ms => %.1f tok/s (%.2f tok/step, =greedy %d/%d)\n",
                   max_spec, n_dec, gs.decode_ms, n_dec * 1000.0 / std::max(gs.decode_ms, 0.01),
                   double(n_dec) / std::max(gs.steps, 1), match, lim);

            // Simulate a NEW stateless user arriving with the SAME 320-token system prompt + different user suffix!
            std::vector<int32_t> prompt_user2(prompt.begin(), prompt.begin() + sys_len);
            for (int i = 0; i < 16; ++i) prompt_user2.push_back(9707 + i);
            SamplingConfig sc_samp{}; sc_samp.temperature = 0.7f; sc_samp.top_p = 0.9f; sc_samp.top_k = 40; sc_samp.min_p = 0.05f; sc_samp.seed = 42;
            SpecStats gu2 = generate_adaptive(eng, prompt_user2, sys_len, bench_toks, max_spec, sc_samp, cost, false, true);
            int n_u2 = std::max(0, int(gu2.tokens.size()) - 1);
            printf("▸ Multi-User Baked-Prefix + Sampling:     %d toks in %.1f ms => %.1f tok/s (prefill=%.1f ms vs cold %.1f ms, reused=%d/%zu toks, snap=%.1f MB)\n",
                   n_u2, gu2.decode_ms, n_u2 * 1000.0 / std::max(gu2.decode_ms, 0.01),
                   gu2.prefill_ms, gs.prefill_ms, gu2.reused, prompt_user2.size(), eng.ram_snap.bytes() / 1e6);
            if (const char* tv = getenv("BIHABA_TOPK2_AB"); tv && atoi(tv) > 0) {   // dev16: sampling seed 42, top-64 1 vs 2 tahap
                std::vector<int32_t> seq[2]; double tps[2] = {0, 0};
                const bool sv = eng.topk2;
                for (int v = 0; v < 2; ++v) {
                    eng.topk2 = (v == 1); double best = 0;
                    for (int r = 0; r < 2; ++r) {
                        SpecStats g = generate_adaptive(eng, prompt_user2, sys_len, bench_toks, 0, sc_samp, cost, false, true);
                        const int n = std::max(0, int(g.tokens.size()) - 1);
                        best = std::max(best, n * 1000.0 / std::max(g.decode_ms, 0.01)); seq[v] = g.tokens;
                    }
                    tps[v] = best;
                }
                eng.topk2 = sv;
                int same = 0; const int lim2 = int(std::min(seq[0].size(), seq[1].size()));
                while (same < lim2 && seq[0][same] == seq[1][same]) ++same;
                printf("▸ Sampling A/B top-64 (seed 42, M=1, terbaik dari 2): 1 tahap %.2f | 2 tahap %.2f tok/s (%+.1f%%, identik %d/%d)\n",
                       tps[0], tps[1], 100.0 * (tps[1] / std::max(tps[0], 1e-9) - 1.0), same, lim2);
            }
            return 0;
        }

        static BihabaResidency g_rset;   // bobot + KV tetap ter-wire GPU selama server dipakai (residency.h)
        if (daemon_mode) {
            std::vector<id<MTLBuffer>> rb;
            for (auto& mf : eng.mapped_files) {
                if (mf.mtl_buf) rb.push_back(mf.mtl_buf);
                for (auto& sg : mf.segs) if (sg.buf) rb.push_back(sg.buf);
            }
            for (auto* v : {&eng.k_caches, &eng.v_caches, &eng.conv_states, &eng.dn_states, &eng.conv_alt, &eng.dn_alt})
                for (id<MTLBuffer> b : *v) if (b) rb.push_back(b);
            if (g_rset.start(eng.dev, rb))
                fprintf(stderr, "▸ residency: %d buffer, %.1f GB dijaga ter-wire GPU hingga %.0f s setelah request terakhir\n",
                        g_rset.n, g_rset.bytes / 1e9, g_rset.keep_s);
            if (eng.kisi_mode) {
                std::string why;
                const std::string fd = eng.kisi_files_dir(why);
                if (!fd.empty()) { eng.model_dir = fd; fprintf(stderr, "▸ KISI: tokenizer dan templat dari berkas tertanam (%s)\n", fd.c_str()); }
                else if (!why.empty()) fprintf(stderr, "▸ KISI: berkas tertanam tidak dipakai: %s\n", why.c_str());
            }
            const int kisi_states = eng.kisi_states_register();
            (void)kisi_states;
            // .kisi4 with a vision tower (visual.*, kept by kisi-convert --visi bawa): images are accepted
            const bool kisi_vision = eng.kisi_mode && eng.kf && eng.kf->find("visual.patch_embed.proj.weight") != nullptr;
            printf("{\"ready\":true,\"cancel\":true,\"yield\":true,\"lockstep\":true,\"version\":\"v15\",\"arch\":\"%s\",\"model_dir\":\"%s\",\"top_k\":%d,\"max_spec\":%d,\"baked_toks\":%d,\"max_seq\":%d,\"prefill_chunk\":%d%s}\n",
                   eng.arch_name.c_str(), eng.model_dir.c_str(), eng.top_k, max_spec, eng.ram_snap.pos, eng.max_seq, eng.prefill_chunk,
                   kisi_vision ? ",\"vision\":true" : "");
            fflush(stdout);
            // Bobot dipetakan langsung dari berkas: halaman yang belum ada di RAM dibaca dari SSD saat pertama dipakai
            // (MoE: tiap expert saat pertama dirutekan; tabel PLE Qwen4 per baris acak) → permintaan pertama setelah cache
            // file terbuang decode ±59–64 vs 71 tok/s (diukur setelah `sudo purge`). Setelah "ready", satu thread QoS
            // rendah menyentuh tiap halaman sekali, tanpa menunda permintaan. BIHABA_PREFETCH=0 → mati.
            if (!eng.awal_on && (!getenv("BIHABA_PREFETCH") || strcmp(getenv("BIHABA_PREFETCH"), "0") != 0)) {
                std::vector<std::pair<const uint8_t*, size_t>> spans;
                for (const auto& mf : eng.mapped_files)
                    if (mf.mapped && mf.mapped != MAP_FAILED && mf.fsize) spans.push_back({(const uint8_t*)mf.mapped, mf.fsize});
                std::thread([spans] {
                    pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
                    const auto t0 = std::chrono::steady_clock::now();
                    const size_t pg = size_t(getpagesize());
                    size_t total = 0; volatile uint8_t sink = 0;
                    for (const auto& sp : spans) {
                        for (size_t o = 0; o < sp.second; o += pg) sink ^= sp.first[o];
                        total += sp.second;
                    }
                    (void)sink;
                    fprintf(stderr, "▸ prefetch: %.1f GB bobot di RAM (%.1f s)\n", total / 1e9,
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                }).detach();
            }
            std::string line;
            // vision (dimuat saat gambar pertama datang); vis_tainted = state engine berisi gambar → permintaan berikut
            // tanpa gambar wajib mulai bersih (token pad sama untuk gambar berbeda → cache prefix tidak boleh dipakai).
            std::unique_ptr<VisionTower> vtower;
            bool vis_tainted = false;
            int img_tok = 248056;
            // .kisi4: config.json and preprocessor_config.json come from the folder of its embedded files
            const std::string vis_dir = eng.kisi_mode ? eng.model_dir : model_path;
            if (NSData* cd = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:(vis_dir + "/config.json").c_str()]]) {
                NSDictionary* cj = [NSJSONSerialization JSONObjectWithData:cd options:0 error:nil];
                if (cj[@"image_token_id"]) img_tok = [cj[@"image_token_id"] intValue];
            }
            while (std::getline(std::cin, line)) {
                if (line.empty()) continue;
                g_rset.touch();
                struct TouchAtEnd { ~TouchAtEnd() { g_rset.touch(); } } touch_at_end;   // juga saat request selesai
                NSData* reqData = [NSData dataWithBytes:line.data() length:line.size()];
                NSDictionary* req = [NSJSONSerialization JSONObjectWithData:reqData options:0 error:nil];
                if (!req) continue;

                NSString* cmd = req[@"cmd"];
                if (cmd && [cmd isEqualToString:@"clear_state"]) {
                    // Buang snapshot prefix di RAM + cache percakapan. File .tstate hasil bake tidak disentuh;
                    // checkpoint tingkat disk (BIHABA_CKPT_DIR) adalah cache percakapan → ikut dihapus.
                    const double freed = eng.ram_snap.bytes() / 1e6;
                    const double freed_ck = (eng.ckpt_bytes() + eng.dk_bytes()) / 1e6;
                    eng.ram_snap = StateSnapshot{};
                    eng.ckpt_clear();
                    eng.dk_clear();
                    eng.reset_states();
                    eng.vis = Qwen35Engine::VisCtx{}; vis_tainted = false;
                    printf("{\"cleared\":true,\"mb\":%.1f}\n", freed + freed_ck);
                    fflush(stdout);
                    continue;
                }
                if (cmd && [cmd isEqualToString:@"bake"]) {
                    std::vector<int32_t> pids;
                    for (NSNumber* num in req[@"prompt_ids"]) pids.push_back([num intValue]);
                    std::string out_p = req[@"path"] ? [req[@"path"] UTF8String] : "";
                    bool bad_bake = false;
                    for (int32_t t : pids) if (t < 0 || t >= eng.vocab) { bad_bake = true; break; }
                    if (pids.empty() || bad_bake || int(pids.size()) + 9 > eng.max_seq) {
                        printf("{\"baked\":false,\"error\":\"prefix %zu token kosong/di luar vocab/melebihi max_seq %d\"}\n", pids.size(), eng.max_seq);
                        fflush(stdout);
                        continue;
                    }
                    auto tb0 = std::chrono::high_resolution_clock::now();
                    eng.reset_states();
                    int pos = 0;
                    eng.prefill_range(pids, 0, pids.size(), pos, false, false, nullptr, nullptr, nullptr);
                    eng.capture_snapshot(eng.ram_snap, pids, pos);
                    bool saved = out_p.empty() ? true : eng.save_snapshot_file(eng.ram_snap, out_p);
                    double bms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tb0).count();
                    printf("{\"baked\":%s,\"tokens\":%d,\"mb\":%.1f,\"ms\":%.1f}\n",
                           saved ? "true" : "false", pos, eng.ram_snap.bytes() / 1e6, bms);
                    fflush(stdout);
                    continue;
                }
                if (cmd && [cmd isEqualToString:@"load_state"]) {
                    std::string in_p = req[@"path"] ? [req[@"path"] UTF8String] : "";
                    auto tb0 = std::chrono::high_resolution_clock::now();
                    bool ok = eng.load_snapshot_file(eng.ram_snap, in_p);
                    double bms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tb0).count();
                    printf("{\"loaded\":%s,\"tokens\":%d,\"mb\":%.1f,\"ms\":%.1f}\n",
                           ok ? "true" : "false", eng.ram_snap.pos, eng.ram_snap.bytes() / 1e6, bms);
                    fflush(stdout);
                    continue;
                }

                std::vector<int32_t> pids;
                for (NSNumber* num in req[@"prompt_ids"]) pids.push_back([num intValue]);
                int mt         = req[@"max_tokens"]  ? [req[@"max_tokens"] intValue]  : 512;
                int prefix_len = req[@"prefix_len"]  ? [req[@"prefix_len"] intValue]  : 0;
                int sp_k       = req[@"max_spec"]    ? std::min(7, std::max(0, [req[@"max_spec"] intValue])) : max_spec;
                if (mt < 1) mt = 1;
                // ── vision: "images": [path, ...] (satu token pad per gambar di prompt_ids) ──
                double vit_ms = 0.0;
                bool vis_compat = false;
                NSArray* imgs = req[@"images"];
                const bool has_img = [imgs isKindOfClass:[NSArray class]] && imgs.count > 0;
                if (has_img) {
                    std::string verr;
                    if (!vtower) {
                        vtower = std::make_unique<VisionTower>();
                        if (!vtower->load(vis_dir, eng.dev, eng.kisi_mode ? eng.kf.get() : nullptr)) { verr = vtower->err; vtower.reset(); }
                    }
                    std::vector<std::string> paths;
                    for (NSString* pth in imgs) if ([pth isKindOfClass:[NSString class]]) paths.push_back([pth UTF8String]);
                    const Qwen35Engine::VisCtx prev = eng.vis;
                    if (verr.empty() && vtower) vis_prepare(eng, *vtower, vis_dir, pids, paths, img_tok, verr, &vit_ms);
                    // State boleh dipakai ulang hanya bila semua gambar di state lama identik (path = hash isi) di posisi sama
                    // → giliran lanjutan percakapan bergambar tidak mem-prefill ulang seluruh riwayat.
                    vis_compat = verr.empty() && vis_tainted && prev.active && prev.spans.size() <= eng.vis.spans.size();
                    for (size_t q = 0; vis_compat && q < prev.spans.size(); ++q)
                        vis_compat = prev.spans[q].start == eng.vis.spans[q].start && prev.spans[q].count == eng.vis.spans[q].count
                                     && prev.paths[q] == eng.vis.paths[q];
                    if (!verr.empty()) {
                        NSString* em = [NSString stringWithUTF8String:("vision: " + verr).c_str()];
                        NSData* ej = [NSJSONSerialization dataWithJSONObject:@{@"done": @YES, @"error": em, @"tokens": @0} options:0 error:nil];
                        printf("%s\n", std::string((const char*)ej.bytes, ej.length).c_str());
                        fflush(stdout);
                        eng.vis = Qwen35Engine::VisCtx{};
                        continue;
                    }
                    if (!vis_compat) { eng.ckpt_clear(); eng.reset_states(); }   // gambar lain / percakapan lain → mulai bersih
                    prefix_len = 0;
                    vis_tainted = true;
                } else if (vis_tainted) {
                    eng.vis = Qwen35Engine::VisCtx{};
                    eng.ckpt_clear(); eng.reset_states();
                    vis_tainted = false;
                }
                if (prefix_len < 0 || size_t(prefix_len) >= pids.size()) prefix_len = 0;
                if (pids.empty() || int(pids.size()) + mt + 9 > eng.max_seq) {
                    printf("{\"done\":true,\"error\":\"prompt (%zu token) + max_tokens (%d) melebihi max_seq (%d)\",\"tokens\":0}\n",
                           pids.size(), mt, eng.max_seq);
                    fflush(stdout);
                    continue;
                }
                bool bad_tok = false;
                for (int32_t t : pids) if (t < 0 || t >= eng.vocab) { bad_tok = true; break; }
                if (bad_tok) {
                    printf("{\"done\":true,\"error\":\"token id di luar vocab\",\"tokens\":0}\n");
                    fflush(stdout);
                    continue;
                }

                SamplingConfig sc = def_sc;
                if (req[@"temperature"]) sc.temperature = [req[@"temperature"] floatValue];
                if (req[@"top_p"])       sc.top_p       = [req[@"top_p"] floatValue];
                if (req[@"top_k"])       sc.top_k       = [req[@"top_k"] intValue];
                if (req[@"min_p"])       sc.min_p       = [req[@"min_p"] floatValue];
                if (req[@"rep_penalty"]) sc.rep_pen     = [req[@"rep_penalty"] floatValue];
                if (req[@"seed"])        sc.seed        = uint32_t([req[@"seed"] unsignedIntValue]);
                g_req_fresh_oa = req[@"seed"] != nil;

                g_cancel.store(false, std::memory_order_relaxed);
                g_yield.store(false, std::memory_order_relaxed);
                if ([req[@"lockstep"] boolValue] && !has_img) {   // constrained decoding: Python memilih per token
                    eng.pending_ckpt_at = -1;
                    double pf = 0, dm = 0; int reused = 0, forced = 0;
                    const int n = generate_lockstep(eng, pids, prefix_len, mt, sc, pf, dm, reused, forced);
                    printf("{\"done\":true,\"tokens\":%d,\"ms\":%.1f,\"prefill_ms\":%.1f,\"reused\":%d,\"baked_toks\":%d,\"tps\":%.1f,\"forced\":%d,\"prompt_toks\":%zu,\"cancelled\":%s}\n",
                           n, dm, pf, reused, eng.ram_snap.pos, dm > 0 ? n * 1000.0 / dm : 0.0, forced, pids.size(),
                           g_cancel.load(std::memory_order_relaxed) ? "true" : "false");
                    fflush(stdout);
                    continue;
                }
                eng.pending_ckpt_at = (req[@"ckpt_at"] && !has_img) ? [req[@"ckpt_at"] intValue] : -1;
                SpecStats st = generate_adaptive(eng, pids, prefix_len, mt, sp_k, sc, cost, true);
                int n_dec = std::max(0, int(st.tokens.size()) - 1);
                double tps = (st.decode_ms > 0.0) ? (n_dec * 1000.0 / st.decode_ms) : 0.0;
                printf("{\"done\":true,\"tokens\":%d,\"ms\":%.1f,\"prefill_ms\":%.1f,\"reused\":%d,\"baked_toks\":%d,\"tps\":%.1f,\"tok_per_step\":%.2f,\"proposed\":%d,\"accepted\":%d,\"ckpt\":%d,\"ckpts\":%zu,\"ckpt_mb\":%.0f,\"ckpt_disk\":%d,\"vit_ms\":%.1f,\"prompt_toks\":%zu,\"vis_reuse\":%s,\"cancelled\":%s,\"gpu_ms\":%.1f,\"enc_ms\":%.1f,\"steps\":%d}\n",
                       n_dec, st.decode_ms, st.prefill_ms, st.reused, eng.ram_snap.pos, tps, double(n_dec) / std::max(st.steps, 1),
                       st.proposed, st.accepted, eng.last_ckpt_hit, eng.ckpts.size(), eng.ckpt_bytes() / 1e6, eng.last_dk_hit, vit_ms, pids.size(), vis_compat ? "true" : "false",
                       g_cancel.load(std::memory_order_relaxed) ? "true" : "false", st.gpu_ms, st.enc_ms, st.steps);
                fflush(stdout);
                // setelah "done" terkirim (tidak menambah latensi klien); tidak untuk gambar (token pad sama untuk gambar berbeda)
                if ((([req[@"snap_end"] boolValue] && !g_cancel.load(std::memory_order_relaxed)) ||
                     g_yield.load(std::memory_order_relaxed)) && !has_img && !vis_tainted)
                    eng.ckpt_add_end_turn();
            }
        }
    }
    return 0;
}
