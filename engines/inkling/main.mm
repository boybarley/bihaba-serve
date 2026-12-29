// bihaba-inkling — Inkling 2 Mini (inkling2_loop) on Metal, Bihaba-Metal.
// Created by Boy Barley (Bihaba — Team Pasai Aceh), written with Claude.
//
// Decode: one token per step, one command buffer per token. Prompt: chunks of up to TMAX tokens layer by layer
// (prefill); BIHABA_INK_LAMA=prefill feeds the prompt token by token instead. Reference: mlx-vlm models/inkling2 (ec9a754); rounding points as noted in kernels.metal.
//
//   bihaba-inkling MODEL_DIR --ids "1 2 3" | --ids-file F  [--n 64] [--max-seq 8192] [--dump OUT.bin]
//                  [--gambar IMG ...] [--dump-vision OUT]   (image tokens 200054 in the ids take the image features)
//
// --dump writes, for every prompt token, the state entering each of the 48 layer visits and the final normalized
// state (f32 [T, 49, D]); scripts/cek_inkling.py compares it with scripts/dump_inkling.py.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <array>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>
#include <csignal>
#include <iostream>
#include <random>
#include <algorithm>
#include <cctype>
#include <thread>
#include <atomic>
#include <memory>
#include <pthread.h>
#include <mach/mach.h>
#include "../kisi/kisi_reader.h"   // KISI 4.4 (draft 2) family 4: the model as one .kisi4 file

// ------------------------------------------------------------------------------------------------ parameter structs
struct QmvP { uint32_t N, K, round_out; float mul; };
struct NormP { uint32_t D; float eps; uint32_t has_w, round_out; };
struct EmbP { uint32_t D, token; };
struct ResP { uint32_t D, R, Q, norm; };
// prefill (chunks of T tokens)
struct QmmP { uint32_t N, K, round_out; float mul; uint32_t T, ldx, ldy; };
struct EmbBP { uint32_t D, T; };
struct RowsP { uint32_t n, sld, dld, rows; };
struct ResBP { uint32_t D, R, Q, norm, ld; };
struct CtlBP { uint32_t D, rank; float eps; uint32_t xo0, xo1, xo2, T, n; };
struct ConvBP { uint32_t C, W; float divisor; uint32_t has_res, round_out, T; };
struct DConvBP { uint32_t C, W, hd; float divisor; uint32_t T, dld; };
struct PrepBP { uint32_t heads, kv; float clip, rel_clip, eps; uint32_t global_; float log_alpha, log_floor;
                uint32_t pos0, cap; };
struct AttBP { uint32_t heads, kv, pos0, cap, extent; float scale; uint32_t sliding, win; };
struct RouteBP { uint32_t E, D, topk; float route_scale; uint32_t T; };
struct GrpP { uint32_t E, T, topk; };
struct MmP { uint32_t N, K, T, ldx, ldy, has_bias; };
struct LnP { uint32_t D; float eps; };
struct VEmbP { uint32_t D, M; };
struct VRopeP { uint32_t N, heads; };
struct VAttP { uint32_t N, heads; float scale; uint32_t dbg = 0; };
struct VScP { uint32_t D, n; };
struct ScatP { uint32_t D, m; };
struct SumKP { uint32_t N, topk, T; };
static constexpr uint32_t TMAX = 512;   // prompt tokens per prefill chunk
struct CtlP { uint32_t D, rank; float eps; };
struct ConvP { uint32_t C, W; float divisor; uint32_t has_res, round_out; };
struct DConvP { uint32_t C, W, hd; float divisor; };
struct PrepP { uint32_t heads, kv; float clip, rel_clip, eps, tau; };
struct AttP { uint32_t heads, kv, pos, start, cap, extent; float scale; };
struct RouteP { uint32_t E, D, topk; float route_scale; };
struct MoeP { uint32_t N, K, topk, fmt; float gcap, ucap; uint32_t cut = 0; };
struct Ctl3P { uint32_t D, rank; float eps; uint32_t xo0, xo1, xo2; };

static void die(const std::string& m) { fprintf(stderr, "bihaba-inkling: %s\n", m.c_str()); exit(1); }

// ------------------------------------------------------------------------------------------------ weights
struct Tensor { id<MTLBuffer> buf = nil; std::string dtype; std::vector<int64_t> shape; };

struct Weights {
    std::map<std::string, Tensor> t;
    const Tensor& get(const std::string& n) const {
        auto it = t.find(n);
        if (it == t.end()) die("tensor tidak ada: " + n);
        return it->second;
    }
    bool has(const std::string& n) const { return t.count(n) > 0; }
};

static NSDictionary* read_json(const std::string& path) {
    NSData* d = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]];
    if (!d) die("tidak bisa membaca " + path);
    NSError* e = nil;
    id j = [NSJSONSerialization JSONObjectWithData:d options:0 error:&e];
    if (![j isKindOfClass:[NSDictionary class]]) die("JSON tidak sah: " + path);
    return j;
}

// ------------------------------------------------------------------------------------------------ KISI (4.4 family 4)
// MODEL may be a .kisi4 file written by mlx_ke_kisi.py 0.5 (KISI 4.4 draft 2, profile family 4 inkling2_loop). The
// tensors are the MLX checkpoint's bytes, so the engine sees exactly the same weights: names go back to the MLX names
// (4.4 section 3.4 in reverse), QPACK tensors get their packed U32 shape back, config.json comes from the file.
static kisi::File* g_kisi = nullptr;
static bool is_kisi(const std::string& p) { return p.size() > 6 && p.compare(p.size() - 6, 6, ".kisi4") == 0; }

static NSDictionary* model_json(const std::string& dir, const std::string& name) {
    if (!g_kisi) return read_json(dir + "/" + name);
    const kisi::EmbeddedFile* f = g_kisi->file(name);
    if (!f) die("KISI: " + name + " tidak tertanam di " + dir);
    NSData* d = [NSData dataWithBytes:g_kisi->file_data(*f) length:f->bytes];
    id j = [NSJSONSerialization JSONObjectWithData:d options:0 error:nil];
    if (![j isKindOfClass:[NSDictionary class]]) die("KISI: JSON tidak sah: " + name);
    return j;
}

static void open_kisi(const std::string& path) {
    g_kisi = new kisi::File();
    g_kisi->set_reader_minor(4);                       // 4.4 draft 2: minors 0 … 4
    if (!g_kisi->open(path)) die("KISI ditolak: " + g_kisi->error());
    const kisi::Profile& P = g_kisi->prof();
    if (!(P.present && P.known && P.family == 4)) die("KISI: bukan profil keluarga 4 (inkling2_loop); tidak didukung engine ini");
}

// Cold start, BIHABA_INK_AWAL=n (n reader threads, 1 … 16; unset = 4, 0 = off). From a cold page cache the warm-up
// before "ready" faults the weights in from the SSD page by page (about 5 s of an 8 s cold start on Inkling 2 Mini).
// Here n threads read the file in 4 MiB pread chunks as soon as it is open, before the Metal device and the kernels:
// first the text weights other than the experts and the embedding, then those two, then the vision tower. The pages
// land in the buffer cache the mapping shares, so the warm-up finds them in RAM. Nothing is copied into the engine
// and no weight changes. When on, it replaces the low-QoS prefetch after "ready". A chunk whose pages are all in RAM
// already (mincore) is skipped. A warm start is caught first from 64 chunks spread over the file: when all are in
// RAM the early read does not start at all and the prefetch after "ready" runs as before, so a warm start pays nothing.
static int g_awal = 0;
static bool all_resident(const uint8_t* p, uint64_t len, std::vector<char>& v) {
    const uintptr_t pg = uintptr_t(getpagesize()), a = uintptr_t(p) & ~(pg - 1);
    const size_t L = size_t(uintptr_t(p) + len - a), n = (L + pg - 1) / pg;
    v.resize(n);
#ifdef __APPLE__
    if (mincore((caddr_t)a, L, v.data()) != 0) return false;
#else
    if (mincore((void*)a, L, reinterpret_cast<unsigned char*>(v.data())) != 0) return false;
#endif
    for (size_t i = 0; i < n; ++i) if (!(v[i] & 1)) return false;
    return true;
}
static void early_read_start(const std::string& path) {
    const char* v = getenv("BIHABA_INK_AWAL");
    g_awal = v ? std::max(0, std::min(16, atoi(v))) : 4;
    if (!g_awal) return;
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { g_awal = 0; return; }
    const uint8_t* const base = g_kisi->base();
    std::vector<std::pair<uint64_t, uint64_t>> grp[3];
    for (const kisi::Tensor& t : g_kisi->tensors_list()) {
        if (t.shard != 0 || !t.bytes) continue;
        const int g = t.name.rfind("visual.", 0) == 0 ? 2 : (t.ndim == 3 || t.name == "emb") ? 1 : 0;
        grp[g].push_back({uint64_t(t.data - base), t.bytes});
    }
    const uint64_t CH = 4ull << 20;
    struct Chunk { uint64_t off, len; int g; };
    auto chunks = std::make_shared<std::vector<Chunk>>();
    size_t n0 = 0;
    for (int g = 0; g < 3; ++g) {
        auto& r = grp[g];
        std::sort(r.begin(), r.end());
        std::vector<std::pair<uint64_t, uint64_t>> m;           // ranges, neighbours under 64 KiB apart merged
        for (auto& x : r) {
            if (!m.empty() && x.first <= m.back().first + m.back().second + (64u << 10))
                m.back().second = std::max(m.back().second, x.first + x.second - m.back().first);
            else m.push_back(x);
        }
        for (auto& x : m)
            for (uint64_t o = 0; o < x.second; o += CH) chunks->push_back({x.first + o, std::min(CH, x.second - o), g});
        if (g == 0) n0 = chunks->size();
    }
    {
        std::vector<char> vec;
        const size_t ns = std::min<size_t>(64, chunks->size());
        size_t in = 0;
        for (size_t i = 0; i < ns; ++i) {
            const Chunk& c = (*chunks)[i * chunks->size() / ns];
            in += all_resident(base + c.off, c.len, vec);
        }
        if (in == ns) {
            fprintf(stderr, "▸ baca awal: dilewati, berkas sudah di RAM\n");
            ::close(fd);
            g_awal = 0;
            return;
        }
    }
    struct St { std::atomic<size_t> next{0}, done{0}, done0{0}, bytes{0}, bytes0{0}, skip{0}; int live; };
    auto st = std::make_shared<St>();
    st->live = g_awal;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < g_awal; ++i)
        std::thread([=] {
            std::vector<uint8_t> buf(CH);
            std::vector<char> vec;
            for (size_t k; (k = st->next.fetch_add(1)) < chunks->size();) {
                const Chunk& c = (*chunks)[k];
                uint64_t got = 0;
                if (all_resident(base + c.off, c.len, vec)) { st->skip += c.len; got = c.len; }
                while (got < c.len) {
                    const ssize_t r = ::pread(fd, buf.data(), size_t(c.len - got), off_t(c.off + got));
                    if (r <= 0) break;
                    got += uint64_t(r);
                }
                st->bytes += got;
                if (c.g == 0) {
                    st->bytes0 += got;
                    if (st->done0.fetch_add(1) + 1 == n0)
                        fprintf(stderr, "▸ baca awal: bobot teks tanpa expert %.2f GB dalam %.2f s\n", st->bytes0 / 1e9,
                                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                }
                if (st->done.fetch_add(1) + 1 == chunks->size()) {
                    fprintf(stderr, "▸ baca awal: %.1f GB (%.1f GB sudah di RAM) dengan %d thread dalam %.1f s\n",
                            st->bytes / 1e9, st->skip / 1e9, st->live,
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                    ::close(fd);
                }
            }
        }).detach();
}

// KISI name -> the engine's name (MLX name without "language_model."): 4.4 section 3.4 in reverse
static std::string kisi_to_mlx(const std::string& k) {
    static const std::map<std::string, std::string> top = {
        {"emb", "model.embed_tokens"}, {"kepala", "lm_head"}, {"norm_akhir", "model.norm"}, {"embed_norm", "model.embed_norm"},
        {"final_input.query", "model.final_input.query"}, {"message_queries", "model.message_queries"}};
    auto it = top.find(k);
    if (it != top.end()) return it->second;
    if (k.rfind("visual.", 0) == 0) return "vision_tower." + k.substr(7);
    if (k.size() > 1 && k[0] == 'L' && isdigit((unsigned char)k[1])) {
        const size_t dot = k.find('.');
        if (dot != std::string::npos) return "model.layers." + k.substr(1, dot - 1) + k.substr(dot);
    }
    die("KISI: nama tensor tidak dikenal " + k);
    return "";
}

static void load_weights_kisi(id<MTLDevice> dev, Weights& W) {
    const auto& ts = g_kisi->tensors_list();
    std::vector<int> role(ts.size(), 0), owner(ts.size(), -1);   // role 1 scales, 2 biases, 3 weight_scale_2 of QPACK tensor owner
    for (size_t j = 0; j < ts.size(); ++j) if (ts[j].dtype == kisi::QPACK) {
        const int c[3] = {ts[j].scales, ts[j].biases, ts[j].gscale};
        for (int r = 0; r < 3; ++r) if (c[r] >= 0) { role[c[r]] = r + 1; owner[c[r]] = (int)j; }
    }
    // Zero-copy (4.4 section 6, writer recommendation): a tensor that starts on a page of the mapping becomes its own
    // Metal buffer over the file's pages (newBufferWithBytesNoCopy, length rounded up to the page; the mapping covers
    // it). Smaller or unaligned tensors are copied as before. BIHABA_INK_NOCOPY=0 copies everything (comparison).
    const size_t pg = size_t(getpagesize());
    const bool nocopy = !getenv("BIHABA_INK_NOCOPY") || strcmp(getenv("BIHABA_INK_NOCOPY"), "0") != 0;
    size_t mapped = 0;
    auto strip_w = [](std::string s) { return s.size() > 7 && s.compare(s.size() - 7, 7, ".weight") == 0 ? s.substr(0, s.size() - 7) : s; };
    size_t total = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        const kisi::Tensor& t = ts[i];
        Tensor T;
        T.dtype = t.dtype == kisi::QPACK ? "U32" : kisi::dtype_name(t.dtype);
        for (uint32_t k = 0; k < t.ndim; ++k) T.shape.push_back((int64_t)t.shape[k]);
        if (t.dtype == kisi::QPACK) T.shape.back() = (int64_t)(t.cols() * t.qbits / 32);   // packed words, as in MLX
        T.buf = nil;
        if (nocopy && t.bytes >= pg && (uintptr_t)t.data % pg == 0) {
            T.buf = [dev newBufferWithBytesNoCopy:(void*)t.data length:(t.bytes + pg - 1) / pg * pg
                                          options:MTLResourceStorageModeShared deallocator:nil];
            if (T.buf) mapped += t.bytes;
        }
        if (!T.buf) T.buf = [dev newBufferWithBytes:t.data length:std::max<uint64_t>(t.bytes, 4) options:MTLResourceStorageModeShared];
        total += t.bytes;
        if (role[i]) {
            static const char* suf[] = {"", ".scales", ".biases", ".weight_scale_2"};
            W.t[strip_w(kisi_to_mlx(ts[owner[i]].name)) + suf[role[i]]] = T;
        } else {
            const std::string m = kisi_to_mlx(t.name);
            W.t[m] = T;
            if (m.rfind("vision_tower.", 0) != 0) W.t[m + ".weight"] = T;   // 3.4: one trailing .weight was removed
        }
    }
    fprintf(stderr, "▸ KISI minor %u keluarga 4: %zu tensor (teks + vision), %.2f GB; %.2f GB dipetakan tanpa salin\n",
            g_kisi->format_minor(), ts.size(), total / 1e9, mapped / 1e9);
}

static void load_weights(id<MTLDevice> dev, const std::string& dir, Weights& W) {
    if (g_kisi) { load_weights_kisi(dev, W); return; }
    NSDictionary* idx = read_json(dir + "/model.safetensors.index.json")[@"weight_map"];
    std::set<std::string> files;
    for (NSString* k in idx) files.insert([idx[k] UTF8String]);
    size_t total = 0;
    for (const auto& f : files) {
        const std::string path = dir + "/" + f;
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) die("tidak bisa membuka " + path);
        struct stat st; fstat(fd, &st);
        void* m = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (m == MAP_FAILED) die("mmap gagal: " + path);
        uint64_t hl; memcpy(&hl, m, 8);
        NSData* hd = [NSData dataWithBytesNoCopy:(char*)m + 8 length:hl freeWhenDone:NO];
        NSDictionary* h = [NSJSONSerialization JSONObjectWithData:hd options:0 error:nil];
        const char* base = (const char*)m + 8 + hl;
        for (NSString* k in h) {
            if ([k isEqualToString:@"__metadata__"]) continue;
            std::string name = [k UTF8String];
            const bool vis = name.rfind("vision_tower.", 0) == 0;
            if (!vis && name.rfind("language_model.", 0) != 0) continue;   // text model and vision tower
            NSDictionary* v = h[k];
            Tensor T;
            T.dtype = [v[@"dtype"] UTF8String];
            for (NSNumber* s in v[@"shape"]) T.shape.push_back([s longLongValue]);
            NSArray* off = v[@"data_offsets"];
            const size_t a = [off[0] unsignedLongLongValue], b = [off[1] unsignedLongLongValue];
            T.buf = [dev newBufferWithBytes:base + a length:(b > a ? b - a : 4) options:MTLResourceStorageModeShared];
            total += b - a;
            W.t[vis ? name : name.substr(strlen("language_model."))] = T;
        }
        munmap(m, st.st_size);
    }
    fprintf(stderr, "▸ %zu tensor (teks + vision), %.2f GB\n", W.t.size(), total / 1e9);
}

// ------------------------------------------------------------------------------------------------ engine
struct Lin { id<MTLBuffer> w, s, b; uint32_t N, K; };   // affine 8-bit linear
struct QmmKP { uint32_t N, K, T, ldx, S, kpart; };
struct QmmRedP { uint32_t N, T, S, ldy, round_out; float mul; };
struct Expert { uint32_t fmt; id<MTLBuffer> w, s, b, g; };  // g: per-expert global scale (NVFP4)
struct VLayer {                                              // vision encoder layer
    id<MTLBuffer> ln1w, ln1b, ln2w, ln2b, lam1, lam2, qb, kb, vb, ob, fc1b, fc2b;
    Lin q, k, v, o, fc1, fc2;
};
struct Layer {
    bool sliding, boundary, core;
    id<MTLBuffer> q_in_norm, k_in_norm, v_in_norm, post_norm;   // input_layernorm when sliding (q_in_norm)
    id<MTLBuffer> attn_query, mlp_query;                        // f32 [Q, D] / [D] (attn_query nil for layer 0)
    uint32_t attn_q;
    Lin q, k, v, r, o, gate;
    id<MTLBuffer> sink, q_scale, rel_scale, rel_proj;
    id<MTLBuffer> kconv, vconv, kstatic, vstatic, kdyn, vdyn;   // sliding: kconv/vconv; global: static + dyn proj
    id<MTLBuffer> attn_conv, mlp_conv;
    id<MTLBuffer> gate_w, gate_bias;
    Expert eg, eu, ed;
    id<MTLBuffer> ctl[4][3];   // attn, k, v, mlp : down, forget, gain
};

struct Visit {
    int layer;
    id<MTLBuffer> kc, vc;      // bf16 [cap, kv, 128]
    uint32_t cap;
    id<MTLBuffer> st[4];       // conv states f32 [W-1, C]: k, v, attn, mlp
};

// BIHABA_INK_LAMA=ares,ctl,moe: pakai kernel versi lama untuk bagian itu (mencari kernel yang mengubah angka)
static std::set<std::string> g_old;
static uint32_t g_qt = 0;      // BIHABA_INK_QT: largest prefill chunk for qmm8t (0 = off; measured slower: 16 tok 375 -> 483 ms)
static uint32_t g_qk = 32;     // BIHABA_INK_QK: largest prefill chunk for qmm8sk (split K; 0 = off). Measured, 16 / 32
                               // tokens: --uji-qmm 1.91 -> 0.39 / 1.85 -> 0.69 ms per visit, prefill 366 -> 301 / 536 -> 441 ms
static id<MTLBuffer> g_qk_part = nil;   // partial tiles of qmm8sk: S x T x N floats
static uint32_t g_cut = 4;     // BIHABA_INK_CUT: experts with <= this many tokens use the scalar MoE kernels
struct Engine {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    std::map<std::string, id<MTLComputePipelineState>> ps;
    Weights W;
    // config
    uint32_t D = 2304, V = 201024, Vu = 200058, L = 24, H = 24, KV = 8, HD = 128, DREL = 16, EXT = 1024, WIN = 1024;
    uint32_t E = 128, TOPK = 8, FF = 1152, CONV = 4, core_start = 6, core_end = 18, passes = 3, rank = 64;
    float eps = 1e-6f, clip = 22.627417f, rel_clip = 8.0f, gcap = 4.0f, ucap = 25.0f, route_scale = 8.0f, cap = 30.0f;
    float log_floor = 8192.0f, log_alpha = 0.1f;
    uint32_t max_seq = 8192;
    int dump_visit = -1;   // BIHABA_INK_DUMP_VISIT: internals of this visit (debug)
    size_t inner_len = 0;
    std::vector<int> visit_layer;
    std::vector<Layer> layers;
    std::vector<Visit> visits;
    Lin embed, head;
    id<MTLBuffer> embed_norm, final_norm, final_query, msg_queries;
    // scratch
    id<MTLBuffer> x, xprelude, stack, bank, mixed, parts, xn, qb, kb, vb, rb, gb, sinkb, kk, vv, dynk, dynv, ao, ag,
        attn, resid, hidden, hidden2, hn, mo, xnew, msgs, idx, wts, act, sc, logits, amv, ami, dump, ctlo, inner,
        pair, hid, score, sw, apart;
    // vision tower (Inkling ViT)
    bool vision = false;
    uint32_t vD = 1024, vH = 16, vFF = 4096, merge = 2, patch = 20, pgrid = 32, img_token = 200054;
    float v_eps = 1e-5f, v_theta = 10000.0f;
    std::vector<VLayer> vl;
    id<MTLBuffer> patch_w, pos_emb, cls_e, cls_pos, pre_w, pre_b;
    Lin proj_in, proj_out;
    id<MTLBuffer> feat = nil;            // image features [total, D] for the prompt
    std::vector<int> fidx;               // per prompt position: feature row or -1
    // prefill chunk buffers ([TMAX] rows; stack/bank [8][TMAX][D], mixed/parts/xn [3][TMAX][D], msgs [4][TMAX][D])
    struct {
        id<MTLBuffer> ids, h, x, xpre, stack, bank, mixed, parts, xn, q, k, v, r, g, sink, kk, vv, dynk, dynv, ao, ag,
            attn, resid, hidden, hidden2, hn, mo, xnew, msgs, pair, hid, score, idx, wts, act, dump, inner, off, list, dk, pairs;
    } b;
};

static id<MTLBuffer> fbuf(Engine& e, size_t n) {
    id<MTLBuffer> b = [e.dev newBufferWithLength:std::max<size_t>(n, 1) * 4 options:MTLResourceStorageModeShared];
    memset(b.contents, 0, b.length);
    return b;
}

static id<MTLBuffer> T(Engine& e, const std::string& n) { return e.W.get(n).buf; }

static Lin lin(Engine& e, const std::string& p) {
    const Tensor& w = e.W.get(p + ".weight");
    Lin l{w.buf, T(e, p + ".scales"), T(e, p + ".biases"), (uint32_t)w.shape[0], (uint32_t)(w.shape[1] * 4)};
    return l;
}

static Expert expert(Engine& e, const std::string& p) {
    Expert x;
    x.w = T(e, p + ".weight");
    if (e.W.has(p + ".weight_scale_2")) {
        x.fmt = 1; x.s = T(e, p + ".scales"); x.b = x.s; x.g = T(e, p + ".weight_scale_2");
    } else {
        x.fmt = 0; x.s = T(e, p + ".scales"); x.b = T(e, p + ".biases"); x.g = x.s;
    }
    return x;
}

static void init(Engine& e, const std::string& dir) {
    if (is_kisi(dir) && !g_kisi) open_kisi(dir);
    NSDictionary* cfg = model_json(dir, "config.json");
    NSDictionary* tc = cfg[@"text_config"];
    e.D = [tc[@"hidden_size"] unsignedIntValue];
    e.V = [tc[@"vocab_size"] unsignedIntValue];
    e.Vu = [tc[@"unpadded_vocab_size"] unsignedIntValue];
    e.L = [tc[@"num_hidden_layers"] unsignedIntValue];
    e.H = [tc[@"num_attention_heads"] unsignedIntValue];
    e.KV = [tc[@"num_key_value_heads"] unsignedIntValue];
    e.HD = [tc[@"head_dim"] unsignedIntValue];
    e.DREL = [tc[@"d_rel"] unsignedIntValue];
    e.EXT = [tc[@"rel_extent"] unsignedIntValue];
    e.WIN = [tc[@"sliding_window_size"] unsignedIntValue];
    e.E = [tc[@"n_routed_experts"] unsignedIntValue];
    e.TOPK = [tc[@"num_experts_per_tok"] unsignedIntValue];
    e.FF = [tc[@"intermediate_size"] unsignedIntValue];
    e.CONV = [tc[@"sconv_kernel_size"] unsignedIntValue];
    e.eps = [tc[@"rms_norm_eps"] floatValue];
    e.clip = [tc[@"qk_l2_clip_threshold"] floatValue];
    e.rel_clip = [tc[@"rel_l2_clip_threshold"] floatValue];
    e.gcap = [tc[@"mlp_gate_softcap"] floatValue];
    e.ucap = [tc[@"mlp_up_softcap"] floatValue];
    e.route_scale = [tc[@"route_scale"] floatValue];
    e.cap = [tc[@"final_logit_softcapping"] floatValue];
    if (tc[@"log_scaling_n_floor"]) e.log_floor = [tc[@"log_scaling_n_floor"] floatValue];
    if (tc[@"log_scaling_alpha"]) e.log_alpha = [tc[@"log_scaling_alpha"] floatValue];
    NSDictionary* lc = tc[@"loop_config"];
    e.core_start = [lc[@"core_start"] unsignedIntValue];
    e.core_end = [lc[@"core_end"] unsignedIntValue];
    e.passes = [lc[@"num_passes"] unsignedIntValue];
    e.rank = [lc[@"gate_rank"] unsignedIntValue];
    if (e.HD != 128 || e.DREL != 16 || e.H % e.KV || e.TOPK > 16 || e.E > 256 || e.rank > 128)
        die("bentuk Inkling di luar yang didukung tahap 1");
    std::set<int> local;
    for (NSNumber* n in tc[@"local_layer_ids"]) local.insert([n intValue]);

    load_weights(e.dev, dir, e.W);
    e.embed = lin(e, "model.embed_tokens");
    e.head = lin(e, "lm_head");
    e.embed_norm = T(e, "model.embed_norm.weight");
    e.final_norm = T(e, "model.norm.weight");
    e.final_query = T(e, "model.final_input.query");
    e.msg_queries = T(e, "model.message_queries");
    for (uint32_t i = 0; i < e.L; ++i) {
        const std::string p = "model.layers." + std::to_string(i) + ".";
        Layer l;
        l.sliding = local.count(i) > 0;
        l.boundary = i % 6 == 0;
        l.core = i >= e.core_start && i < e.core_end;
        if (l.sliding) l.q_in_norm = T(e, p + "input_layernorm.weight");
        else {
            l.q_in_norm = T(e, p + "q_input_layernorm.weight");
            l.k_in_norm = T(e, p + "k_input_layernorm.weight");
            l.v_in_norm = T(e, p + "v_input_layernorm.weight");
        }
        l.post_norm = T(e, p + "post_attention_layernorm.weight");
        l.attn_query = i ? T(e, p + "attention_input.query") : nil;
        l.attn_q = i ? (e.W.get(p + "attention_input.query").shape.size() == 2 ? 3 : 1) : 1;
        l.mlp_query = T(e, p + "mlp_input.query");
        const std::string a = p + "self_attn.";
        l.q = lin(e, a + "q_proj"); l.k = lin(e, a + "k_proj"); l.v = lin(e, a + "v_proj");
        l.r = lin(e, a + "r_proj"); l.o = lin(e, a + "o_proj"); l.gate = lin(e, a + "gate_proj");
        l.sink = T(e, a + "sink_proj.weight");
        l.q_scale = T(e, a + "q_scale"); l.rel_scale = T(e, a + "rel_scale"); l.rel_proj = T(e, a + "rel_proj");
        if (l.sliding) { l.kconv = T(e, a + "k_sconv.conv.weight"); l.vconv = T(e, a + "v_sconv.conv.weight"); }
        else {
            l.kstatic = T(e, a + "k_sconv.static_weight"); l.vstatic = T(e, a + "v_sconv.static_weight");
            l.kdyn = T(e, a + "k_sconv.weight_proj.weight"); l.vdyn = T(e, a + "v_sconv.weight_proj.weight");
        }
        l.attn_conv = T(e, p + "attn_sconv.conv.weight");
        l.mlp_conv = T(e, p + "mlp_sconv.conv.weight");
        l.gate_w = T(e, p + "mlp.gate_weight");
        l.gate_bias = T(e, p + "mlp.e_score_correction_bias");
        l.eg = expert(e, p + "mlp.switch_mlp.gate_proj");
        l.eu = expert(e, p + "mlp.switch_mlp.up_proj");
        l.ed = expert(e, p + "mlp.switch_mlp.down_proj");
        if (l.core) {
            const char* names[4] = {"attn", "k", "v", "mlp"};
            for (int c = 0; c < 4; ++c) {
                const std::string cp = p + "controllers." + names[c] + ".";
                l.ctl[c][0] = T(e, cp + "down_weight");
                l.ctl[c][1] = T(e, cp + "forget_weight");
                l.ctl[c][2] = T(e, cp + "gain_weight");
            }
        }
        e.layers.push_back(l);
    }
    for (uint32_t i = 0; i < e.core_start; ++i) e.visit_layer.push_back(i);
    for (uint32_t p = 0; p < e.passes; ++p)
        for (uint32_t i = e.core_start; i < e.core_end; ++i) e.visit_layer.push_back(i);
    for (uint32_t i = e.core_end; i < e.L; ++i) e.visit_layer.push_back(i);

    const uint32_t KVD = e.KV * e.HD;
    for (int li : e.visit_layer) {
        Visit v;
        v.layer = li;
        // sliding ring holds the window plus one prefill chunk, so a chunk never overwrites keys it still reads
        v.cap = e.layers[li].sliding ? std::min(e.WIN + TMAX, e.max_seq) : e.max_seq;
        v.kc = [e.dev newBufferWithLength:(size_t)v.cap * KVD * 2 options:MTLResourceStorageModePrivate];
        v.vc = [e.dev newBufferWithLength:(size_t)v.cap * KVD * 2 options:MTLResourceStorageModePrivate];
        v.st[0] = fbuf(e, (e.CONV - 1) * KVD);
        v.st[1] = fbuf(e, (e.CONV - 1) * KVD);
        v.st[2] = fbuf(e, (e.CONV - 1) * e.D);
        v.st[3] = fbuf(e, (e.CONV - 1) * e.D);
        e.visits.push_back(v);
    }
    const uint32_t D = e.D;
    e.x = fbuf(e, D); e.xprelude = fbuf(e, D); e.stack = fbuf(e, 8 * D); e.bank = fbuf(e, 8 * D);
    e.mixed = fbuf(e, 3 * D); e.parts = fbuf(e, 3 * D); e.xn = fbuf(e, 3 * D);
    e.qb = fbuf(e, e.H * e.HD); e.kb = fbuf(e, KVD); e.vb = fbuf(e, KVD); e.rb = fbuf(e, e.H * e.DREL);
    e.gb = fbuf(e, e.H * e.HD); e.sinkb = fbuf(e, e.H); e.kk = fbuf(e, KVD); e.vv = fbuf(e, KVD);
    e.dynk = fbuf(e, e.KV * e.CONV); e.dynv = fbuf(e, e.KV * e.CONV);
    e.ao = fbuf(e, e.H * e.HD); e.ag = fbuf(e, e.H * e.HD); e.attn = fbuf(e, D); e.resid = fbuf(e, D);
    e.hidden = fbuf(e, D); e.hidden2 = fbuf(e, D); e.hn = fbuf(e, D); e.mo = fbuf(e, D); e.xnew = fbuf(e, D);
    e.msgs = fbuf(e, 4 * D); e.ctlo = fbuf(e, D);
    e.pair = fbuf(e, 6 * D); e.hid = fbuf(e, 3 * 128); e.score = fbuf(e, 256); e.sw = fbuf(e, 64);
    e.idx = fbuf(e, 16); e.wts = fbuf(e, 16); e.act = fbuf(e, e.TOPK * e.FF);
    e.sc = fbuf(e, (size_t)e.H * e.max_seq); e.logits = fbuf(e, e.V);
    e.apart = fbuf(e, (size_t)e.H * ((e.max_seq + 255) / 256) * 130);
    e.amv = fbuf(e, (e.V + 1023) / 1024); e.ami = fbuf(e, (e.V + 1023) / 1024);
    e.dump = fbuf(e, (size_t)(e.visit_layer.size() + 1) * D);
    // internals of one visit: xq, q, k, v, r (after preparation), attn (o_proj), resid, moe in, moe out, ids, weights
    e.inner_len = (size_t)D + e.H * e.HD + 2 * KVD + e.H * e.DREL + 4 * (size_t)D + 2 * e.TOPK;
    e.inner = fbuf(e, e.inner_len);
    const size_t TD = (size_t)TMAX * D;
    auto& b = e.b;
    b.ids = fbuf(e, TMAX); b.h = fbuf(e, TD); b.x = fbuf(e, TD); b.xpre = fbuf(e, TD);
    b.stack = fbuf(e, 8 * TD); b.bank = fbuf(e, 8 * TD);
    b.mixed = fbuf(e, 3 * TD); b.parts = fbuf(e, 3 * TD); b.xn = fbuf(e, 3 * TD); b.msgs = fbuf(e, 4 * TD);
    b.q = fbuf(e, (size_t)TMAX * e.H * e.HD); b.g = fbuf(e, (size_t)TMAX * e.H * e.HD);
    b.ao = fbuf(e, (size_t)TMAX * e.H * e.HD); b.ag = fbuf(e, (size_t)TMAX * e.H * e.HD);
    b.k = fbuf(e, (size_t)TMAX * KVD); b.v = fbuf(e, (size_t)TMAX * KVD);
    b.kk = fbuf(e, (size_t)TMAX * KVD); b.vv = fbuf(e, (size_t)TMAX * KVD);
    b.r = fbuf(e, (size_t)TMAX * e.H * e.DREL); b.sink = fbuf(e, (size_t)TMAX * e.H);
    b.dynk = fbuf(e, (size_t)TMAX * e.KV * e.CONV); b.dynv = fbuf(e, (size_t)TMAX * e.KV * e.CONV);
    b.attn = fbuf(e, TD); b.resid = fbuf(e, TD); b.hidden = fbuf(e, TD); b.hidden2 = fbuf(e, TD);
    b.hn = fbuf(e, TD); b.mo = fbuf(e, TD); b.xnew = fbuf(e, TD);
    b.pair = fbuf(e, 3 * 2 * TD); b.hid = fbuf(e, (size_t)3 * TMAX * 128);
    b.score = fbuf(e, (size_t)TMAX * 256); b.idx = fbuf(e, (size_t)TMAX * 16); b.wts = fbuf(e, (size_t)TMAX * 16);
    b.act = fbuf(e, (size_t)TMAX * e.TOPK * e.FF);
    b.off = fbuf(e, e.E + 1); b.list = fbuf(e, (size_t)TMAX * e.TOPK + e.E);
    b.dk = fbuf(e, (size_t)TMAX * e.TOPK * D);
    b.pairs = fbuf(e, 2 * (size_t)TMAX);
    // vision tower
    if (e.W.has("vision_tower.pre_layernorm.weight")) {
        NSDictionary* vc = cfg[@"vision_config"];
        if (vc[@"hidden_size"]) e.vD = [vc[@"hidden_size"] unsignedIntValue];
        if (vc[@"num_attention_heads"]) e.vH = [vc[@"num_attention_heads"] unsignedIntValue];
        if (vc[@"adapter_merge_size"]) e.merge = [vc[@"adapter_merge_size"] unsignedIntValue];
        if (vc[@"native_patch_size"]) e.patch = [vc[@"native_patch_size"] unsignedIntValue];
        if (vc[@"posemb_grid_size"]) e.pgrid = [vc[@"posemb_grid_size"] unsignedIntValue];
        if (vc[@"layer_norm_eps"]) e.v_eps = [vc[@"layer_norm_eps"] floatValue];
        if (vc[@"rope_theta"]) e.v_theta = [vc[@"rope_theta"] floatValue];
        if (cfg[@"image_token_id"]) e.img_token = [cfg[@"image_token_id"] unsignedIntValue];
        const uint32_t nl = vc[@"num_hidden_layers"] ? [vc[@"num_hidden_layers"] unsignedIntValue] : 23;
        if (e.vD / e.vH != 64) die("vision: head_dim harus 64");
        e.patch_w = T(e, "vision_tower.embeddings.patch_embedding.weight");
        e.pos_emb = T(e, "vision_tower.embeddings.position_embedding");
        e.cls_e = T(e, "vision_tower.embeddings.class_embedding");
        e.cls_pos = T(e, "vision_tower.embeddings.cls_position_embedding");
        e.pre_w = T(e, "vision_tower.pre_layernorm.weight");
        e.pre_b = T(e, "vision_tower.pre_layernorm.bias");
        e.proj_in = lin(e, "vision_tower.proj_in");
        e.proj_out = lin(e, "vision_tower.proj_out");
        for (uint32_t i = 0; i < nl; ++i) {
            const std::string p = "vision_tower.layers." + std::to_string(i) + ".";
            VLayer v;
            v.ln1w = T(e, p + "layernorm_before.weight"); v.ln1b = T(e, p + "layernorm_before.bias");
            v.ln2w = T(e, p + "layernorm_after.weight"); v.ln2b = T(e, p + "layernorm_after.bias");
            v.lam1 = T(e, p + "lambda_1"); v.lam2 = T(e, p + "lambda_2");
            v.q = lin(e, p + "self_attn.q_proj"); v.qb = T(e, p + "self_attn.q_proj.bias");
            v.k = lin(e, p + "self_attn.k_proj"); v.kb = T(e, p + "self_attn.k_proj.bias");
            v.v = lin(e, p + "self_attn.v_proj"); v.vb = T(e, p + "self_attn.v_proj.bias");
            v.o = lin(e, p + "self_attn.out_proj"); v.ob = T(e, p + "self_attn.out_proj.bias");
            v.fc1 = lin(e, p + "mlp.fc1"); v.fc1b = T(e, p + "mlp.fc1.bias");
            v.fc2 = lin(e, p + "mlp.fc2"); v.fc2b = T(e, p + "mlp.fc2.bias");
            e.vl.push_back(v);
        }
        e.vD = e.vl.empty() ? e.vD : e.vl[0].q.K;
        e.vFF = e.vl.empty() ? e.vFF : e.vl[0].fc1.N;
        e.vision = true;
    }
}

// ------------------------------------------------------------------------------------------------ dispatch helpers
// BIHABA_INK_SKIP=k1,k2: skip the dispatches of these kernels (profiling only; the output is then wrong)
static std::set<std::string> g_skip;
// BIHABA_INK_WAKTU=1: GPU time of every prefill dispatch (one encoder per dispatch with timestamps at its start and
// end; data flow unchanged). Totals per kernel go to stderr as "▸ waktu NAME TICKS".
struct Timing {
    NSMutableArray<id<MTLCounterSampleBuffer>>* sbs = nil;   // several small buffers (size limit per buffer)
    MTLCounterSampleBufferDescriptor* desc = nil;
    uint32_t per = 0;                                          // samples per buffer (even)
    std::vector<std::string> names;
    id<MTLCounterSampleBuffer> buffer(size_t i, Engine& e);
};
static Timing* g_time = nullptr;
struct Enc {
    Engine& e;
    id<MTLComputeCommandEncoder> c;
    bool skip = false;
    id<MTLCommandBuffer> cb = nil;   // set when timing
    void pipe(const char* n) {
        auto it = e.ps.find(n);
        if (it == e.ps.end()) die(std::string("kernel tidak ada: ") + n);
        skip = g_skip.count(n) > 0;
        if (cb && g_time) {
            [c endEncoding];
            MTLComputePassDescriptor* pd = [MTLComputePassDescriptor computePassDescriptor];
            const size_t i = g_time->names.size(), k = i % (g_time->per / 2);
            pd.sampleBufferAttachments[0].sampleBuffer = g_time->buffer(i / (g_time->per / 2), e);
            pd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2 * k;
            pd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2 * k + 1;
            c = [cb computeCommandEncoderWithDescriptor:pd];
            g_time->names.push_back(n);
        }
        [c setComputePipelineState:it->second];
    }
    void buf(id<MTLBuffer> b, int i, size_t off = 0) { [c setBuffer:b offset:off atIndex:i]; }
    template <class P> void bytes(const P& p, int i) { [c setBytes:&p length:sizeof(P) atIndex:i]; }
    void tgs(uint32_t n, uint32_t t) { if (skip) return; [c dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(t, 1, 1)]; }
    void threads(uint32_t n) {
        if (skip) return;
        [c dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(n, 256), 1, 1)];
    }
    void tgs2(uint32_t nx, uint32_t ny, uint32_t t) {
        if (skip) return;
        [c dispatchThreadgroups:MTLSizeMake(nx, ny, 1) threadsPerThreadgroup:MTLSizeMake(t, 1, 1)];
    }
    void rows(id<MTLBuffer> src, size_t so, uint32_t sld, id<MTLBuffer> dst, size_t dof, uint32_t dld, uint32_t n,
              uint32_t r) {
        pipe("copyrows"); buf(src, 0, so * 4); buf(dst, 1, dof * 4); RowsP p{n, sld, dld, r}; bytes(p, 2); threads(n * r);
    }
    void qmm(const Lin& l, id<MTLBuffer> x, size_t xo, id<MTLBuffer> y, bool round, uint32_t T) {
        QmmP p{l.N, l.K, round ? 1u : 0u, 1.0f, T, l.K, l.N};
        // small chunks (T <= g_qt, default 32): qmm8t, N/8 threadgroups (BIHABA_INK_QT=0 or LAMA=qmmt: off)
        if (T <= g_qt && l.K % 128 == 0 && !g_old.count("qmmt")) {
            for (uint32_t t0 = 0; t0 < T; t0 += 32) {
                QmmP pt{l.N, l.K, round ? 1u : 0u, 1.0f, std::min<uint32_t>(32, T - t0), l.K, l.N};
                pipe("qmm8t"); buf(l.w, 0); buf(l.s, 1); buf(l.b, 2); buf(x, 3, (xo + (size_t)t0 * l.K) * 4);
                buf(y, 4, (size_t)t0 * l.N * 4); bytes(pt, 5); tgs((l.N + 7) / 8, 256);
            }
            return;
        }
        // small chunks: 16-row tiles, K split so that enough threadgroups run (BIHABA_INK_QK, default 32; 0 = off)
        if (T <= g_qk && l.K % 32 == 0 && !g_old.count("qmmk")) {
            const uint32_t tiles = ((l.N + 63) / 64) * ((T + 15) / 16), steps = l.K / 32;
            uint32_t S = 1;
            while (S < 16 && tiles * S < 512 && steps % (S * 2) == 0) S *= 2;
            const size_t need = (size_t)S * T * l.N * 4;
            if (!g_qk_part || g_qk_part.length < need)
                g_qk_part = [e.dev newBufferWithLength:std::max<size_t>(need, (size_t)16 * 32 * 4096 * 4)
                                               options:MTLResourceStorageModePrivate];
            QmmKP pk{l.N, l.K, T, l.K, S, l.K / S};
            pipe("qmm8sk"); buf(l.w, 0); buf(l.s, 1); buf(l.b, 2); buf(x, 3, xo * 4); buf(g_qk_part, 4); bytes(pk, 5);
            if (!skip) [c dispatchThreadgroups:MTLSizeMake((l.N + 63) / 64, (T + 15) / 16, S) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            QmmRedP pr{l.N, T, S, l.N, round ? 1u : 0u, 1.0f};
            pipe("qmm_red"); buf(g_qk_part, 0); buf(y, 1); bytes(pr, 2); threads(T * l.N);
            return;
        }
        const bool old = g_old.count("qmm") > 0 || l.K % 32;
        const bool t32 = g_old.count("qmm32") > 0;   // BIHABA_INK_LAMA=qmm32: 32 x 32 tiles (comparison)
        pipe(old ? "qmm8" : (t32 ? "qmm8s" : "qmm8s64")); buf(l.w, 0); buf(l.s, 1); buf(l.b, 2); buf(x, 3, xo * 4);
        buf(y, 4); bytes(p, 5);
        if (old) tgs2((l.N + 7) / 8, (T + 7) / 8, 256);
        else if (t32) tgs2((l.N + 31) / 32, (T + 31) / 32, 128);
        else tgs2((l.N + 63) / 64, (T + 63) / 64, 128);
    }
    void mvb(id<MTLBuffer> w, uint32_t N, uint32_t K, id<MTLBuffer> x, size_t xo, id<MTLBuffer> y, bool round,
             uint32_t T) {
        pipe("mv_bf16b"); buf(w, 0); buf(x, 1, xo * 4); buf(y, 2);
        QmmP p{N, K, round ? 1u : 0u, 1.0f, T, K, N}; bytes(p, 3); tgs2((N + 7) / 8, (T + 7) / 8, 256);
    }
    void residualb(id<MTLBuffer> states, uint32_t R, id<MTLBuffer> query, size_t qo, uint32_t Q, id<MTLBuffer> out,
                   bool normalize, uint32_t T) {
        ResBP p{e.D, R, Q, normalize ? 1u : 0u, T * e.D};
        pipe("ares1b"); buf(states, 0); buf(query, 1, qo * 4); buf(out, 2); bytes(p, 3); tgs(T, 256);
    }
    // n controllers (weights w[c]) per token; x part c at xo[c] (floats), m part c at mo + c*T*D, out part c at c*T*D
    void controllerb(uint32_t n, id<MTLBuffer> x, const size_t* xo, id<MTLBuffer> m, size_t mo,
                     id<MTLBuffer> __strong const* const* w, id<MTLBuffer> out, uint32_t T) {
        CtlBP p{e.D, e.rank, e.eps, (uint32_t)xo[0], (uint32_t)xo[n > 1 ? 1 : 0], (uint32_t)xo[n > 2 ? 2 : 0], T, n};
        auto W = [&](int c, int k) { return w[c < (int)n ? c : 0][k]; };
        pipe("ctl_pairb"); buf(x, 0); buf(m, 1, mo * 4); buf(e.b.pair, 2); bytes(p, 3); tgs2(n, T, 256);
        pipe("ctl_downb"); buf(e.b.pair, 0); buf(W(0, 0), 1); buf(W(1, 0), 2); buf(W(2, 0), 3); buf(e.b.hid, 4);
        bytes(p, 5); tgs2(n * ((e.rank + 1) / 2), T, 256);
        const bool oc = g_old.count("ctl") > 0;   // BIHABA_INK_LAMA=ctl: one SIMD group per output and token
        pipe(oc ? "ctl_outb" : "ctl_outm"); buf(x, 0); buf(m, 1, mo * 4); buf(e.b.hid, 2);
        buf(W(0, 1), 3); buf(W(1, 1), 4); buf(W(2, 1), 5); buf(W(0, 2), 6); buf(W(1, 2), 7); buf(W(2, 2), 8);
        buf(out, 9); bytes(p, 10);
        if (oc) tgs2(n * ((e.D + 7) / 8), T, 256); else tgs2(n * ((e.D + 31) / 32), (T + 31) / 32, 128);
    }
    void sconvb(id<MTLBuffer> st, id<MTLBuffer> w, id<MTLBuffer> x, id<MTLBuffer> res, id<MTLBuffer> out, uint32_t C,
                bool round, uint32_t T) {
        ConvBP p{C, e.CONV, sqrtf(float(e.CONV + 1)), res ? 1u : 0u, round ? 1u : 0u, T};
        if (g_old.count("conv")) {
            pipe("sconvb"); buf(st, 0); buf(w, 1); buf(x, 2); buf(res ? res : x, 3); buf(out, 4); bytes(p, 5); threads(C);
            return;
        }
        pipe("sconvp"); buf(st, 0); buf(w, 1); buf(x, 2); buf(res ? res : x, 3); buf(out, 4); bytes(p, 5); threads(C * T);
        convstate(st, x, C, T);
    }
    void convstate(id<MTLBuffer> st, id<MTLBuffer> x, uint32_t C, uint32_t T) {
        ConvBP p{C, e.CONV, 1.0f, 0u, 0u, T};
        pipe("conv_state"); buf(st, 0); buf(x, 1); bytes(p, 2); threads(C);
    }
    void copy(id<MTLBuffer> src, size_t so, id<MTLBuffer> dst, size_t dof, uint32_t n) {
        pipe("copyv"); buf(src, 0, so * 4); buf(dst, 1, dof * 4); bytes(n, 2); threads(n);
    }
    void qmv(const Lin& l, id<MTLBuffer> x, size_t xo, id<MTLBuffer> y, size_t yo, bool round) {
        pipe("qmv8"); buf(l.w, 0); buf(l.s, 1); buf(l.b, 2); buf(x, 3, xo * 4); buf(y, 4, yo * 4);
        QmvP p{l.N, l.K, round ? 1u : 0u, 1.0f}; bytes(p, 5); tgs((l.N + 7) / 8, 256);
    }
    void mv(id<MTLBuffer> w, uint32_t N, uint32_t K, id<MTLBuffer> x, size_t xo, id<MTLBuffer> y, bool round) {
        pipe("mv_bf16"); buf(w, 0); buf(x, 1, xo * 4); buf(y, 2);
        QmvP p{N, K, round ? 1u : 0u, 1.0f}; bytes(p, 3); tgs((N + 7) / 8, 256);
    }
    void norm(id<MTLBuffer> x, size_t xo, id<MTLBuffer> w, id<MTLBuffer> y, size_t yo, uint32_t rows, bool round,
              float eps) {
        pipe("rmsnorm"); buf(x, 0, xo * 4); buf(w ? w : x, 1); buf(y, 2, yo * 4);
        NormP p{e.D, eps, w ? 1u : 0u, round ? 1u : 0u}; bytes(p, 3); tgs(rows, 256);
    }
    void residual(id<MTLBuffer> states, uint32_t R, id<MTLBuffer> query, size_t qo, uint32_t Q, id<MTLBuffer> out,
                  bool normalize) {
        ResP p{e.D, R, Q, normalize ? 1u : 0u};
        // ares2 (1024 threads) unless BIHABA_INK_LAMA=ares1 (one 256-thread group) or =ares (first version)
        const bool a2 = !g_old.count("ares") && !g_old.count("ares1");
        pipe(g_old.count("ares") ? "attn_residual" : (a2 ? "ares2" : "ares1")); buf(states, 0); buf(query, 1, qo * 4);
        buf(out, 2); bytes(p, 3); tgs(1, a2 ? 1024 : 256);
    }
    void controller(id<MTLBuffer> x, size_t xo, id<MTLBuffer> m, size_t mo, id<MTLBuffer> __strong const* w, id<MTLBuffer> out,
                    size_t oo) {
        CtlP p{e.D, e.rank, e.eps};
        pipe("ctl_pair"); buf(x, 0, xo * 4); buf(m, 1, mo * 4); buf(e.pair, 2); bytes(p, 3); tgs(1, 256);
        pipe("ctl_down4"); buf(e.pair, 0); buf(w[0], 1); buf(e.hid, 2); bytes(p, 3); tgs((e.rank + 1) / 2, 256);
        pipe("ctl_out_sg"); buf(x, 0, xo * 4); buf(m, 1, mo * 4); buf(e.hid, 2); buf(w[1], 3); buf(w[2], 4);
        buf(out, 5, oo * 4); bytes(p, 6); tgs((e.D + 7) / 8, 256);
    }
    // attn, k, v controllers at once: x rows at xo[c] (floats) of x, messages rows 0..2 of m, out rows 0..2
    void controller3(id<MTLBuffer> x, const size_t* xo, id<MTLBuffer> m, Layer& l, id<MTLBuffer> out) {
        Ctl3P p{e.D, e.rank, e.eps, (uint32_t)xo[0], (uint32_t)xo[1], (uint32_t)xo[2]};
        pipe("ctl_pair3"); buf(x, 0); buf(m, 1); buf(e.pair, 2); bytes(p, 3); tgs(3, 256);
        pipe("ctl_down3"); buf(e.pair, 0); buf(l.ctl[0][0], 1); buf(l.ctl[1][0], 2); buf(l.ctl[2][0], 3); buf(e.hid, 4);
        bytes(p, 5); tgs(3 * ((e.rank + 1) / 2), 256);
        pipe("ctl_out3"); buf(x, 0); buf(m, 1); buf(e.hid, 2);
        buf(l.ctl[0][1], 3); buf(l.ctl[1][1], 4); buf(l.ctl[2][1], 5); buf(l.ctl[0][2], 6); buf(l.ctl[1][2], 7);
        buf(l.ctl[2][2], 8); buf(out, 9); bytes(p, 10); tgs(3 * ((e.D + 7) / 8), 256);
    }
    void sconv(id<MTLBuffer> st, id<MTLBuffer> w, id<MTLBuffer> x, id<MTLBuffer> res, id<MTLBuffer> out, uint32_t C,
               bool round) {
        pipe("sconv"); buf(st, 0); buf(w, 1); buf(x, 2); buf(res ? res : x, 3); buf(out, 4);
        ConvP p{C, e.CONV, sqrtf(float(e.CONV + 1)), res ? 1u : 0u, round ? 1u : 0u}; bytes(p, 5); threads(C);
    }
};

// One token through the model at position pos. Returns nothing; argmax partials in amv/ami, dump rows if asked.
// decode MoE (after routing: e.hn, e.idx, e.wts) -> e.mo. g_moed 4: two rows per SIMD group (moe_gate_up4 /
// moe_down3); 3: one row (moe_gate_up3 / moe_down2). BIHABA_INK_MOED selects; --uji-moe compares both.
static int g_moed = 3;
static void moe_decode(Engine& e, Enc& E, Layer& l) {
    const uint32_t D = e.D;
    MoeP mp{e.FF, D, e.TOPK, l.eg.fmt, e.gcap, e.ucap};
    const bool v4 = g_moed == 4 && e.FF % 2 == 0 && D % 2 == 0 && !g_old.count("moe");
    E.pipe(g_old.count("moe") ? "moe_gate_up" : (v4 ? "moe_gate_up4" : "moe_gate_up3"));
    E.buf(l.eg.w, 0); E.buf(l.eg.s, 1); E.buf(l.eg.s, 2); E.buf(l.eg.b, 3); E.buf(l.eg.g, 4);
    E.buf(l.eu.w, 5); E.buf(l.eu.s, 6); E.buf(l.eu.s, 7); E.buf(l.eu.b, 8); E.buf(l.eu.g, 9);
    E.buf(e.hn, 10); E.buf(e.idx, 11); E.buf(e.act, 12); E.bytes(mp, 13);
    E.tgs(((v4 ? e.FF / 2 : e.FF) * e.TOPK + 7) / 8, 256);
    MoeP dp{D, e.FF, e.TOPK, l.ed.fmt, e.gcap, e.ucap};
    E.pipe(g_old.count("moe") ? "moe_down" : (v4 ? "moe_down3" : "moe_down2"));
    E.buf(l.ed.w, 0); E.buf(l.ed.s, 1); E.buf(l.ed.s, 2); E.buf(l.ed.b, 3); E.buf(l.ed.g, 4);
    E.buf(e.act, 5); E.buf(e.idx, 6); E.buf(e.wts, 7); E.buf(e.mo, 8); E.bytes(dp, 9);
    E.tgs(((v4 ? D / 2 : D) + 7) / 8, 256);
}

static void report_timing(const char* tag);   // defined after forward()
static bool g_time_dec = false;   // BIHABA_INK_WAKTU=dec: GPU time per kernel of every decode step ("▸ waktud NAME TICKS")
static void forward(Engine& e, int token, uint32_t pos, bool dump) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [e.q commandBuffer];
        Enc E{e, [cb computeCommandEncoder]};
        if (g_time && g_time_dec) { E.cb = cb; g_time->names.clear(); }
        const uint32_t D = e.D, KVD = e.KV * e.HD;
        // embedding and its norm
        E.pipe("embed8"); E.buf(e.embed.w, 0); E.buf(e.embed.s, 1); E.buf(e.embed.b, 2); E.buf(e.hidden, 3);
        EmbP ep{D, (uint32_t)token}; E.bytes(ep, 4); E.threads(D);
        E.norm(e.hidden, 0, e.embed_norm, e.x, 0, 1, true, e.eps);
        uint32_t nb = 0, prelude_nb = 0, nbank = 0;
        bool have_bank = false;
        for (size_t vi = 0; vi < e.visits.size(); ++vi) {
            Visit& v = e.visits[vi];
            const int li = v.layer;
            Layer& l = e.layers[li];
            if ((uint32_t)li == e.core_start) {
                if (vi == (size_t)li) { E.copy(e.x, 0, e.xprelude, 0, D); prelude_nb = nb; }
                else {
                    // bank = rmsnorm(blocks after the prelude partial, then x)
                    nbank = 0;
                    for (uint32_t r = prelude_nb + 1; r < nb; ++r) E.copy(e.stack, r * D, e.bank, (nbank++) * D, D);
                    E.copy(e.x, 0, e.bank, (nbank++) * D, D);
                    E.norm(e.bank, 0, nil, e.bank, 0, nbank, false, 1e-6f);
                    E.copy(e.xprelude, 0, e.x, 0, D);
                    nb = prelude_nb;
                    have_bank = true;
                }
            }
            if (dump) E.copy(e.x, 0, e.dump, vi * D, D);
            const bool msg = have_bank && (uint32_t)li < e.core_end;
            if (msg) E.residual(e.bank, nbank, e.msg_queries, (size_t)(li - e.core_start) * 4 * D, 4, e.msgs, false);
            // attention inputs
            uint32_t Q = 1;
            if (li == 0) E.copy(e.x, 0, e.mixed, 0, D);
            else {
                E.copy(e.x, 0, e.stack, nb * D, D);
                E.residual(e.stack, nb + 1, l.attn_query, 0, l.attn_q, e.mixed, true);
                Q = l.attn_q;
            }
            size_t src[3];
            for (int j = 0; j < 3; ++j) src[j] = (size_t)std::min<int>(j, Q - 1) * D;
            id<MTLBuffer> pb = e.mixed;
            const bool three = msg || !l.sliding;
            if (msg) {
                if (g_old.count("ctl"))
                    for (int j = 0; j < 3; ++j) E.controller(e.mixed, src[j], e.msgs, (size_t)j * D, l.ctl[j], e.parts, (size_t)j * D);
                else
                    E.controller3(e.mixed, src, e.msgs, l, e.parts);
                pb = e.parts;
                for (int j = 0; j < 3; ++j) src[j] = (size_t)j * D;
            }
            if (!three) E.norm(pb, src[0], l.q_in_norm, e.xn, 0, 1, true, e.eps);
            else {
                id<MTLBuffer> nw[3] = {l.q_in_norm, l.sliding ? l.q_in_norm : l.k_in_norm, l.sliding ? l.q_in_norm : l.v_in_norm};
                for (int j = 0; j < 3; ++j) E.norm(pb, src[j], nw[j], e.xn, (size_t)j * D, 1, true, e.eps);
            }
            const size_t xq = 0, xk = three ? D : 0, xv = three ? 2 * D : 0;
            E.qmv(l.q, e.xn, xq, e.qb, 0, true);
            E.qmv(l.k, e.xn, xk, e.kb, 0, true);
            E.qmv(l.v, e.xn, xv, e.vb, 0, true);
            E.qmv(l.r, e.xn, xq, e.rb, 0, true);
            E.qmv(l.gate, e.xn, xq, e.gb, 0, true);
            E.mv(l.sink, e.H, D, e.xn, xq, e.sinkb, true);
            if (l.sliding) {
                E.sconv(v.st[0], l.kconv, e.kb, nil, e.kk, KVD, true);
                E.sconv(v.st[1], l.vconv, e.vb, nil, e.vv, KVD, true);
            } else {
                E.mv(l.kdyn, e.KV * e.CONV, D, e.xn, xk, e.dynk, true);
                E.mv(l.vdyn, e.KV * e.CONV, D, e.xn, xv, e.dynv, true);
                DConvP dp{KVD, e.CONV, e.HD, sqrtf(float(2 * e.CONV + 1))};
                E.pipe("dconv"); E.buf(v.st[0], 0); E.buf(l.kstatic, 1); E.buf(e.dynk, 2); E.buf(e.kb, 3); E.buf(e.kk, 4);
                E.bytes(dp, 5); E.threads(KVD);
                E.pipe("dconv"); E.buf(v.st[1], 0); E.buf(l.vstatic, 1); E.buf(e.dynv, 2); E.buf(e.vb, 3); E.buf(e.vv, 4);
                E.bytes(dp, 5); E.threads(KVD);
            }
            float tau = 1.0f;
            if (!l.sliding) tau = 1.0f + e.log_alpha * logf(std::max(float(pos + 1) / e.log_floor, 1.0f));
            const size_t slot = (size_t)(pos % v.cap) * KVD * 2;
            PrepP pp{e.H, e.KV, e.clip, e.rel_clip, e.eps, tau};
            E.pipe("prep_heads"); E.buf(e.qb, 0); E.buf(e.kk, 1); E.buf(e.vv, 2); E.buf(e.rb, 3); E.buf(l.q_scale, 4);
            E.buf(l.rel_scale, 5); E.buf(v.kc, 6, slot); E.buf(v.vc, 7, slot); E.bytes(pp, 8);
            E.tgs(e.H + 2 * e.KV + e.H, 32);
            const uint32_t start = l.sliding ? (pos + 1 > e.WIN ? pos + 1 - e.WIN : 0) : 0;
            AttP ap{e.H, e.KV, pos, start, v.cap, l.sliding ? e.WIN : e.EXT, 1.0f / sqrtf(float(e.HD))};
            if (g_old.count("attend")) {   // BIHABA_INK_LAMA=attend: one threadgroup per head (comparison)
                E.pipe("attend"); E.buf(e.qb, 0); E.buf(e.rb, 1); E.buf(v.kc, 2); E.buf(v.vc, 3); E.buf(l.rel_proj, 4);
                E.buf(e.sinkb, 5); E.buf(e.sc, 6); E.buf(e.ao, 7); E.bytes(ap, 8); E.tgs(e.H, 256);
            } else {   // keys split in parts of 256 over (head, part) threadgroups, then merged with the sink
                const uint32_t parts = (pos - start + 1 + 255) / 256;
                E.pipe("attend_part"); E.buf(e.qb, 0); E.buf(e.rb, 1); E.buf(v.kc, 2); E.buf(v.vc, 3); E.buf(l.rel_proj, 4);
                E.buf(e.apart, 5); E.bytes(ap, 6); E.tgs2(e.H, parts, 256);
                E.pipe("attend_comb"); E.buf(e.apart, 0); E.buf(e.sinkb, 1); E.buf(e.ao, 2); E.bytes(ap, 3); E.tgs(e.H, 128);
            }
            uint32_t n = e.H * e.HD;
            E.pipe("gate_mul"); E.buf(e.ao, 0); E.buf(e.gb, 1); E.buf(e.ag, 2); E.bytes(n, 3); E.threads(n);
            E.qmv(l.o, e.ag, 0, e.attn, 0, true);
            E.sconv(v.st[2], l.attn_conv, e.attn, l.boundary ? nil : e.x, e.resid, D, false);
            if (l.boundary) { E.copy(e.x, 0, e.stack, nb * D, D); ++nb; }
            E.copy(e.resid, 0, e.stack, nb * D, D);
            E.residual(e.stack, nb + 1, l.mlp_query, 0, 1, e.hidden, true);
            id<MTLBuffer> hb = e.hidden;
            if (msg) { E.controller(e.hidden, 0, e.msgs, 3 * D, l.ctl[3], e.hidden2, 0); hb = e.hidden2; }
            E.norm(hb, 0, l.post_norm, e.hn, 0, 1, true, e.eps);
            RouteP rp{e.E, D, e.TOPK, e.route_scale};
            E.pipe("route_scores"); E.buf(e.hn, 0); E.buf(l.gate_w, 1); E.buf(e.score, 2); E.bytes(rp, 3);
            E.tgs((e.E + 7) / 8, 256);
            E.pipe("route_topk"); E.buf(e.score, 0); E.buf(l.gate_bias, 1); E.buf(e.idx, 2); E.buf(e.wts, 3);
            E.bytes(rp, 4); E.tgs(1, 256);
            moe_decode(e, E, l);
            E.sconv(v.st[3], l.mlp_conv, e.mo, e.resid, e.xnew, D, true);
            if (dump && (int)vi == e.dump_visit) {
                size_t o = 0;
                E.copy(e.xn, xq, e.inner, o, D); o += D;
                E.copy(e.qb, 0, e.inner, o, e.H * e.HD); o += e.H * e.HD;
                uint32_t nk = KVD;
                E.pipe("cvt_bf16"); E.buf(v.kc, 0, slot); E.buf(e.inner, 1, o * 4); E.bytes(nk, 2); E.threads(nk); o += KVD;
                E.pipe("cvt_bf16"); E.buf(v.vc, 0, slot); E.buf(e.inner, 1, o * 4); E.bytes(nk, 2); E.threads(nk); o += KVD;
                E.copy(e.rb, 0, e.inner, o, e.H * e.DREL); o += e.H * e.DREL;
                E.copy(e.attn, 0, e.inner, o, D); o += D;
                E.copy(e.resid, 0, e.inner, o, D); o += D;
                E.copy(e.hn, 0, e.inner, o, D); o += D;
                E.copy(e.mo, 0, e.inner, o, D); o += D;
                uint32_t nt = e.TOPK;
                E.pipe("cvt_int"); E.buf(e.idx, 0); E.buf(e.inner, 1, o * 4); E.bytes(nt, 2); E.threads(nt); o += e.TOPK;
                E.copy(e.wts, 0, e.inner, o, e.TOPK);
            }
            E.copy(e.xnew, 0, e.x, 0, D);
        }
        // final
        E.copy(e.x, 0, e.stack, nb * D, D);
        E.residual(e.stack, nb + 1, e.final_query, 0, 1, e.hidden, true);
        E.norm(e.hidden, 0, e.final_norm, e.hn, 0, 1, true, e.eps);
        if (dump) E.copy(e.hn, 0, e.dump, e.visits.size() * D, D);
        E.qmv(e.head, e.hn, 0, e.logits, 0, false);
        uint32_t Vu = e.Vu; float cap = e.cap;
        E.pipe("softcap_argmax1"); E.buf(e.logits, 0); E.buf(e.amv, 1); E.buf(e.ami, 2); E.bytes(Vu, 3); E.bytes(cap, 4);
        E.tgs((Vu + 1023) / 1024, 256);
        [E.c endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) die(std::string("GPU: ") + [[cb.error description] UTF8String]);
        if (g_time && g_time_dec) report_timing("waktud");
    }
}

static void report_timing(const char* tag) {
    if (g_time && !g_time->names.empty()) {
        const size_t n = g_time->names.size(), half = g_time->per / 2;
        std::map<std::string, double> tot;
        for (size_t bi = 0; bi * half < n; ++bi) {
            const size_t cnt = std::min(half, n - bi * half);
            NSData* d = [g_time->sbs[bi] resolveCounterRange:NSMakeRange(0, 2 * cnt)];
            if (!d) continue;
            const MTLCounterResultTimestamp* r = (const MTLCounterResultTimestamp*)d.bytes;
            for (size_t k = 0; k < cnt; ++k)
                if (r[2 * k + 1].timestamp > r[2 * k].timestamp && r[2 * k].timestamp != MTLCounterErrorValue)
                    tot[g_time->names[bi * half + k]] += double(r[2 * k + 1].timestamp - r[2 * k].timestamp);
        }
        for (auto& kv : tot) fprintf(stderr, "▸ %s %s %.0f\n", tag, kv.first.c_str(), kv.second);
        fprintf(stderr, "▸ %s-dispatch %zu\n", tag, n);
    }
}

// A chunk of T prompt tokens (T <= TMAX) at positions pos0.., layer by layer: the same operations as forward() for
// each token, with the weights of the dense products read once per 8 tokens and one command buffer per chunk.
// Leaves the argmax of the last token in amv/ami. dump: visit states into b.dump [T][visits+1][D], internals of
// e.dump_visit into b.inner [T][inner_len].
// prefill MoE (after routing: b.hn, b.idx, b.wts) -> b.mo; also used by --uji-moe
static void moe_prefill(Engine& e, Enc& E, Layer& l, uint32_t T) {
    auto& b = e.b;
    const uint32_t D = e.D;
    MoeP mp{e.FF, D, e.TOPK, l.eg.fmt, e.gcap, e.ucap};
    MoeP dp{D, e.FF, e.TOPK, l.ed.fmt, e.gcap, e.ucap};
    if (g_old.count("moeb")) {
        E.pipe("moe_gate_upb");
        E.buf(l.eg.w, 0); E.buf(l.eg.s, 1); E.buf(l.eg.s, 2); E.buf(l.eg.b, 3); E.buf(l.eg.g, 4);
        E.buf(l.eu.w, 5); E.buf(l.eu.s, 6); E.buf(l.eu.s, 7); E.buf(l.eu.b, 8); E.buf(l.eu.g, 9);
        E.buf(b.hn, 10); E.buf(b.idx, 11); E.buf(b.act, 12); E.bytes(mp, 13);
        E.tgs2((e.FF * e.TOPK + 7) / 8, T, 256);
        E.pipe("moe_downb");
        E.buf(l.ed.w, 0); E.buf(l.ed.s, 1); E.buf(l.ed.s, 2); E.buf(l.ed.b, 3); E.buf(l.ed.g, 4);
        E.buf(b.act, 5); E.buf(b.idx, 6); E.buf(b.wts, 7); E.buf(b.mo, 8); E.bytes(dp, 9);
        E.tgs2((D + 7) / 8, T, 256);
    } else {   // grouped by expert
        GrpP gp{e.E, T, e.TOPK};
        // per expert: <= cut assignments -> scalar kernels (no idle matrix rows), more -> simdgroup matrices.
        // BIHABA_INK_LAMA=moeg: scalar only (cut 0 = all); moes: matrix only.
        const bool og = g_old.count("moeg") > 0, os = g_old.count("moes") > 0;
        const uint32_t cut = og ? 0u : (os ? 0u : g_cut);
        mp.cut = cut; dp.cut = cut;
        E.pipe("moe_group2"); E.buf(b.idx, 0); E.buf(b.off, 1); E.buf(b.list, 2); E.bytes(gp, 3); E.tgs(1, 1024);
        if (!os) {
            E.pipe("moe_gate_upg");
            E.buf(l.eg.w, 0); E.buf(l.eg.s, 1); E.buf(l.eg.s, 2); E.buf(l.eg.b, 3); E.buf(l.eg.g, 4);
            E.buf(l.eu.w, 5); E.buf(l.eu.s, 6); E.buf(l.eu.s, 7); E.buf(l.eu.b, 8); E.buf(l.eu.g, 9);
            E.buf(b.hn, 10); E.buf(b.off, 11); E.buf(b.list, 12); E.buf(b.act, 13); E.bytes(mp, 14);
            E.tgs2((e.FF + 7) / 8, e.E, 256);
        }
        const bool m32 = g_old.count("moe32") > 0;   // BIHABA_INK_LAMA=moe32: 32 x 32 expert tiles
        // gate/up variant (512 tokens: 32x32 1185 ms, 32x64 K32 1527 ms, 32x64 K16 1106 ms): default 64b;
        // BIHABA_INK_MOE=32 or 64 for the others
        const char* mv = getenv("BIHABA_INK_MOE");
        const std::string gv = mv && *mv ? mv : "64b";
        const char* gk = gv == "64" ? "moe_gate_ups64" : (gv == "32" ? "moe_gate_ups" : "moe_gate_ups64b");
        const bool g64 = gv != "32";
        if (!og) {
            E.pipe(gk);
            E.buf(l.eg.w, 0); E.buf(l.eg.s, 1); E.buf(l.eg.s, 2); E.buf(l.eg.b, 3); E.buf(l.eg.g, 4);
            E.buf(l.eu.w, 5); E.buf(l.eu.s, 6); E.buf(l.eu.s, 7); E.buf(l.eu.b, 8); E.buf(l.eu.g, 9);
            E.buf(b.hn, 10); E.buf(b.off, 11); E.buf(b.list, 12); E.buf(b.act, 13); E.bytes(mp, 14);
            if (g64) E.tgs2((e.FF + 63) / 64, e.E, 128); else E.tgs2((e.FF + 31) / 32, e.E, 128);
        }
        if (!os) {
            E.pipe("moe_downg");
            E.buf(l.ed.w, 0); E.buf(l.ed.s, 1); E.buf(l.ed.s, 2); E.buf(l.ed.b, 3); E.buf(l.ed.g, 4);
            E.buf(b.act, 5); E.buf(b.off, 6); E.buf(b.list, 7); E.buf(b.wts, 8); E.buf(b.dk, 9); E.bytes(dp, 10);
            E.tgs2((D + 7) / 8, e.E, 256);
        }
        if (!og) {
            E.pipe(m32 ? "moe_downs" : "moe_downs64");
            E.buf(l.ed.w, 0); E.buf(l.ed.s, 1); E.buf(l.ed.s, 2); E.buf(l.ed.b, 3); E.buf(l.ed.g, 4);
            E.buf(b.act, 5); E.buf(b.off, 6); E.buf(b.list, 7); E.buf(b.wts, 8); E.buf(b.dk, 9); E.bytes(dp, 10);
            if (m32) E.tgs2((D + 31) / 32, e.E, 128); else E.tgs2((D + 63) / 64, e.E, 128);
        }
        SumKP sp{D, e.TOPK, T};
        E.pipe("moe_sumk"); E.buf(b.dk, 0); E.buf(b.mo, 1); E.bytes(sp, 2); E.threads(T * D);
    }
}

static void prefill(Engine& e, const int* ids, uint32_t T, uint32_t pos0, bool dump) {
    @autoreleasepool {
        auto& b = e.b;
        memcpy(b.ids.contents, ids, T * sizeof(int));
        id<MTLCommandBuffer> cb = [e.q commandBuffer];
        Enc E{e, [cb computeCommandEncoder]};
        if (g_time) { E.cb = cb; g_time->names.clear(); }
        const uint32_t D = e.D, KVD = e.KV * e.HD, TD = T * D, NV1 = (uint32_t)e.visits.size() + 1;
        E.pipe("embed8b"); E.buf(e.embed.w, 0); E.buf(e.embed.s, 1); E.buf(e.embed.b, 2); E.buf(b.ids, 3);
        E.buf(b.h, 4); EmbBP ep{D, T}; E.bytes(ep, 5); E.threads(TD);
        E.norm(b.h, 0, e.embed_norm, b.x, 0, T, true, e.eps);
        if (e.feat && !e.fidx.empty()) {   // image tokens take the vision features (after embed_norm, as mlx-vlm)
            int32_t* pr = (int32_t*)b.pairs.contents;
            uint32_t m = 0;
            for (uint32_t t = 0; t < T; ++t)
                if (e.fidx[pos0 + t] >= 0) { pr[2 * m] = (int32_t)t; pr[2 * m + 1] = e.fidx[pos0 + t]; ++m; }
            if (m) {
                ScatP sp{D, m};
                E.pipe("scatter_rows"); E.buf(e.feat, 0); E.buf(b.x, 1); E.buf(b.pairs, 2); E.bytes(sp, 3); E.threads(m * D);
            }
        }
        uint32_t nb = 0, prelude_nb = 0, nbank = 0;
        bool have_bank = false;
        for (size_t vi = 0; vi < e.visits.size(); ++vi) {
            Visit& v = e.visits[vi];
            const int li = v.layer;
            Layer& l = e.layers[li];
            if ((uint32_t)li == e.core_start) {
                if (vi == (size_t)li) { E.copy(b.x, 0, b.xpre, 0, TD); prelude_nb = nb; }
                else {
                    nbank = 0;
                    for (uint32_t r = prelude_nb + 1; r < nb; ++r) E.copy(b.stack, (size_t)r * TD, b.bank, (size_t)(nbank++) * TD, TD);
                    E.copy(b.x, 0, b.bank, (size_t)(nbank++) * TD, TD);
                    E.norm(b.bank, 0, nil, b.bank, 0, nbank * T, false, 1e-6f);
                    E.copy(b.xpre, 0, b.x, 0, TD);
                    nb = prelude_nb;
                    have_bank = true;
                }
            }
            if (dump) E.rows(b.x, 0, D, b.dump, vi * D, NV1 * D, D, T);
            const bool msg = have_bank && (uint32_t)li < e.core_end;
            if (msg) E.residualb(b.bank, nbank, e.msg_queries, (size_t)(li - e.core_start) * 4 * D, 4, b.msgs, false, T);
            uint32_t Q = 1;
            if (li == 0) E.copy(b.x, 0, b.mixed, 0, TD);
            else {
                E.copy(b.x, 0, b.stack, (size_t)nb * TD, TD);
                E.residualb(b.stack, nb + 1, l.attn_query, 0, l.attn_q, b.mixed, true, T);
                Q = l.attn_q;
            }
            size_t src[3];
            for (int j = 0; j < 3; ++j) src[j] = (size_t)std::min<int>(j, Q - 1) * TD;
            id<MTLBuffer> pb = b.mixed;
            const bool three = msg || !l.sliding;
            if (msg) {
                id<MTLBuffer> __strong const* w3[3] = {l.ctl[0], l.ctl[1], l.ctl[2]};
                E.controllerb(3, b.mixed, src, b.msgs, 0, w3, b.parts, T);
                pb = b.parts;
                for (int j = 0; j < 3; ++j) src[j] = (size_t)j * TD;
            }
            if (!three) E.norm(pb, src[0], l.q_in_norm, b.xn, 0, T, true, e.eps);
            else {
                id<MTLBuffer> nw[3] = {l.q_in_norm, l.sliding ? l.q_in_norm : l.k_in_norm, l.sliding ? l.q_in_norm : l.v_in_norm};
                for (int j = 0; j < 3; ++j) E.norm(pb, src[j], nw[j], b.xn, (size_t)j * TD, T, true, e.eps);
            }
            const size_t xq = 0, xk = three ? TD : 0, xv = three ? 2 * (size_t)TD : 0;
            E.qmm(l.q, b.xn, xq, b.q, true, T);
            E.qmm(l.k, b.xn, xk, b.k, true, T);
            E.qmm(l.v, b.xn, xv, b.v, true, T);
            E.qmm(l.r, b.xn, xq, b.r, true, T);
            E.qmm(l.gate, b.xn, xq, b.g, true, T);
            E.mvb(l.sink, e.H, D, b.xn, xq, b.sink, true, T);
            if (l.sliding) {
                E.sconvb(v.st[0], l.kconv, b.k, nil, b.kk, KVD, true, T);
                E.sconvb(v.st[1], l.vconv, b.v, nil, b.vv, KVD, true, T);
            } else {
                E.mvb(l.kdyn, e.KV * e.CONV, D, b.xn, xk, b.dynk, true, T);
                E.mvb(l.vdyn, e.KV * e.CONV, D, b.xn, xv, b.dynv, true, T);
                DConvBP dp{KVD, e.CONV, e.HD, sqrtf(float(2 * e.CONV + 1)), T, e.KV * e.CONV};
                const bool oc = g_old.count("conv") > 0;
                const uint32_t nth = oc ? KVD : KVD * T;
                E.pipe(oc ? "dconvb" : "dconvp"); E.buf(v.st[0], 0); E.buf(l.kstatic, 1); E.buf(b.dynk, 2); E.buf(b.k, 3);
                E.buf(b.kk, 4); E.bytes(dp, 5); E.threads(nth);
                E.pipe(oc ? "dconvb" : "dconvp"); E.buf(v.st[1], 0); E.buf(l.vstatic, 1); E.buf(b.dynv, 2); E.buf(b.v, 3);
                E.buf(b.vv, 4); E.bytes(dp, 5); E.threads(nth);
                if (!oc) { E.convstate(v.st[0], b.k, KVD, T); E.convstate(v.st[1], b.v, KVD, T); }
            }
            PrepBP pp{e.H, e.KV, e.clip, e.rel_clip, e.eps, l.sliding ? 0u : 1u, e.log_alpha, e.log_floor, pos0, v.cap};
            E.pipe("prep_headsb"); E.buf(b.q, 0); E.buf(b.kk, 1); E.buf(b.vv, 2); E.buf(b.r, 3); E.buf(l.q_scale, 4);
            E.buf(l.rel_scale, 5); E.buf(v.kc, 6); E.buf(v.vc, 7); E.bytes(pp, 8);
            E.tgs2(e.H + 2 * e.KV + e.H, T, 32);
            AttBP ap{e.H, e.KV, pos0, v.cap, l.sliding ? e.WIN : e.EXT, 1.0f / sqrtf(float(e.HD)), l.sliding ? 1u : 0u, e.WIN};
            if (g_old.count("attendb")) {   // BIHABA_INK_LAMA=attendb: scalar per (head, token)
                E.pipe("attendb"); E.buf(b.q, 0); E.buf(b.r, 1); E.buf(v.kc, 2); E.buf(v.vc, 3); E.buf(l.rel_proj, 4);
                E.buf(b.sink, 5); E.buf(b.ao, 6); E.bytes(ap, 7); E.tgs2(e.H, T, 256);
            } else {
                E.pipe("attendm"); E.buf(b.q, 0); E.buf(b.r, 1); E.buf(v.kc, 2); E.buf(v.vc, 3); E.buf(l.rel_proj, 4);
                E.buf(b.sink, 5); E.buf(b.ao, 6); E.bytes(ap, 7); E.bytes(T, 8); E.tgs2((T + 31) / 32, e.H, 128);
            }
            uint32_t n = T * e.H * e.HD;
            E.pipe("gate_mul"); E.buf(b.ao, 0); E.buf(b.g, 1); E.buf(b.ag, 2); E.bytes(n, 3); E.threads(n);
            E.qmm(l.o, b.ag, 0, b.attn, true, T);
            E.sconvb(v.st[2], l.attn_conv, b.attn, l.boundary ? nil : b.x, b.resid, D, false, T);
            if (l.boundary) { E.copy(b.x, 0, b.stack, (size_t)nb * TD, TD); ++nb; }
            E.copy(b.resid, 0, b.stack, (size_t)nb * TD, TD);
            E.residualb(b.stack, nb + 1, l.mlp_query, 0, 1, b.hidden, true, T);
            id<MTLBuffer> hb = b.hidden;
            if (msg) {
                const size_t xo1[1] = {0};
                id<MTLBuffer> __strong const* w1[1] = {l.ctl[3]};
                E.controllerb(1, b.hidden, xo1, b.msgs, 3 * (size_t)TD, w1, b.hidden2, T);
                hb = b.hidden2;
            }
            E.norm(hb, 0, l.post_norm, b.hn, 0, T, true, e.eps);
            RouteBP rp{e.E, D, e.TOPK, e.route_scale, T};
            E.pipe("route_scoresb"); E.buf(b.hn, 0); E.buf(l.gate_w, 1); E.buf(b.score, 2); E.bytes(rp, 3);
            E.tgs2((e.E + 7) / 8, (T + 7) / 8, 256);
            E.pipe("route_topkb"); E.buf(b.score, 0); E.buf(l.gate_bias, 1); E.buf(b.idx, 2); E.buf(b.wts, 3);
            E.bytes(rp, 4); E.tgs(T, 256);
            moe_prefill(e, E, l, T);
            E.sconvb(v.st[3], l.mlp_conv, b.mo, b.resid, b.xnew, D, true, T);
            if (dump && (int)vi == e.dump_visit) {
                const uint32_t IL = (uint32_t)e.inner_len, HQ = e.H * e.HD, HR = e.H * e.DREL;
                size_t o = 0;
                E.rows(b.xn, xq, D, b.inner, o, IL, D, T); o += D;
                E.rows(b.q, 0, HQ, b.inner, o, IL, HQ, T); o += HQ;
                for (uint32_t t = 0; t < T; ++t) {
                    const size_t slot = (size_t)((pos0 + t) % v.cap) * KVD * 2, ot = (size_t)t * IL + o;
                    uint32_t nk = KVD;
                    E.pipe("cvt_bf16"); E.buf(v.kc, 0, slot); E.buf(b.inner, 1, ot * 4); E.bytes(nk, 2); E.threads(nk);
                    E.pipe("cvt_bf16"); E.buf(v.vc, 0, slot); E.buf(b.inner, 1, (ot + KVD) * 4); E.bytes(nk, 2); E.threads(nk);
                }
                o += 2 * KVD;
                E.rows(b.r, 0, HR, b.inner, o, IL, HR, T); o += HR;
                E.rows(b.attn, 0, D, b.inner, o, IL, D, T); o += D;
                E.rows(b.resid, 0, D, b.inner, o, IL, D, T); o += D;
                E.rows(b.hn, 0, D, b.inner, o, IL, D, T); o += D;
                E.rows(b.mo, 0, D, b.inner, o, IL, D, T); o += D;
                for (uint32_t t = 0; t < T; ++t) {
                    uint32_t nt = e.TOPK;
                    E.pipe("cvt_int"); E.buf(b.idx, 0, (size_t)t * 16 * 4); E.buf(b.inner, 1, ((size_t)t * IL + o) * 4);
                    E.bytes(nt, 2); E.threads(nt);
                }
                o += e.TOPK;
                E.rows(b.wts, 0, 16, b.inner, o, IL, e.TOPK, T);
            }
            E.copy(b.xnew, 0, b.x, 0, TD);
        }
        E.copy(b.x, 0, b.stack, (size_t)nb * TD, TD);
        E.residualb(b.stack, nb + 1, e.final_query, 0, 1, b.hidden, true, T);
        E.norm(b.hidden, 0, e.final_norm, b.hn, 0, T, true, e.eps);
        if (dump) E.rows(b.hn, 0, D, b.dump, e.visits.size() * D, NV1 * D, D, T);
        E.qmv(e.head, b.hn, (size_t)(T - 1) * D, e.logits, 0, false);
        uint32_t Vu = e.Vu; float cap = e.cap;
        E.pipe("softcap_argmax1"); E.buf(e.logits, 0); E.buf(e.amv, 1); E.buf(e.ami, 2); E.bytes(Vu, 3); E.bytes(cap, 4);
        E.tgs((Vu + 1023) / 1024, 256);
        [E.c endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) die(std::string("GPU: ") + [[cb.error description] UTF8String]);
        report_timing("waktu");
    }
}

id<MTLCounterSampleBuffer> Timing::buffer(size_t i, Engine& e) {
    while (sbs.count <= i) {
        NSError* er = nil;
        id<MTLCounterSampleBuffer> sb = [e.dev newCounterSampleBufferWithDescriptor:desc error:&er];
        if (!sb) die(std::string("counter sample buffer gagal: ") + (er ? [[er description] UTF8String] : "?"));
        [sbs addObject:sb];
    }
    return sbs[i];
}

// ------------------------------------------------------------------------------------------------ vision
// Image -> RGB 8-bit as PIL: own RGB colour space (no profile conversion), no EXIF rotation; transparency composited
// on mlx-vlm's 8-pixel checkerboard (204/153).
struct RgbImage { int w = 0, h = 0; std::vector<uint8_t> px; };
// err: on failure set *err and return an empty image instead of stopping the process (daemon)
static RgbImage load_rgb(const std::string& path, std::string* err = nullptr) {
    RgbImage o;
    auto fail = [&](const std::string& m) { if (!err) die(m); *err = m; };
    @autoreleasepool {
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
        if (!src) { fail("gambar tidak bisa dibuka: " + path); return o; }
        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
        CFRelease(src);
        if (!img) { fail("format gambar tidak didukung: " + path); return o; }
        o.w = int(CGImageGetWidth(img)); o.h = int(CGImageGetHeight(img));
        const CGImageAlphaInfo ai = CGImageGetAlphaInfo(img);
        const bool alpha = !(ai == kCGImageAlphaNone || ai == kCGImageAlphaNoneSkipLast || ai == kCGImageAlphaNoneSkipFirst);
        CGColorSpaceRef cs = CGImageGetColorSpace(img);
        const bool rgb_cs = cs && CGColorSpaceGetModel(cs) == kCGColorSpaceModelRGB;
        CGColorSpaceRef use = rgb_cs ? CGColorSpaceRetain(cs) : CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        std::vector<uint8_t> rgba(size_t(o.w) * o.h * 4, 0);
        CGContextRef ctx = CGBitmapContextCreate(rgba.data(), o.w, o.h, 8, size_t(o.w) * 4, use,
            (alpha ? kCGImageAlphaPremultipliedLast : kCGImageAlphaNoneSkipLast) | kCGBitmapByteOrder32Big);
        CGColorSpaceRelease(use);
        if (!ctx) { CGImageRelease(img); fail("CGBitmapContextCreate gagal"); o.w = o.h = 0; return o; }
        CGContextDrawImage(ctx, CGRectMake(0, 0, o.w, o.h), img);
        CGContextRelease(ctx);
        CGImageRelease(img);
        o.px.resize(size_t(o.w) * o.h * 3);
        for (int y = 0; y < o.h; ++y)
            for (int x = 0; x < o.w; ++x) {
                const size_t i = size_t(y) * o.w + x;
                const int a = alpha ? rgba[i * 4 + 3] : 255;
                const int bg = ((y / 8 + x / 8) % 2 == 0) ? 204 : 153;
                for (int c = 0; c < 3; ++c) {
                    const int p = rgba[i * 4 + c];   // premultiplied: p ~ v * a / 255, so v * a ~ p * 255
                    o.px[i * 3 + c] = alpha ? uint8_t((p * 255 + bg * (255 - a) + 127) / 255) : uint8_t(p);
                }
            }
    }
    return o;
}

static inline float bf16f(uint16_t b) { uint32_t u = uint32_t(b) << 16; float f; memcpy(&f, &u, 4); return f; }
static inline float rbf_host(float x) {
    uint32_t u; memcpy(&u, &x, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) return x;
    u += 0x7fffu + ((u >> 16) & 1u); u &= 0xffff0000u;
    float f; memcpy(&f, &u, 4); return f;
}

// One image through the ViT and the adapter: features [rows*cols, D] written to e.feat at row `at`.
// dbg (optional): emb, layer 0, last layer [N, vD] each, then the features.
static void vision_encode(Engine& e, const RgbImage& im, uint32_t at, uint32_t* out_count, FILE* dbg, FILE* dbg0) {
    @autoreleasepool {
        const uint32_t P = e.patch * e.merge, rows = (im.h + P - 1) / P, cols = (im.w + P - 1) / P;
        const uint32_t count = rows * cols, M = count * e.merge * e.merge, N = M + 1, vD = e.vD, F = 3 * e.patch * e.patch;
        *out_count = count;
        auto t0 = std::chrono::steady_clock::now();
        // patches [M][F]: (py, px, c) per 20x20 sub-patch, token order (row, col, my, mx); bf16 like mlx-vlm
        id<MTLBuffer> pix = fbuf(e, (size_t)M * F);
        float* pp = (float*)pix.contents;
        const float rs = float(1.0 / 255.0);
        for (uint32_t r = 0; r < rows; ++r)
            for (uint32_t c = 0; c < cols; ++c)
                for (uint32_t my = 0; my < e.merge; ++my)
                    for (uint32_t mx = 0; mx < e.merge; ++mx) {
                        const size_t row = ((size_t)(r * cols + c) * e.merge + my) * e.merge + mx;
                        for (uint32_t py = 0; py < e.patch; ++py)
                            for (uint32_t px = 0; px < e.patch; ++px) {
                                const int y = int(r * P + my * e.patch + py), x = int(c * P + mx * e.patch + px);
                                for (int ch = 0; ch < 3; ++ch) {
                                    const float v = (y < im.h && x < im.w) ? float(im.px[(size_t(y) * im.w + x) * 3 + ch]) : -1.0f;
                                    pp[row * F + (py * e.patch + px) * 3 + ch] = rbf_host((v * rs - 0.5f) / 0.5f);
                                }
                            }
                    }
        // position table resized (ATen bilinear, align_corners=False, no antialias), token order, bf16
        const uint32_t G = e.pgrid, H2 = rows * e.merge, W2 = cols * e.merge;
        const uint16_t* pe = (const uint16_t*)e.pos_emb.contents;
        auto taps = [](uint32_t in, uint32_t out, std::vector<int>& i0, std::vector<int>& i1, std::vector<float>& f) {
            const float scale = float(double(in) / double(out));
            i0.resize(out); i1.resize(out); f.resize(out);
            for (uint32_t o = 0; o < out; ++o) {
                float src = (float(o) + 0.5f) * scale - 0.5f;
                src = std::max(src, 0.0f);
                const float base = std::floor(src);
                f[o] = src - base;
                i0[o] = std::min<int>(int(base), int(in) - 1);
                i1[o] = std::min<int>(int(base) + 1, int(in) - 1);
            }
        };
        std::vector<int> y0, y1, x0, x1; std::vector<float> fy, fx;
        taps(G, H2, y0, y1, fy); taps(G, W2, x0, x1, fx);
        id<MTLBuffer> posb = fbuf(e, (size_t)M * vD);
        float* pb = (float*)posb.contents;
        for (uint32_t yy = 0; yy < H2; ++yy)
            for (uint32_t xx = 0; xx < W2; ++xx) {
                const uint32_t r = yy / e.merge, my = yy % e.merge, c = xx / e.merge, mx = xx % e.merge;
                const size_t row = ((size_t)(r * cols + c) * e.merge + my) * e.merge + mx;
                const bool same = (H2 == G && W2 == G);
                for (uint32_t d = 0; d < vD; ++d) {
                    float v;
                    if (same) v = bf16f(pe[((size_t)yy * G + xx) * vD + d]);
                    else {
                        auto at2 = [&](int a, int b_) { return bf16f(pe[((size_t)a * G + b_) * vD + d]); };
                        const float top = (1.0f - fx[xx]) * at2(y0[yy], x0[xx]) + fx[xx] * at2(y0[yy], x1[xx]);
                        const float bot = (1.0f - fx[xx]) * at2(y1[yy], x0[xx]) + fx[xx] * at2(y1[yy], x1[xx]);
                        v = (1.0f - fy[yy]) * top + fy[yy] * bot;
                    }
                    pb[row * vD + d] = rbf_host(v);
                }
            }
        // class token, RoPE tables
        id<MTLBuffer> cls = fbuf(e, vD);
        const uint16_t* ce = (const uint16_t*)e.cls_e.contents;
        const uint16_t* cp = (const uint16_t*)e.cls_pos.contents;
        for (uint32_t d = 0; d < vD; ++d) ((float*)cls.contents)[d] = rbf_host(bf16f(ce[d]) + bf16f(cp[d]));
        const uint32_t hd = vD / e.vH, sd = hd / 2, nf = sd / 2;   // 64, 32, 16
        std::vector<float> inv(nf);
        for (uint32_t j = 0; j < nf; ++j) inv[j] = powf(e.v_theta, -float(2 * j) / float(sd));
        id<MTLBuffer> cosb = fbuf(e, (size_t)N * hd), sinb = fbuf(e, (size_t)N * hd);
        float* cb_ = (float*)cosb.contents; float* sb_ = (float*)sinb.contents;
        for (uint32_t n = 0; n < N; ++n) {
            float px = 0.0f, py = 0.0f;
            if (n > 0) {
                const uint32_t i = n - 1, mx = i % e.merge, my = (i / e.merge) % e.merge, rc = i / (e.merge * e.merge);
                px = float((rc % cols) * e.merge + mx + 1); py = float((rc / cols) * e.merge + my + 1);
            }
            for (uint32_t j = 0; j < 2 * nf; ++j) {
                const float ang = (j < nf ? px : py) * inv[j % nf];
                cb_[n * hd + 2 * j] = cb_[n * hd + 2 * j + 1] = cosf(ang);
                sb_[n * hd + 2 * j] = sb_[n * hd + 2 * j + 1] = sinf(ang);
            }
        }
        const double cpu_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1000;
        // GPU: embeddings, 23 layers, adapter
        id<MTLBuffer> xp = fbuf(e, (size_t)M * vD), x = fbuf(e, (size_t)N * vD), h = fbuf(e, (size_t)N * vD);
        id<MTLBuffer> q = fbuf(e, (size_t)N * vD), k = fbuf(e, (size_t)N * vD), v = fbuf(e, (size_t)N * vD);
        id<MTLBuffer> ao = fbuf(e, (size_t)N * vD), o = fbuf(e, (size_t)N * vD), m1 = fbuf(e, (size_t)N * e.vFF);
        id<MTLBuffer> a1 = fbuf(e, (size_t)count * e.proj_in.N);
        id<MTLBuffer> dbgb = dbg ? fbuf(e, (size_t)3 * N * vD) : nil;
        // dbg0: layer 0 step by step: ln1 q k v qr kr att o x1 ln2 [N, vD], f1 g [N, FF], f2 x2 [N, vD]
        const size_t ND = (size_t)N * vD, NF = (size_t)N * e.vFF;
        id<MTLBuffer> l0 = dbg0 ? fbuf(e, 12 * ND + 2 * NF) : nil;
        size_t l0o = 0;
        id<MTLCommandBuffer> cb = [e.q commandBuffer];
        Enc E{e, [cb computeCommandEncoder]};
        if (g_time) { E.cb = cb; g_time->names.clear(); }
        auto keep = [&](id<MTLBuffer> src, size_t n) { if (l0) { E.copy(src, 0, l0, l0o, (uint32_t)n); l0o += n; } };
        auto mmq = [&](const Lin& l, id<MTLBuffer> in, size_t io, id<MTLBuffer> out, id<MTLBuffer> bias, uint32_t T) {
            MmP p{l.N, l.K, T, l.K, l.N, bias ? 1u : 0u};
            const bool t32 = g_old.count("qmm32") > 0;
            E.pipe(t32 ? "qmm8sv" : "qmm8sv64"); E.buf(l.w, 0); E.buf(l.s, 1); E.buf(l.b, 2); E.buf(in, 3, io * 4);
            E.buf(out, 4); E.buf(bias ? bias : l.s, 5); E.bytes(p, 6);
            if (t32) E.tgs2((l.N + 31) / 32, (T + 31) / 32, 128); else E.tgs2((l.N + 63) / 64, (T + 63) / 64, 128);
        };
        auto ln = [&](id<MTLBuffer> in, id<MTLBuffer> w, id<MTLBuffer> b_, id<MTLBuffer> out) {
            LnP p{vD, e.v_eps};
            E.pipe("layernorm"); E.buf(in, 0); E.buf(w, 1); E.buf(b_, 2); E.buf(out, 3); E.bytes(p, 4); E.tgs(N, 256);
        };
        auto gelu = [&](id<MTLBuffer> buf, uint32_t n) { E.pipe("gelu_bf16"); E.buf(buf, 0); E.bytes(n, 1); E.threads(n); };
        {
            MmP p{vD, F, M, F, vD, 0u};
            E.pipe("mmb_bf16"); E.buf(e.patch_w, 0); E.buf(pix, 1); E.buf(xp, 2); E.buf(e.patch_w, 3); E.bytes(p, 4);
            E.tgs2((vD + 31) / 32, (M + 31) / 32, 128);
            VEmbP ep{vD, M};
            E.pipe("vis_embed"); E.buf(xp, 0); E.buf(posb, 1); E.buf(cls, 2); E.buf(h, 3); E.bytes(ep, 4); E.threads(N * vD);
            ln(h, e.pre_w, e.pre_b, x);
            if (dbg) E.copy(x, 0, dbgb, 0, N * vD);
        }
        for (size_t li = 0; li < e.vl.size(); ++li) {
            VLayer& L = e.vl[li];
            const bool k0 = li == 0;
            ln(x, L.ln1w, L.ln1b, h);
            if (k0) keep(h, ND);
            mmq(L.q, h, 0, q, L.qb, N); mmq(L.k, h, 0, k, L.kb, N); mmq(L.v, h, 0, v, L.vb, N);
            if (k0) { keep(q, ND); keep(k, ND); keep(v, ND); }
            VRopeP rp{N, e.vH};
            E.pipe("vis_rope"); E.buf(q, 0); E.buf(k, 1); E.buf(cosb, 2); E.buf(sinb, 3); E.bytes(rp, 4);
            E.threads(N * e.vH * 32);
            if (k0) { keep(q, ND); keep(k, ND); }
            VAttP ap{N, e.vH, 1.0f / sqrtf(float(hd))};
            if (g_old.count("vattn")) {   // BIHABA_INK_LAMA=vattn: scalar attention (comparison)
                E.pipe("vis_attn"); E.buf(q, 0); E.buf(k, 1); E.buf(v, 2); E.buf(ao, 3); E.bytes(ap, 4); E.tgs2(e.vH, N, 256);
            } else {
                const bool pvm = g_old.count("vattn1p") == 0;   // BIHABA_INK_LAMA=vattn1p: per-lane P V (comparison)
                E.pipe(pvm ? "vis_attn_1pm" : "vis_attn_1p"); E.buf(q, 0); E.buf(k, 1); E.buf(v, 2); E.buf(ao, 3); E.bytes(ap, 4);
                E.buf(ao, 5); E.tgs2((N + 63) / 64, e.vH, 256);
            }
            if (k0) keep(ao, ND);
            mmq(L.o, ao, 0, o, L.ob, N);
            if (k0) keep(o, ND);
            VScP sp{vD, N * vD};
            E.pipe("vis_scale_add"); E.buf(x, 0); E.buf(o, 1); E.buf(L.lam1, 2); E.bytes(sp, 3); E.threads(N * vD);
            if (k0) keep(x, ND);
            ln(x, L.ln2w, L.ln2b, h);
            if (k0) keep(h, ND);
            mmq(L.fc1, h, 0, m1, L.fc1b, N);
            if (k0) keep(m1, NF);
            gelu(m1, N * e.vFF);
            if (k0) keep(m1, NF);
            mmq(L.fc2, m1, 0, o, L.fc2b, N);
            if (k0) keep(o, ND);
            E.pipe("vis_scale_add"); E.buf(x, 0); E.buf(o, 1); E.buf(L.lam2, 2); E.bytes(sp, 3); E.threads(N * vD);
            if (k0) keep(x, ND);
            if (dbg && li == 0) E.copy(x, 0, dbgb, (size_t)N * vD, N * vD);
        }
        if (dbg) E.copy(x, 0, dbgb, 2 * (size_t)N * vD, N * vD);
        // adapter: rows 1.. as [count, merge^2 * vD] -> proj_in -> gelu -> proj_out (features into e.feat)
        mmq(e.proj_in, x, vD, a1, nil, count);
        gelu(a1, count * e.proj_in.N);
        {
            const Lin& l = e.proj_out;
            MmP p{l.N, l.K, count, l.K, l.N, 0u};
            E.pipe("qmm8sv64"); E.buf(l.w, 0); E.buf(l.s, 1); E.buf(l.b, 2); E.buf(a1, 3); E.buf(e.feat, 4, (size_t)at * e.D * 4);
            E.buf(l.s, 5); E.bytes(p, 6); E.tgs2((l.N + 63) / 64, (count + 63) / 64, 128);
        }
        [E.c endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) die(std::string("GPU (vision): ") + [[cb.error description] UTF8String]);
        report_timing("waktu");
        const double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1000;
        const double gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000;
        fprintf(stderr, "▸ ViT: gambar %dx%d -> grid %ux%u = %u token gambar (N %u), %.0f ms (CPU %.0f, GPU %.0f)\n", im.w,
                im.h, rows, cols, count, N, ms, cpu_ms, gpu_ms);
        if (dbg0) fwrite(l0.contents, 4, l0o, dbg0);
        if (dbg) {
            fwrite(dbgb.contents, 4, (size_t)3 * N * vD, dbg);
            fwrite((float*)e.feat.contents + (size_t)at * e.D, 4, (size_t)count * e.D, dbg);
        }
    }
}

static int argmax(Engine& e) {
    const uint32_t n = (e.Vu + 1023) / 1024;
    const float* v = (const float*)e.amv.contents;
    const int* i = (const int*)e.ami.contents;
    int best = 0;
    for (uint32_t k = 1; k < n; ++k)
        if (v[k] > v[best] || (v[k] == v[best] && i[k] < i[best])) best = k;
    return i[best];
}

// --uji-qmm: the dense 8-bit products of layer 0 in isolation, per kernel and chunk size T: ms per call and
// effective weight bandwidth (no data dependence between repeats; random x).
static void uji_qmm(Engine& e) {
    Layer& L = e.layers[0];
    struct Nm { const char* n; Lin* l; } lins[] = {{"q", &L.q}, {"k", &L.k}, {"v", &L.v}, {"r", &L.r}, {"gate", &L.gate}, {"o", &L.o}};
    uint32_t maxK = 0, maxN = 0; double wbytes = 0;
    for (auto& x : lins) {
        maxK = std::max(maxK, x.l->K); maxN = std::max(maxN, x.l->N);
        wbytes += (double)x.l->N * x.l->K + 4.0 * x.l->N * (x.l->K / 64);
        fprintf(stderr, "▸ %s: N %u K %u\n", x.n, x.l->N, x.l->K);
    }
    fprintf(stderr, "▸ bobot padat per kunjungan %.1f MB, x48 kunjungan %.2f GB\n", wbytes / 1e6, wbytes * 48 / 1e9);
    id<MTLBuffer> X = fbuf(e, (size_t)128 * maxK), Y = fbuf(e, (size_t)128 * maxN);
    float* xp = (float*)X.contents;
    for (size_t i = 0; i < (size_t)128 * maxK; ++i) xp[i] = rbf_host(float((i * 2654435761u) % 1000) / 500.0f - 1.0f);
    const int REP = 20;
    const std::set<std::string> keep = g_old; const uint32_t qt = g_qt, qk = g_qk;
    for (uint32_t T : {1u, 8u, 16u, 32u, 64u, 128u}) {
        for (int v = 0; v < 5; ++v) {
            const char* nm[] = {"qmv8 xT", "qmm8", "qmm8s64", "qmm8t", "qmm8sk"};
            if (v == 0 && T > 32) continue;
            if (v == 3) continue;   // qmm8t: measured slower everywhere (see g_qt)
            g_old = keep; g_qt = 0; g_qk = v == 4 ? 1024 : 0;
            if (v == 1) g_old.insert("qmm");
            double best = 1e30;
            for (int r = 0; r < 3; ++r) {
                id<MTLCommandBuffer> cb = [e.q commandBuffer];
                Enc E{e, [cb computeCommandEncoder]};
                for (int k = 0; k < REP; ++k)
                    for (auto& x : lins) {
                        if (v == 0) for (uint32_t t = 0; t < T; ++t) E.qmv(*x.l, X, (size_t)t * x.l->K, Y, (size_t)t * x.l->N, true);
                        else E.qmm(*x.l, X, 0, Y, true, T);
                    }
                [E.c endEncoding];
                [cb commit]; [cb waitUntilCompleted];
                best = std::min(best, (cb.GPUEndTime - cb.GPUStartTime) * 1000.0 / REP);
            }
            fprintf(stderr, "▸ T %3u %-8s %7.3f ms/kunjungan  (x48 = %6.1f ms)  %6.1f GB/s bobot\n", T, nm[v], best,
                    best * 48, wbytes / (best / 1000.0) / 1e9);
        }
    }
    g_old = keep; g_qt = qt; g_qk = qk;
}

// --uji-moe: prefill MoE (moe_prefill) of layer 0 (NVFP4 experts) and layer 20 (affine 4-bit) in isolation, random
// inputs and uniform random routing (8 distinct experts per token): ms per visit for the default split (<= cut
// tokens per expert scalar, more matrix), scalar only and matrix only, and bandwidth over the experts touched.
static void uji_moe(Engine& e) {
    auto& b = e.b;
    const uint32_t D = e.D;
    const std::set<std::string> keep = g_old;
    for (int li : {0, 20}) {
        if (li >= (int)e.layers.size()) continue;
        Layer& l = e.layers[li];
        const double per_expert = 3.0 * e.FF * D * 0.5625;   // gate + up + down, 4-bit + scales
        fprintf(stderr, "▸ lapis %d (%s), E %u, top-%u, FF %u: %.2f MB per expert\n", li, l.eg.fmt == 1 ? "NVFP4" : "affine 4-bit",
                e.E, e.TOPK, e.FF, per_expert / 1e6);
        {   // decode MoE: one token, 8 experts; variant 3 vs 4, output compared exactly
            uint32_t st = 99u;
            auto rnd = [&]() { st = st * 1664525u + 1013904223u; return st >> 8; };
            float* hn = (float*)e.hn.contents;
            for (uint32_t i = 0; i < D; ++i) hn[i] = rbf_host(float(rnd() % 2000) / 1000.0f - 1.0f) * 0.05f;
            int* idx = (int*)e.idx.contents; float* w = (float*)e.wts.contents;
            for (uint32_t k = 0; k < e.TOPK; ++k) { idx[k] = int((k * 37 + li) % e.E); w[k] = 1.0f / e.TOPK; }
            std::vector<float> out[2];
            const int keepd = g_moed;
            for (int v = 0; v < 2; ++v) {
                g_moed = v == 0 ? 3 : 4;
                double best = 1e30;
                for (int r = 0; r < 3; ++r) {
                    id<MTLCommandBuffer> cb = [e.q commandBuffer];
                    Enc E{e, [cb computeCommandEncoder]};
                    for (int k = 0; k < 20; ++k) moe_decode(e, E, l);
                    [E.c endEncoding];
                    [cb commit]; [cb waitUntilCompleted];
                    best = std::min(best, (cb.GPUEndTime - cb.GPUStartTime) * 1000.0 / 20);
                }
                const float* mo = (const float*)e.mo.contents;
                out[v].assign(mo, mo + D);
                fprintf(stderr, "▸ decode moe v%d  %7.3f ms/kunjungan (x48 = %5.1f ms) %6.1f GB/s expert\n", g_moed, best,
                        best * 48, e.TOPK * per_expert / (best / 1000.0) / 1e9);
            }
            g_moed = keepd;
            size_t same = 0; float md = 0;
            for (uint32_t i = 0; i < D; ++i) { same += out[0][i] == out[1][i]; md = std::max(md, std::fabs(out[0][i] - out[1][i])); }
            fprintf(stderr, "▸ decode moe v4 vs v3: %zu/%u sama persis, maks |selisih| %.3g\n", same, D, md);
        }
        for (uint32_t T : {1u, 8u, 16u, 32u, 64u, 128u, 256u, 512u}) {
            if (getenv("BIHABA_INK_UJI_T") && T < (uint32_t)atoi(getenv("BIHABA_INK_UJI_T"))) continue;
            uint32_t st = 777u + T;
            auto rnd = [&]() { st = st * 1664525u + 1013904223u; return st >> 8; };
            float* hn = (float*)b.hn.contents;
            for (size_t i = 0; i < (size_t)T * D; ++i) hn[i] = rbf_host(float(rnd() % 2000) / 1000.0f - 1.0f) * 0.05f;
            int* idx = (int*)b.idx.contents; float* w = (float*)b.wts.contents;
            std::vector<int> touched(e.E, 0);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t k = 0; k < e.TOPK; ++k) {
                    int x;
                    do { x = int(rnd() % e.E); } while (std::find(idx + t * 16, idx + t * 16 + k, x) != idx + t * 16 + k);
                    idx[t * 16 + k] = x; w[t * 16 + k] = 1.0f / e.TOPK; touched[x] = 1;
                }
            }
            int nt = 0; for (int x : touched) nt += x;
            for (int v = 0; v < 3; ++v) {
                const char* nm[] = {"bawaan", "skalar", "matriks"};
                g_old = keep;
                if (v == 1) g_old.insert("moeg");
                if (v == 2) g_old.insert("moes");
                double best = 1e30;
                for (int r = 0; r < 3; ++r) {
                    id<MTLCommandBuffer> cb = [e.q commandBuffer];
                    Enc E{e, [cb computeCommandEncoder]};
                    for (int k = 0; k < 10; ++k) moe_prefill(e, E, l, T);
                    [E.c endEncoding];
                    [cb commit]; [cb waitUntilCompleted];
                    best = std::min(best, (cb.GPUEndTime - cb.GPUStartTime) * 1000.0 / 10);
                }
                fprintf(stderr, "▸ T %3u (%3d expert) %-8s %7.3f ms/kunjungan (x48 = %6.1f ms) %6.1f GB/s expert\n", T, nt,
                        nm[v], best, best * 48, nt * per_expert / (best / 1000.0) / 1e9);
            }
        }
    }
    g_old = keep;
}

// --uji-vattn: ViT attention kernels on random data against a double-precision CPU reference (no model needed)
static void uji_vattn(Engine& e) {
    {
        id<MTLComputePipelineState> ps = e.ps["vis_attn_mma"];
        fprintf(stderr, "▸ vis_attn_mma: maks %lu thread per threadgroup, memori threadgroup statis %lu byte, SIMD %lu\n",
                (unsigned long)ps.maxTotalThreadsPerThreadgroup, (unsigned long)ps.staticThreadgroupMemoryLength,
                (unsigned long)ps.threadExecutionWidth);
    }
    for (uint32_t N : {77u, 1100u}) {
        const uint32_t H = 2, HD = H * 64;
        const float scale = 0.125f;
        id<MTLBuffer> q = fbuf(e, (size_t)N * HD), k = fbuf(e, (size_t)N * HD), v = fbuf(e, (size_t)N * HD);
        id<MTLBuffer> o1 = fbuf(e, (size_t)N * HD), o2 = fbuf(e, (size_t)N * HD), sb = fbuf(e, 32 * 32);
        id<MTLBuffer> st2 = fbuf(e, (size_t)N * H * 2), o3 = fbuf(e, (size_t)N * HD), st3 = fbuf(e, (size_t)N * H * 2);
        uint32_t st = 12345u;
        auto rnd = [&]() { st = st * 1664525u + 1013904223u; return rbf_host(float(st >> 8) / float(1u << 24) * 4.0f - 2.0f); };
        float* Q = (float*)q.contents; float* K = (float*)k.contents; float* V = (float*)v.contents;
        for (size_t i = 0; i < (size_t)N * HD; ++i) { Q[i] = rnd(); K[i] = rnd(); V[i] = rnd(); }
        id<MTLCommandBuffer> cb = [e.q commandBuffer];
        Enc E{e, [cb computeCommandEncoder]};
        VAttP ap{N, H, scale, 1u};
        E.pipe("vis_attn"); E.buf(q, 0); E.buf(k, 1); E.buf(v, 2); E.buf(o1, 3); E.bytes(ap, 4); E.tgs2(H, N, 256);
        E.pipe("vis_attn_1p"); E.buf(q, 0); E.buf(k, 1); E.buf(v, 2); E.buf(o2, 3); E.bytes(ap, 4); E.buf(st2, 5);
        E.tgs2((N + 63) / 64, H, 256);
        E.pipe("uji_mma_s"); E.buf(q, 0); E.buf(k, 1); E.buf(sb, 2); E.bytes(ap, 3); E.tgs(1, 128);
        E.pipe("vis_attn_1pm"); E.buf(q, 0); E.buf(k, 1); E.buf(v, 2); E.buf(o3, 3); E.bytes(ap, 4); E.buf(st3, 5);
        E.tgs2((N + 63) / 64, H, 256);
        [E.c endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) die(std::string("GPU: ") + [[cb.error description] UTF8String]);
        double ds = 0, d1 = 0, d2 = 0, d3 = 0, mag = 0, dm = 0, dl = 0;
        const float* S = (const float*)sb.contents;
        for (uint32_t i = 0; i < 32 && i < N; ++i)
            for (uint32_t j = 0; j < 32 && j < N; ++j) {
                double r = 0;
                for (int d = 0; d < 64; ++d) r += double(Q[(size_t)i * HD + d] * scale) * K[(size_t)j * HD + d];
                ds = std::max(ds, std::fabs(r - S[i * 32 + j]));
            }
        std::vector<double> sc(N);
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t i = 0; i < N; ++i) {
                double m = -1e300;
                for (uint32_t j = 0; j < N; ++j) {
                    double r = 0;
                    for (int d = 0; d < 64; ++d) r += double(Q[(size_t)i * HD + h * 64 + d] * scale) * K[(size_t)j * HD + h * 64 + d];
                    sc[j] = r; m = std::max(m, r);
                }
                double z = 0;
                for (uint32_t j = 0; j < N; ++j) { sc[j] = std::exp(sc[j] - m); z += sc[j]; }
                const float* stv = (const float*)st2.contents + ((size_t)i * H + h) * 2;
                dm = std::max(dm, std::fabs(m - stv[0]));
                dl = std::max(dl, std::fabs(z - stv[1]) / z);
                for (int d = 0; d < 64; ++d) {
                    double a = 0;
                    for (uint32_t j = 0; j < N; ++j) a += sc[j] * V[(size_t)j * HD + h * 64 + d];
                    a /= z;
                    const size_t o = (size_t)i * HD + h * 64 + d;
                    mag = std::max(mag, std::fabs(a));
                    d1 = std::max(d1, std::fabs(a - ((float*)o1.contents)[o]));
                    d2 = std::max(d2, std::fabs(a - ((float*)o2.contents)[o]));
                    d3 = std::max(d3, std::fabs(a - ((float*)o3.contents)[o]));
                }
            }
        fprintf(stderr, "▸ N %u: S ubin pertama (mma) selisih maks %.3g; statistik baris satu-lintasan: max %.3g, jumlah rel "
                "%.3g; attention skalar %.3g, satu-lintasan %.3g, satu-lintasan P.V matriks %.3g (nilai maks %.3g)\n", N, ds,
                dm, dl, d1, d2, d3, mag);
    }
}

// ------------------------------------------------------------------------------------------------ daemon (server)
// NDJSON protocol of bihaba-serve (daemon.py): one ready line, then per request one JSON line in and {"tok": id}
// lines out, closed by {"done": true, ...}. SIGUSR1 cancels the running generation.
//
// Session cache (engine-side, automatic; Python sends the full prompt every turn). Time state per layer visit is the
// KV cache (global visits: every position; sliding visits: a ring of the last WIN + TMAX positions), four short conv
// states and, for the next token, the logits. Two reuse points:
//   live: the state after the last request (prompt + the generated tokens already forwarded). A new prompt that
//         starts with all of it continues from there.
//   snap: copy of the sliding rings, conv states and logits taken right after the last prompt was prefilled. A new
//         prompt that starts with that prompt restores the copy and prefills from its end (the usual chat turn: the
//         old prompt, the answer re-rendered by the template, the new message). Global KV below that point is never
//         rewritten by later positions, so it needs no copy.
// Images: the reused prefix must carry the same image paths in the same order (the server stores uploads by
// content). Images that end before the reuse point are not encoded again. BIHABA_INK_SESI=0 turns the cache off.
static volatile sig_atomic_t g_cancel = 0;

struct Session {
    bool on = true;
    std::vector<int> live_ids, snap_ids;          // expanded ids (image placeholders expanded)
    std::vector<std::string> live_imgs, snap_imgs;
    bool live_ok = false, snap_ok = false;
    std::vector<id<MTLBuffer>> kc, vc;            // sliding visits only (nil for global visits)
    std::vector<std::array<id<MTLBuffer>, 4>> st;
    id<MTLBuffer> logits = nil, amv = nil, ami = nil;   // logits + GPU argmax partials of the last position
};
static Session g_sess;

static void sess_copy(Engine& e, bool take) {
    Session& S = g_sess;
    if (S.kc.empty()) {
        S.kc.resize(e.visits.size(), nil); S.vc.resize(e.visits.size(), nil); S.st.resize(e.visits.size());
        for (size_t i = 0; i < e.visits.size(); ++i) {
            Visit& v = e.visits[i];
            if (e.layers[v.layer].sliding) {
                S.kc[i] = [e.dev newBufferWithLength:v.kc.length options:MTLResourceStorageModePrivate];
                S.vc[i] = [e.dev newBufferWithLength:v.vc.length options:MTLResourceStorageModePrivate];
            }
            for (int j = 0; j < 4; ++j) S.st[i][j] = [e.dev newBufferWithLength:v.st[j].length options:MTLResourceStorageModeShared];
        }
        S.logits = [e.dev newBufferWithLength:e.logits.length options:MTLResourceStorageModeShared];
        S.amv = [e.dev newBufferWithLength:e.amv.length options:MTLResourceStorageModeShared];
        S.ami = [e.dev newBufferWithLength:e.ami.length options:MTLResourceStorageModeShared];
    }
    id<MTLCommandBuffer> cb = [e.q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    for (size_t i = 0; i < e.visits.size(); ++i) {
        Visit& v = e.visits[i];
        if (S.kc[i]) {
            [bl copyFromBuffer:(take ? v.kc : S.kc[i]) sourceOffset:0 toBuffer:(take ? S.kc[i] : v.kc) destinationOffset:0 size:v.kc.length];
            [bl copyFromBuffer:(take ? v.vc : S.vc[i]) sourceOffset:0 toBuffer:(take ? S.vc[i] : v.vc) destinationOffset:0 size:v.vc.length];
        }
        for (int j = 0; j < 4; ++j)
            [bl copyFromBuffer:(take ? v.st[j] : S.st[i][j]) sourceOffset:0 toBuffer:(take ? S.st[i][j] : v.st[j]) destinationOffset:0 size:v.st[j].length];
    }
    [bl copyFromBuffer:(take ? e.logits : S.logits) sourceOffset:0 toBuffer:(take ? S.logits : e.logits) destinationOffset:0 size:e.logits.length];
    [bl copyFromBuffer:(take ? e.amv : S.amv) sourceOffset:0 toBuffer:(take ? S.amv : e.amv) destinationOffset:0 size:e.amv.length];
    [bl copyFromBuffer:(take ? e.ami : S.ami) sourceOffset:0 toBuffer:(take ? S.ami : e.ami) destinationOffset:0 size:e.ami.length];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
}

static size_t common_prefix(const std::vector<int>& a, const std::vector<int>& b) {
    size_t n = std::min(a.size(), b.size()), i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

static bool imgs_prefix(const std::vector<std::string>& have, const std::vector<std::string>& now) {
    if (have.size() > now.size()) return false;
    for (size_t i = 0; i < have.size(); ++i) if (have[i] != now[i]) return false;
    return true;
}
static void on_cancel(int) { g_cancel = 1; }

static void emit_json(NSDictionary* d) {
    NSData* j = [NSJSONSerialization dataWithJSONObject:d options:0 error:nil];
    fwrite(j.bytes, 1, j.length, stdout);
    fputc('\n', stdout);
    fflush(stdout);
}

// next token: GPU argmax when greedy without penalty, otherwise softcapped logits on the CPU with repetition
// penalty, temperature, top-k, top-p and min-p
static int pick_token(Engine& e, float temp, float top_p, int top_k, float min_p, float rp,
                      const std::vector<int>& hist, std::mt19937_64& rng) {
    if (temp <= 0.0f && std::fabs(rp - 1.0f) < 1e-6f) return argmax(e);
    const float* raw = (const float*)e.logits.contents;
    const uint32_t V = e.Vu;
    std::vector<float> l(V);
    for (uint32_t i = 0; i < V; ++i) l[i] = std::tanh(raw[i] / e.cap) * e.cap;
    if (std::fabs(rp - 1.0f) >= 1e-6f) {
        std::vector<char> seen(V, 0);
        for (int t : hist)
            if (t >= 0 && (uint32_t)t < V && !seen[t]) { seen[t] = 1; l[t] = l[t] > 0 ? l[t] / rp : l[t] * rp; }
    }
    if (temp <= 0.0f) return int(std::max_element(l.begin(), l.end()) - l.begin());
    std::vector<int> idx(V);
    for (uint32_t i = 0; i < V; ++i) idx[i] = (int)i;
    const int k = (top_k > 0 && (uint32_t)top_k < V) ? top_k : (int)std::min<uint32_t>(V, 1024);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return l[a] > l[b]; });
    idx.resize(k);
    const float mx = l[idx[0]];
    std::vector<double> pr(k);
    double z = 0;
    for (int i = 0; i < k; ++i) { pr[i] = std::exp(double(l[idx[i]] - mx) / temp); z += pr[i]; }
    for (auto& v : pr) v /= z;
    int keep = k;
    if (min_p > 0.0f) {
        const double floor_p = pr[0] * min_p;
        while (keep > 1 && pr[keep - 1] < floor_p) --keep;
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        double c = 0;
        for (int i = 0; i < keep; ++i) { c += pr[i]; if (c >= top_p) { keep = i + 1; break; } }
    }
    double tot = 0;
    for (int i = 0; i < keep; ++i) tot += pr[i];
    std::uniform_real_distribution<double> U(0.0, tot);
    double u = U(rng);
    for (int i = 0; i < keep; ++i) { u -= pr[i]; if (u <= 0) return idx[i]; }
    return idx[keep - 1];
}

static void daemon_request(Engine& e, NSDictionary* q) {
    auto num = [&](NSString* k, double d) { id v = q[k]; return [v isKindOfClass:[NSNumber class]] ? [v doubleValue] : d; };
    NSArray* pa = q[@"prompt_ids"];
    if (![pa isKindOfClass:[NSArray class]] || pa.count == 0) { emit_json(@{@"done": @YES, @"error": @"prompt_ids kosong"}); return; }
    std::vector<int> ids;
    for (NSNumber* x in pa) ids.push_back([x intValue]);
    int max_tokens = (int)num(@"max_tokens", 512);
    const float temp = (float)num(@"temperature", 0.0), top_p = (float)num(@"top_p", 0.95), min_p = (float)num(@"min_p", 0.05);
    const int top_k = (int)num(@"top_k", 40);
    const float rp = (float)num(@"rep_penalty", 1.0);
    std::mt19937_64 rng(q[@"seed"] ? (uint64_t)[q[@"seed"] longLongValue] : std::random_device{}());
    const bool gaps = [q[@"gaps"] boolValue];   // debug: softcapped top1 - top2 logit per emitted token
    g_cancel = 0;
    e.feat = nil;
    e.fidx.clear();
    double vision_ms = 0;
    NSArray* imgs = q[@"images"];
    std::vector<std::string> paths;
    std::vector<RgbImage> ims;
    std::vector<size_t> img_end;   // per image: position just after its last image token
    if ([imgs isKindOfClass:[NSArray class]] && imgs.count) {
        if (!e.vision) { emit_json(@{@"done": @YES, @"error": @"model ini tanpa vision_tower"}); return; }
        std::vector<uint32_t> cnt;
        const uint32_t P = e.patch * e.merge;
        for (id pth in imgs) {
            std::string err;
            if (![pth isKindOfClass:[NSString class]]) err = "path gambar bukan teks";
            else { paths.push_back([pth UTF8String]); ims.push_back(load_rgb(paths.back(), &err)); }
            if (!err.empty() || ims.back().w <= 0) {
                emit_json(@{@"done": @YES, @"error": [NSString stringWithUTF8String:(err.empty() ? "gambar kosong" : err).c_str()]});
                return;
            }
            cnt.push_back(((ims.back().h + P - 1) / P) * ((ims.back().w + P - 1) / P));
        }
        // each image placeholder (one token from the chat template) becomes its count of image tokens
        std::vector<int> out;
        size_t img = 0;
        for (int t : ids) {
            if ((uint32_t)t == e.img_token && img < cnt.size()) { out.insert(out.end(), cnt[img], t); ++img; img_end.push_back(out.size()); }
            else out.push_back(t);
        }
        if (img != cnt.size()) {
            emit_json(@{@"done": @YES, @"error": [NSString stringWithFormat:@"%zu gambar, %zu placeholder", cnt.size(), img]});
            return;
        }
        ids.swap(out);
    }
    if (ids.size() + 1 >= e.max_seq) {
        emit_json(@{@"done": @YES, @"error": [NSString stringWithFormat:@"prompt %zu token melebihi max_seq %u", ids.size(), e.max_seq]});
        return;
    }
    // reuse point (see Session above); start == ids.size() only with logits for exactly this prompt
    Session& S = g_sess;
    size_t start = 0;
    bool restore = false;
    if (S.on && S.live_ok && imgs_prefix(S.live_imgs, paths) && common_prefix(S.live_ids, ids) == S.live_ids.size()
        && !S.live_ids.empty())
        start = S.live_ids.size();
    else if (S.on && S.snap_ok && imgs_prefix(S.snap_imgs, paths) && common_prefix(S.snap_ids, ids) == S.snap_ids.size()
             && !S.snap_ids.empty()) {
        start = S.snap_ids.size();
        restore = true;
    }
    if (start == 0) {
        for (auto& v : e.visits) for (auto& st : v.st) memset(st.contents, 0, st.length);
        S.snap_ok = false;   // global KV below the old snapshot point is rewritten from position 0
    }
    S.live_ok = false;
    if (!ims.empty()) {   // features only for images that end after the reuse point
        uint32_t total = 0;
        std::vector<char> need(ims.size(), 0);
        for (size_t i = 0; i < ims.size(); ++i) if (img_end[i] > start) need[i] = 1;
        e.fidx.assign(ids.size(), -1);
        size_t img = 0;
        int f = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            if ((uint32_t)ids[i] != e.img_token) continue;
            while (img < img_end.size() && i >= img_end[img]) ++img;
            if (img < need.size() && need[img]) e.fidx[i] = f++;
        }
        total = (uint32_t)f;
        if (total) {
            e.feat = fbuf(e, (size_t)total * e.D);
            auto tv = std::chrono::steady_clock::now();
            uint32_t at = 0;
            for (size_t i = 0; i < ims.size(); ++i) {
                if (!need[i]) continue;
                uint32_t c = 0;
                vision_encode(e, ims[i], at, &c, nullptr, nullptr);
                at += c;
            }
            vision_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - tv).count() * 1000;
        }
    }
    max_tokens = std::max(1, std::min<int>(max_tokens, (int)(e.max_seq - ids.size() - 1)));
    auto t0 = std::chrono::steady_clock::now();
    if (restore) sess_copy(e, false);
    for (size_t i = start; i < ids.size(); i += TMAX) {
        const uint32_t T = (uint32_t)std::min<size_t>(TMAX, ids.size() - i);
        prefill(e, ids.data() + i, T, (uint32_t)i, false);
        if (g_cancel) break;
    }
    bool cancelled = g_cancel != 0;
    if (!cancelled && S.on) {   // snapshot at the end of this prompt (rings, conv states, logits)
        sess_copy(e, true);
        S.snap_ids = ids; S.snap_imgs = paths; S.snap_ok = true;
    }
    auto t1 = std::chrono::steady_clock::now();
    std::vector<int> hist(ids);
    int n = 0;
    std::vector<int> fwd(ids);   // ids whose state has been computed (live)
    if (!cancelled) {
        int tok = pick_token(e, temp, top_p, top_k, min_p, rp, hist, rng);
        while (true) {
            if (gaps) {
                const float* raw = (const float*)e.logits.contents;
                float a = -1e30f, b = -1e30f;
                for (uint32_t i = 0; i < e.Vu; ++i) {
                    const float c = std::tanh(raw[i] / e.cap) * e.cap;
                    if (c > a) { b = a; a = c; } else if (c > b) b = c;
                }
                printf("{\"tok\":%d,\"gap\":%.4f}\n", tok, a - b);
            } else printf("{\"tok\":%d}\n", tok);
            fflush(stdout);
            ++n;
            hist.push_back(tok);
            if (tok == 200006 || tok == 199999 || n >= max_tokens) break;
            if (g_cancel) { cancelled = true; break; }
            forward(e, tok, (uint32_t)(ids.size() + n - 1), false);
            fwd.push_back(tok);
            tok = pick_token(e, temp, top_p, top_k, min_p, rp, hist, rng);
        }
        S.live_ids.swap(fwd); S.live_imgs = paths; S.live_ok = S.on;
    }
    auto t2 = std::chrono::steady_clock::now();
    const double pf = std::chrono::duration<double>(t1 - t0).count(), dc = std::chrono::duration<double>(t2 - t1).count();
    NSMutableDictionary* d = [@{@"done": @YES, @"prompt_toks": @(ids.size()), @"tokens": @(std::max(0, n - 1)),
                                @"prefill_ms": @(pf * 1000), @"prefill_tps": @(ids.size() / std::max(pf, 1e-9)),
                                @"decode_tps": @(n > 1 ? (n - 1) / std::max(dc, 1e-9) : 0.0), @"reused": @(start)} mutableCopy];
    if (vision_ms > 0) d[@"vision_ms"] = @(vision_ms);
    if (cancelled) d[@"cancelled"] = @YES;
    emit_json(d);
}

// Single-file KISI: when the file's folder has no tokenizer.json, the files embedded in the .kisi4 (tokenizer, chat
// template, configs; checked against their SHA-256 by the reader, C02/C03) are written once to
// ~/.cache/bihaba-serve/kisi/<key>/ and that folder becomes model_dir, so the server needs nothing next to the file.
// Same scheme as engines/bihaba: <key> = SHA-256 over embedded names and digests; folder 0700, files 0600, written to
// a temporary folder and renamed, so a crash never leaves a half folder.
static std::string kisi_files_dir(const std::string& path, std::string& why) {
    const size_t sl = path.rfind('/');
    const std::string folder = sl == std::string::npos ? "." : path.substr(0, sl);
    struct stat st{};
    if (::stat((folder + "/tokenizer.json").c_str(), &st) == 0) return folder;           // the folder wins
    const auto& fs = g_kisi->embedded_files();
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
    if (::stat((dir + "/tokenizer.json").c_str(), &st) == 0) return dir;                // already extracted
    char tmpl[1024]; snprintf(tmpl, sizeof tmpl, "%s/.tmp-%s-XXXXXX", root.c_str(), key.c_str());
    if (!mkdtemp(tmpl)) { why = "tidak bisa membuat folder sementara di " + root; return ""; }
    const std::string tmp = tmpl;
    for (const auto& f : fs) {
        const std::string fp = tmp + "/" + f.name;
        const int fd = ::open(fp.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
        if (fd < 0) { why = "gagal menulis " + fp; return ""; }
        const uint8_t* src = g_kisi->file_data(f);
        uint64_t done = 0;
        while (done < f.bytes) {
            const ssize_t w = ::write(fd, src + done, size_t(std::min<uint64_t>(f.bytes - done, 1u << 20)));
            if (w <= 0) { ::close(fd); why = "gagal menulis " + fp; return ""; }
            done += uint64_t(w);
        }
        ::close(fd);
    }
    if (::rename(tmp.c_str(), dir.c_str()) != 0) {     // another process won the race: use its folder, drop ours
        for (const auto& f : fs) ::unlink((tmp + "/" + f.name).c_str());
        ::rmdir(tmp.c_str());
        if (::stat((dir + "/tokenizer.json").c_str(), &st) != 0) { why = "gagal memindah " + tmp; return ""; }
    }
    return dir;
}

static int run_daemon(Engine& e, const std::string& dir) {
    signal(SIGUSR1, on_cancel);
    if (const char* sv = getenv("BIHABA_INK_SESI")) g_sess.on = strcmp(sv, "0") != 0;
    {   // warm-up before "ready": the first request would otherwise pay for a cold GPU (869 vs ~450 ms on 23 tokens)
        const int w[8] = {200002, 200004, 200010, 200000, 200004, 200010, 200001, 200004};
        prefill(e, w, 8, 0, false);
        forward(e, w[7], 8, false);
        for (auto& v : e.visits) for (auto& st : v.st) memset(st.contents, 0, st.length);
    }
    std::string mdir = dir;
    if (g_kisi) {
        std::string why;
        mdir = kisi_files_dir(dir, why);
        if (mdir.empty()) die("KISI: tokenizer dan template tidak bisa disiapkan: " + why);
    }
    emit_json(@{@"ready": @YES, @"arch": @"inkling2_loop", @"model_dir": [NSString stringWithUTF8String:mdir.c_str()],
                @"max_seq": @(e.max_seq), @"vision": @(e.vision), @"cancel": @YES});
    // KISI without copy: pages not yet in RAM are read from the SSD on first use (an expert when first routed). After
    // "ready" one low-QoS thread touches every page once, as engines/bihaba does. BIHABA_PREFETCH=0 turns it off.
    if (g_kisi && !g_awal && (!getenv("BIHABA_PREFETCH") || strcmp(getenv("BIHABA_PREFETCH"), "0") != 0)) {
        const uint8_t* base = g_kisi->base(); const size_t n = (size_t)g_kisi->size();
        std::thread([base, n] {
            pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
            const auto t0 = std::chrono::steady_clock::now();
            const size_t pg = size_t(getpagesize());
            volatile uint8_t sink = 0;
            for (size_t o = 0; o < n; o += pg) sink ^= base[o];
            (void)sink;
            fprintf(stderr, "▸ prefetch: %.1f GB bobot di RAM (%.1f s)\n", n / 1e9,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }).detach();
    }
    std::string line;
    while (std::getline(std::cin, line)) {
        @autoreleasepool {
            if (line.empty()) continue;
            NSData* data = [NSData dataWithBytes:line.data() length:line.size()];
            id q = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
            if (![q isKindOfClass:[NSDictionary class]]) { emit_json(@{@"done": @YES, @"error": @"JSON tidak sah"}); continue; }
            NSString* cmd = q[@"cmd"];
            if ([cmd isEqualToString:@"clear_state"]) {
                g_sess.live_ok = g_sess.snap_ok = false;
                emit_json(@{@"cleared": @YES});
                continue;
            }
            if ([cmd isEqualToString:@"bake"]) { emit_json(@{@"baked": @NO, @"error": @"belum didukung engine inkling"}); continue; }
            daemon_request(e, q);
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 2) die("pakai: bihaba-inkling MODEL_DIR --ids \"1 2 3\" [--n 64] [--max-seq N] [--dump OUT]");
        std::string dir = argv[1], dump_path;
        std::vector<int> ids;
        int n = 64;
        bool warm = false;   // --panas: one untimed prefill first (GPU warm-up), then state reset
        std::vector<std::string> gambar;   // --gambar PATH (repeatable): images for the image tokens, in order
        std::string dump_vision;           // --dump-vision OUT: ViT internals of the first image (debug)
        bool only_vision = false;          // --hanya-vision: encode the images (with --panas: twice) and stop
        bool uji = false;                  // --uji-vattn: attention kernel test on random data, then stop
        bool uji_q = false;                // --uji-qmm: dense product kernels of layer 0 per chunk size, then stop
        bool uji_m = false;                // --uji-moe: prefill MoE of layers 0 and 20 per chunk size, then stop
        bool daemon = false;               // --daemon: NDJSON protocol of bihaba-serve on stdin/stdout
        Engine e;
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() -> std::string { if (i + 1 >= argc) die("nilai hilang untuk " + a); return argv[++i]; };
            if (a == "--ids" || a == "--ids-file") {
                std::string s = next();
                if (a == "--ids-file") {
                    NSString* c = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:s.c_str()]
                                                            encoding:NSUTF8StringEncoding error:nil];
                    if (!c) die("tidak bisa membaca " + s);
                    s = [c UTF8String];
                }
                for (char* p = &s[0]; *p;) { char* q; long v = strtol(p, &q, 10); if (q == p) { ++p; continue; } ids.push_back((int)v); p = q; }
            } else if (a == "--n") n = atoi(next().c_str());
            else if (a == "--max-seq") e.max_seq = (uint32_t)atoi(next().c_str());
            else if (a == "--dump") dump_path = next();
            else if (a == "--panas") warm = true;
            else if (a == "--gambar") gambar.push_back(next());
            else if (a == "--dump-vision") dump_vision = next();
            else if (a == "--hanya-vision") only_vision = true;
            else if (a == "--uji-vattn") uji = true;
            else if (a == "--uji-qmm") uji_q = true;
            else if (a == "--uji-moe") uji_m = true;
            else if (a == "--daemon") daemon = true;
            else if (a == "--rep-penalty" || a == "--spec" || a == "--prefill-chunk" || a == "--top-k" || a == "--state" ||
                     a == "--card" || a == "--merge") next();   // flags of the server's other engines: not used here
            else die("argumen tidak dikenal: " + a);
        }
        if (ids.empty() && !only_vision && !uji && !uji_q && !uji_m && !daemon) die("tidak ada token masukan (--ids)");
        if (const char* dv = getenv("BIHABA_INK_DUMP_VISIT")) e.dump_visit = atoi(dv);
        if (const char* ol = getenv("BIHABA_INK_LAMA")) {
            std::string s = ol; size_t a = 0;
            while (a <= s.size()) { size_t b = s.find(',', a); if (b == std::string::npos) b = s.size();
                if (b > a) g_old.insert(s.substr(a, b - a)); a = b + 1; }
        }
        if (const char* qt = getenv("BIHABA_INK_QT")) g_qt = (uint32_t)atoi(qt);
        if (const char* qk = getenv("BIHABA_INK_QK")) g_qk = (uint32_t)atoi(qk);
        if (const char* md = getenv("BIHABA_INK_MOED")) g_moed = atoi(md);
        if (const char* ct = getenv("BIHABA_INK_CUT")) g_cut = (uint32_t)std::max(1, atoi(ct));
        if (const char* sk = getenv("BIHABA_INK_SKIP")) {
            std::string s = sk; size_t a = 0;
            while (a <= s.size()) { size_t b = s.find(',', a); if (b == std::string::npos) b = s.size();
                if (b > a) g_skip.insert(s.substr(a, b - a)); a = b + 1; }
        }
        if (daemon && is_kisi(dir)) { open_kisi(dir); early_read_start(dir); }
        e.dev = MTLCreateSystemDefaultDevice();
        e.q = [e.dev newCommandQueue];
        if (getenv("BIHABA_INK_WAKTU")) {
            g_time_dec = strcmp(getenv("BIHABA_INK_WAKTU"), "dec") == 0;
            if (![e.dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) die("GPU tanpa timestamp per encoder");
            id<MTLCounterSet> ts = nil;
            for (id<MTLCounterSet> cs in e.dev.counterSets)
                if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) ts = cs;
            if (!ts) die("GPU tanpa counter timestamp");
            g_time = new Timing;
            g_time->desc = [MTLCounterSampleBufferDescriptor new];
            g_time->desc.counterSet = ts; g_time->desc.storageMode = MTLStorageModeShared;
            g_time->sbs = [NSMutableArray array];
            NSError* er = nil;
            for (uint32_t n = 4096; n >= 64 && g_time->per == 0; n /= 2) {   // largest size the device accepts
                g_time->desc.sampleCount = n;
                id<MTLCounterSampleBuffer> sb = [e.dev newCounterSampleBufferWithDescriptor:g_time->desc error:&er];
                if (sb) { g_time->per = n; [g_time->sbs addObject:sb]; }
            }
            if (!g_time->per)
                die(std::string("counter sample buffer gagal: ") + (er ? [[er description] UTF8String] : "?"));
            fprintf(stderr, "▸ waktu: %u sampel per buffer\n", g_time->per);
        }
        // kernels
        const char* sd = getenv("BIHABA_SHADER_DIR");
        std::string kpath = std::string(sd ? sd : "build") + "/inkling_kernels.metal";
        NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:kpath.c_str()]
                                                  encoding:NSUTF8StringEncoding error:nil];
        if (!src) die("kernel tidak ditemukan: " + kpath);
        NSError* err = nil;
        MTLCompileOptions* co = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) co.mathMode = MTLMathModeSafe;
        else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            co.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        id<MTLLibrary> lib = [e.dev newLibraryWithSource:src options:co error:&err];
        if (!lib) die(std::string("kompilasi kernel: ") + [[err description] UTF8String]);
        for (NSString* fn in [lib functionNames]) {
            id<MTLComputePipelineState> p = [e.dev newComputePipelineStateWithFunction:[lib newFunctionWithName:fn] error:&err];
            if (!p) die(std::string("pipeline ") + [fn UTF8String]);
            e.ps[[fn UTF8String]] = p;
        }
        if (uji) { uji_vattn(e); return 0; }
        auto t0 = std::chrono::steady_clock::now();
        init(e, dir);
        auto t1 = std::chrono::steady_clock::now();
        fprintf(stderr, "▸ dimuat dalam %.1f s; %zu kunjungan lapis\n",
                std::chrono::duration<double>(t1 - t0).count(), e.visits.size());
        {   // phys_footprint = memory this process owns (file pages mapped without copy are not counted)
            task_vm_info_data_t vi{}; mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
            if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vi, &cnt) == KERN_SUCCESS)
                fprintf(stderr, "▸ memori proses (phys_footprint): %.2f GB\n", vi.phys_footprint / 1e9);
        }
        if (daemon) return run_daemon(e, dir);
        if (uji_q) { uji_qmm(e); return 0; }
        if (uji_m) { uji_moe(e); return 0; }
        if (only_vision) {
            if (!e.vision || gambar.empty()) die("--hanya-vision butuh --gambar dan model dengan vision_tower");
            const uint32_t P = e.patch * e.merge;
            for (auto& g : gambar) {
                RgbImage im = load_rgb(g);
                const uint32_t cnt = ((im.h + P - 1) / P) * ((im.w + P - 1) / P);
                e.feat = fbuf(e, (size_t)cnt * e.D);
                uint32_t c = 0;
                if (warm) vision_encode(e, im, 0, &c, nullptr, nullptr);
                FILE* vf = dump_vision.empty() ? nullptr : fopen(dump_vision.c_str(), "wb");
                vision_encode(e, im, 0, &c, vf, nullptr);
                if (vf) fclose(vf);
            }
            return 0;
        }
        if (ids.size() + n > e.max_seq) die("prompt + n melebihi --max-seq");
        if (!gambar.empty()) {
            if (!e.vision) die("model ini tanpa vision_tower");
            if (g_old.count("prefill")) die("gambar butuh prefill per potongan (tanpa BIHABA_INK_LAMA=prefill)");
            std::vector<RgbImage> ims;
            uint32_t total = 0;
            const uint32_t P = e.patch * e.merge;
            for (auto& g : gambar) {
                ims.push_back(load_rgb(g));
                total += ((ims.back().h + P - 1) / P) * ((ims.back().w + P - 1) / P);
            }
            e.fidx.assign(ids.size(), -1);
            uint32_t slots = 0;
            for (size_t i = 0; i < ids.size(); ++i) if ((uint32_t)ids[i] == e.img_token) e.fidx[i] = (int)slots++;
            if (slots != total)
                die("token gambar di prompt (" + std::to_string(slots) + ") tidak sama dengan fitur gambar (" +
                    std::to_string(total) + ")");
            e.feat = fbuf(e, (size_t)total * e.D);
            FILE* vf = dump_vision.empty() ? nullptr : fopen(dump_vision.c_str(), "wb");
            FILE* vf0 = dump_vision.empty() ? nullptr : fopen((dump_vision + ".l0").c_str(), "wb");
            uint32_t at = 0;
            for (size_t i = 0; i < ims.size(); ++i) {
                uint32_t c = 0;
                vision_encode(e, ims[i], at, &c, i == 0 ? vf : nullptr, i == 0 ? vf0 : nullptr);
                at += c;
            }
            if (vf) fclose(vf);
            if (vf0) fclose(vf0);
        }
        FILE* df = dump_path.empty() ? nullptr : fopen(dump_path.c_str(), "wb");
        int tok = 0;
        if (warm) {
            prefill(e, ids.data(), (uint32_t)std::min<size_t>(TMAX, ids.size()), 0, false);
            for (auto& v : e.visits) for (auto& st : v.st) memset(st.contents, 0, st.length);
        }
        auto tp = std::chrono::steady_clock::now();
        // BIHABA_INK_LAMA=prefill: prompt token by token through forward() (comparison)
        const bool satu = g_old.count("prefill") > 0;
        FILE* inf = (df && e.dump_visit >= 0) ? fopen((dump_path + ".inner").c_str(), "wb") : nullptr;
        if (df && !satu) {
            e.b.dump = fbuf(e, (size_t)TMAX * (e.visits.size() + 1) * e.D);
            e.b.inner = fbuf(e, (size_t)TMAX * e.inner_len);
        }
        if (satu) {
            for (size_t i = 0; i < ids.size(); ++i) {
                forward(e, ids[i], (uint32_t)i, df != nullptr);
                if (df) fwrite(e.dump.contents, 4, (e.visits.size() + 1) * e.D, df);
                if (inf) fwrite(e.inner.contents, 4, e.inner_len, inf);
            }
        } else {
            for (size_t i = 0; i < ids.size(); i += TMAX) {
                const uint32_t T = (uint32_t)std::min<size_t>(TMAX, ids.size() - i);
                prefill(e, ids.data() + i, T, (uint32_t)i, df != nullptr);
                if (df) fwrite(e.b.dump.contents, 4, (size_t)T * (e.visits.size() + 1) * e.D, df);
                if (inf) fwrite(e.b.inner.contents, 4, (size_t)T * e.inner_len, inf);
            }
        }
        if (inf) fclose(inf);
        tok = argmax(e);
        if (df) fclose(df);
        auto td = std::chrono::steady_clock::now();
        std::vector<int> out{tok};
        for (int i = 1; i < n; ++i) {
            forward(e, tok, (uint32_t)(ids.size() + i - 1), false);
            tok = argmax(e);
            out.push_back(tok);
        }
        auto te = std::chrono::steady_clock::now();
        const double pf = std::chrono::duration<double>(td - tp).count();
        const double dc = std::chrono::duration<double>(te - td).count();
        printf("▸ inkling ids:");
        for (int t : out) printf(" %d", t);
        printf("\n");
        fprintf(stderr, "▸ prompt %zu token dalam %.3f s (%.1f tok/s, %s); decode %d token, %.1f tok/s\n",
                ids.size(), pf, ids.size() / pf, satu ? "satu per satu" : "per potongan", n - 1, n > 1 ? (n - 1) / dc : 0.0);
    }
    return 0;
}
