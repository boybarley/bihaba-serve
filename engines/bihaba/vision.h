// bihaba-serve — vision Qwen3.5 / Qwen3.5-MoE, tahap V1: preprocessing gambar (Created by Boy Barley, Bihaba — Team Pasai Aceh)
//
// Meniru Qwen2VLImageProcessorFast (preprocessor_config.json model) tanpa dependensi luar:
//   1. decode JPEG/PNG/HEIC/... lewat ImageIO + CoreGraphics bawaan macOS → RGB 8-bit
//   2. smart_resize: sisi dibulatkan ke kelipatan factor = patch × merge (32), total piksel dijepit [min_px, max_px]
//   3. normalisasi (v − mean·255) / (std·255) — bentuk gabungan rescale+normalize seperti processor "fast"
//   4. patchify: frame diulang temporal_patch_size kali, lalu disusun
//        (grid_t, gh/m, gw/m, m, m, C, T, P, P) → [N, C·T·P·P]
//      urutan token = blok merge 2×2 berurutan (sama dengan rot_pos_emb / fast_pos_embed_interpolate di ViT).
// Catatan: bila ukuran gambar sudah kelipatan 32 dan dalam batas, tidak ada resize → hasil sama persis dengan acuan.
// Bila perlu resize, interpolasi CoreGraphics ≠ bicubic torchvision → beda kecil per piksel (diterima; dicatat).
#pragma once
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>
#include <cmath>
#include <string>
#include <vector>

struct VisionPreCfg {
    int patch = 16, temporal = 2, merge = 2;
    long min_px = 65536, max_px = 16777216;
    float mean[3] = {0.5f, 0.5f, 0.5f}, stdv[3] = {0.5f, 0.5f, 0.5f};
};

struct VisionPreOut {
    int grid_t = 0, grid_h = 0, grid_w = 0;   // dalam satuan patch
    int width = 0, height = 0;                // ukuran setelah smart_resize
    int src_w = 0, src_h = 0;
    std::vector<float> pix;                   // [grid_t·grid_h·grid_w, 3·temporal·patch·patch]
};

// Qwen2-VL smart_resize (HF): hasil kelipatan factor, rasio aspek kira-kira tetap.
inline void vision_smart_resize(int h, int w, int factor, long min_px, long max_px, int& oh, int& ow) {
    long hb = std::max<long>(factor, std::lround(double(h) / factor) * factor);
    long wb = std::max<long>(factor, std::lround(double(w) / factor) * factor);
    if (hb * wb > max_px) {
        const double beta = std::sqrt(double(h) * double(w) / double(max_px));
        hb = std::max<long>(factor, long(std::floor(double(h) / beta / factor)) * factor);
        wb = std::max<long>(factor, long(std::floor(double(w) / beta / factor)) * factor);
    } else if (hb * wb < min_px) {
        const double beta = std::sqrt(double(min_px) / (double(h) * double(w)));
        hb = long(std::ceil(double(h) * beta / factor)) * factor;
        wb = long(std::ceil(double(w) * beta / factor)) * factor;
    }
    oh = int(hb); ow = int(wb);
}

// Baca preprocessor_config.json bila ada (mean/std/patch/merge/min/max piksel).
inline void vision_read_cfg(const std::string& model_dir, VisionPreCfg& c) {
    @autoreleasepool {
        NSString* p = [NSString stringWithUTF8String:(model_dir + "/preprocessor_config.json").c_str()];
        NSData* d = [NSData dataWithContentsOfFile:p];
        if (!d) return;
        NSDictionary* j = [NSJSONSerialization JSONObjectWithData:d options:0 error:nil];
        if (![j isKindOfClass:[NSDictionary class]]) return;
        if (NSNumber* v = j[@"patch_size"]) c.patch = v.intValue;
        if (NSNumber* v = j[@"temporal_patch_size"]) c.temporal = v.intValue;
        if (NSNumber* v = j[@"merge_size"]) c.merge = v.intValue;
        if (NSDictionary* sz = j[@"size"]) {
            if (NSNumber* v = sz[@"shortest_edge"]) c.min_px = v.longValue;
            if (NSNumber* v = sz[@"longest_edge"]) c.max_px = v.longValue;
        }
        if (NSNumber* v = j[@"min_pixels"]) c.min_px = v.longValue;
        if (NSNumber* v = j[@"max_pixels"]) c.max_px = v.longValue;
        NSArray* m = j[@"image_mean"]; NSArray* s = j[@"image_std"];
        for (int i = 0; i < 3; ++i) {
            if (m.count == 3) c.mean[i] = [m[i] floatValue];
            if (s.count == 3) c.stdv[i] = [s[i] floatValue];
        }
    }
}

// Decode + resize ke RGBA8 (alpha dibuang seperti PIL .convert("RGB")). false bila gagal.
inline bool vision_decode_rgb(const std::string& path, const VisionPreCfg& c, VisionPreOut& o, std::vector<uint8_t>& rgb,
                              std::string& err) {
    @autoreleasepool {
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
        if (!src) { err = "gambar tidak bisa dibuka: " + path; return false; }
        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
        CFRelease(src);
        if (!img) { err = "format gambar tidak didukung: " + path; return false; }
        o.src_w = int(CGImageGetWidth(img)); o.src_h = int(CGImageGetHeight(img));
        vision_smart_resize(o.src_h, o.src_w, c.patch * c.merge, c.min_px, c.max_px, o.height, o.width);
        const int W = o.width, H = o.height;
        std::vector<uint8_t> rgba(size_t(W) * size_t(H) * 4, 0);
        // Ruang warna gambar itu sendiri (bila RGB) → tidak ada konversi profil warna, sama dengan PIL.
        CGColorSpaceRef cs = CGImageGetColorSpace(img);
        const bool rgb_cs = cs && CGColorSpaceGetModel(cs) == kCGColorSpaceModelRGB;
        CGColorSpaceRef use_cs = rgb_cs ? CGColorSpaceRetain(cs) : CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGContextRef ctx = CGBitmapContextCreate(rgba.data(), size_t(W), size_t(H), 8, size_t(W) * 4, use_cs,
                                                 kCGImageAlphaNoneSkipLast | kCGBitmapByteOrder32Big);
        CGColorSpaceRelease(use_cs);
        if (!ctx) { CGImageRelease(img); err = "CGBitmapContextCreate gagal"; return false; }
        CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
        CGContextDrawImage(ctx, CGRectMake(0, 0, W, H), img);
        CGContextRelease(ctx);
        CGImageRelease(img);
        rgb.resize(size_t(W) * size_t(H) * 3);
        for (size_t i = 0, n = size_t(W) * size_t(H); i < n; ++i) {
            rgb[i * 3 + 0] = rgba[i * 4 + 0]; rgb[i * 3 + 1] = rgba[i * 4 + 1]; rgb[i * 3 + 2] = rgba[i * 4 + 2];
        }
        return true;
    }
}

inline bool vision_preprocess(const std::string& path, const VisionPreCfg& c, VisionPreOut& o, std::string& err) {
    std::vector<uint8_t> rgb;
    if (!vision_decode_rgb(path, c, o, rgb, err)) return false;
    const int P = c.patch, T = c.temporal, m = c.merge, W = o.width, H = o.height;
    o.grid_t = 1; o.grid_h = H / P; o.grid_w = W / P;
    const int gh = o.grid_h, gw = o.grid_w, D = 3 * T * P * P;
    o.pix.assign(size_t(gh) * size_t(gw) * size_t(D), 0.0f);
    float sub[3], div[3];
    for (int ch = 0; ch < 3; ++ch) { sub[ch] = c.mean[ch] * 255.0f; div[ch] = c.stdv[ch] * 255.0f; }
    size_t n = 0;
    for (int bh = 0; bh < gh / m; ++bh)
    for (int bw = 0; bw < gw / m; ++bw)
    for (int iy = 0; iy < m; ++iy)
    for (int ix = 0; ix < m; ++ix, ++n) {
        const int py = bh * m + iy, px = bw * m + ix;
        float* dst = o.pix.data() + n * size_t(D);
        for (int ch = 0; ch < 3; ++ch)
        for (int t = 0; t < T; ++t)            // satu gambar → frame yang sama diulang T kali
        for (int y = 0; y < P; ++y)
        for (int x = 0; x < P; ++x) {
            const uint8_t v = rgb[(size_t(py * P + y) * size_t(W) + size_t(px * P + x)) * 3 + size_t(ch)];
            dst[((ch * T + t) * P + y) * P + x] = (float(v) - sub[ch]) / div[ch];
        }
    }
    return true;
}

// ═══════════════════════════════ V2: vision tower (ViT 27 blok + merger) di Metal ═══════════════════════════════
// Komponen terpisah dari engine teks: memuat bobot vision sendiri (bf16 → fp16), kernel dari bihaba_vision.metal.
// Dipanggil hanya bila ada gambar → jalur teks tidak berubah sama sekali.
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <unordered_map>
#include <memory>

struct VisionTower {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    std::string err;
    int depth = 0, hid = 0, heads = 0, hd = 0, inter = 0, out_hidden = 0, npos = 0, side = 0;
    int patch = 16, temporal = 2, merge = 2, inch = 3;
    id<MTLComputePipelineState> pso_gemm[6] = {nil, nil, nil, nil, nil, nil}, pso_ln = nil, pso_rope = nil, pso_sm = nil;
    // 1.7.6.dev15 jalur cepat: GEMM ubin 64 + atensi gabungan (BIHABA_VIS_FAST=0 → jalur V2)
    id<MTLComputePipelineState> pso_g64[4] = {nil, nil, nil, nil}, pso_rope_f = nil, pso_flash = nil;
    bool fast = true;
    bool freg = true;               // atensi: softmax di register (vis_flash_r); BIHABA_VIS_FREG=0 → vis_flash
    id<MTLComputePipelineState> pso_g128[4] = {nil, nil, nil, nil};
    bool g128 = true;               // GEMM ubin 128 token (default sejak dev21); BIHABA_VIS_G128=0 → vis_gemm64
    id<MTLComputePipelineState> pso_gk16[4] = {nil, nil, nil, nil};
    bool gk16 = true;               // 1.8.3.dev3: ubin 64×64, langkah K 16, TG 6 KB (pola steel MLX); default sejak dev4
                                    // (448² 204 → 185 ms, 1024×768 815 → 753, identik bit); BIHABA_VIS_GK16=0 → ubin 128
    int gpf = 1;                    // GEMM: prefetch register ubin K berikutnya (default sejak dev19); BIHABA_VIS_GPF=0 → tanpa
    bool prof = false;              // BIHABA_VIS_PROF=1: waktu GPU per jenis operasi (tiap operasi command buffer sendiri)
    struct Blk { id<MTLBuffer> qkv_w, qkv_b, proj_w, proj_b, fc1_w, fc1_b, fc2_w, fc2_b, n1_w, n1_b, n2_w, n2_b; };
    std::vector<Blk> blk;
    id<MTLBuffer> pe_w = nil, pe_b = nil, m_nw = nil, m_nb = nil, m_fc1w = nil, m_fc1b = nil, m_fc2w = nil, m_fc2b = nil;
    std::vector<float> pos_embed;   // [npos, hid]
    double load_ms = 0.0;

    struct VShard { void* map = nullptr; size_t len = 0; uint64_t data_off = 0; NSDictionary* header = nil; };
    std::vector<VShard> shards;
    std::unordered_map<std::string, int> shard_of;
    NSDictionary* wmap = nil;
    std::string dir, pfx;
    // Bihaba engine: the vision tower from a .kisi4 (tensors visual.*, source bytes, layer −1). A tensor with more
    // than 4 dimensions is stored flat [d0, rest]; its source shape is in the provenance card ("visi" → "reshaped").
    const kisi::File* kfile = nullptr;
    std::unordered_map<std::string, std::vector<int64_t>> kshape;

    ~VisionTower() { for (auto& s : shards) if (s.map) munmap(s.map, s.len); }

    static std::string find_shader() {
        auto exists = [](const std::string& p) { struct stat st; return stat(p.c_str(), &st) == 0; };
        if (const char* e = getenv("BIHABA_SHADER_DIR")) {
            const std::string p = std::string(e) + "/bihaba_vision.metal"; if (exists(p)) return p;
        }
        NSString* exe = [[NSBundle mainBundle] executablePath];
        if (exe) {
            const std::string d = [[exe stringByDeletingLastPathComponent] UTF8String];
            for (const std::string& p : {d + "/bihaba_vision.metal", d + "/../share/bihaba-serve/bihaba_vision.metal"})
                if (exists(p)) return p;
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
        VShard s; s.len = size_t(st.st_size);
        s.map = mmap(nullptr, s.len, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (s.map == MAP_FAILED) { s.map = nullptr; err = "mmap gagal: " + path; return -1; }
        uint64_t hlen = 0; memcpy(&hlen, s.map, 8);
        s.data_off = 8 + hlen;
        NSData* hd_ = [NSData dataWithBytesNoCopy:(uint8_t*)s.map + 8 length:hlen freeWhenDone:NO];
        s.header = [NSJSONSerialization JSONObjectWithData:hd_ options:0 error:nil];
        if (!s.header) { err = "header safetensors rusak: " + path; return -1; }
        shards.push_back(s);
        shard_of[fn] = int(shards.size()) - 1;
        return int(shards.size()) - 1;
    }
    bool has(const std::string& k) const {
        if (kfile) return kfile->find(k) != nullptr;
        return wmap[[NSString stringWithUTF8String:k.c_str()]] != nil;
    }

    bool read_f32_kisi(const std::string& key, std::vector<float>& out, std::vector<int64_t>& shape) {
        const std::string nm = pfx + key;
        const kisi::Tensor* t = kfile->find(nm);
        if (!t) { err = "tensor tidak ada: " + nm; return false; }
        shape.clear();
        auto it = kshape.find(nm);
        if (it != kshape.end()) shape = it->second;
        else for (uint32_t i = 0; i < t->ndim; ++i) shape.push_back(int64_t(t->shape[i]));
        size_t n = 1; for (int64_t d : shape) n *= size_t(d);
        if (n != size_t(t->numel())) { err = nm + ": bentuk di kartu asal-usul tidak cocok dengan tensor"; return false; }
        out.resize(n);
        const uint8_t* p = t->data;
        if (t->dtype == kisi::BF16)     { const uint16_t* q = (const uint16_t*)p; for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(q[i]); }
        else if (t->dtype == kisi::F16) { const uint16_t* q = (const uint16_t*)p; for (size_t i = 0; i < n; ++i) out[i] = f16_bits_to_f32(q[i]); }
        else if (t->dtype == kisi::F32) { memcpy(out.data(), p, n * 4); }
        else { err = std::string("dtype ") + kisi::dtype_name(t->dtype) + " belum didukung untuk " + nm; return false; }
        return true;
    }

    // Baca tensor apa pun (BF16/F16/F32) sebagai float; shape dikembalikan.
    bool read_f32(const std::string& key, std::vector<float>& out, std::vector<int64_t>& shape) {
        if (kfile) return read_f32_kisi(key, out, shape);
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
        if (dt == "BF16")     { const uint16_t* q = (const uint16_t*)p; for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(q[i]); }
        else if (dt == "F16") { const uint16_t* q = (const uint16_t*)p; for (size_t i = 0; i < n; ++i) out[i] = f16_bits_to_f32(q[i]); }
        else if (dt == "F32") { memcpy(out.data(), p, n * 4); }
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

    // kf != nullptr: weights from that .kisi4; model_dir is then the folder of its embedded files (config.json).
    bool load(const std::string& model_dir, id<MTLDevice> d, const kisi::File* kf = nullptr) {
        auto t0 = std::chrono::high_resolution_clock::now();
        dev = d; dir = model_dir; kfile = kf;
        queue = [dev newCommandQueue];
        @autoreleasepool {
            NSData* cd = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:(dir + "/config.json").c_str()]];
            NSDictionary* cfg = cd ? [NSJSONSerialization JSONObjectWithData:cd options:0 error:nil] : nil;
            NSDictionary* vc = cfg[@"vision_config"];
            if (!vc) { err = "model tidak punya vision_config"; return false; }
            depth = [vc[@"depth"] intValue]; hid = [vc[@"hidden_size"] intValue]; heads = [vc[@"num_heads"] intValue];
            inter = [vc[@"intermediate_size"] intValue]; out_hidden = [vc[@"out_hidden_size"] intValue];
            npos = [vc[@"num_position_embeddings"] intValue]; side = int(std::lround(std::sqrt(double(npos))));
            if (vc[@"patch_size"]) patch = [vc[@"patch_size"] intValue];
            if (vc[@"temporal_patch_size"]) temporal = [vc[@"temporal_patch_size"] intValue];
            if (vc[@"spatial_merge_size"]) merge = [vc[@"spatial_merge_size"] intValue];
            if (vc[@"in_channels"]) inch = [vc[@"in_channels"] intValue];
            hd = hid / heads;
            if (NSArray* ds = vc[@"deepstack_visual_indexes"]) if (ds.count > 0) { err = "deepstack belum didukung"; return false; }
            if (hd % 2 != 0) { err = "head_dim ganjil"; return false; }

            NSData* id_ = kfile ? nil : [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:(dir + "/model.safetensors.index.json").c_str()]];
            NSDictionary* idx = id_ ? [NSJSONSerialization JSONObjectWithData:id_ options:0 error:nil] : nil;
            if (kfile) {
                const std::string& pj = kfile->provenance_json();
                kisi::JVal card;
                kisi::JParser jp(reinterpret_cast<const uint8_t*>(pj.data()), pj.size());
                if (!pj.empty() && jp.parse(card) && card.t == kisi::JVal::OBJ)
                    if (const kisi::JVal* vi = card.get("visi"); vi && vi->t == kisi::JVal::OBJ)
                        if (const kisi::JVal* rs = vi->get("reshaped"); rs && rs->t == kisi::JVal::OBJ)
                            for (const auto& kv : rs->o) {
                                if (kv.second.t != kisi::JVal::ARR) continue;
                                std::vector<int64_t> sh;
                                for (const kisi::JVal& x : kv.second.a) if (x.t == kisi::JVal::INT && x.i > 0) sh.push_back(x.i);
                                if (sh.size() == kv.second.a.size()) kshape[kv.first] = sh;
                            }
            } else if (idx) wmap = idx[@"weight_map"];
            else {
                if (open_shard("model.safetensors") < 0) return false;
                NSMutableDictionary* m = [NSMutableDictionary new];
                for (NSString* k in shards[0].header) if (![k isEqualToString:@"__metadata__"]) m[k] = @"model.safetensors";
                wmap = m;
            }
            for (const char* cand : {"model.vision_tower.", "vision_tower.", "model.visual.", "visual.", "model.language_model.visual."})
                if (has(std::string(cand) + "patch_embed.proj.weight")) { pfx = cand; break; }
            if (pfx.empty()) { err = "bobot vision tidak ditemukan di model"; return false; }

            // ── kernel ──
            const std::string sp = find_shader();
            if (sp.empty()) { err = "bihaba_vision.metal tidak ditemukan (BIHABA_SHADER_DIR)"; return false; }
            NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:sp.c_str()] encoding:NSUTF8StringEncoding error:nil];
            NSError* e = nil;
            MTLCompileOptions* opts = [MTLCompileOptions new];
            id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&e];
            if (!lib) { err = std::string("kompilasi bihaba_vision.metal gagal: ") + [[e localizedDescription] UTF8String]; return false; }
            for (int ep = 0; ep < 6; ++ep) {
                MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
                [fc setConstantValue:&ep type:MTLDataTypeInt atIndex:0];
                id<MTLFunction> f = [lib newFunctionWithName:@"vis_gemm" constantValues:fc error:&e];
                if (!f) { err = "vis_gemm tidak ada"; return false; }
                pso_gemm[ep] = [dev newComputePipelineStateWithFunction:f error:&e];
                if (!pso_gemm[ep]) { err = "PSO vis_gemm gagal"; return false; }
            }
            auto mk = [&](NSString* n) -> id<MTLComputePipelineState> {
                id<MTLFunction> f = [lib newFunctionWithName:n];
                return f ? [dev newComputePipelineStateWithFunction:f error:nil] : nil;
            };
            pso_ln = mk(@"vis_layernorm"); pso_rope = mk(@"vis_rope_split"); pso_sm = mk(@"vis_softmax");
            if (!pso_ln || !pso_rope || !pso_sm) { err = "PSO vision gagal"; return false; }
            if (const char* fe = getenv("BIHABA_VIS_FAST")) fast = atoi(fe) != 0;
            if (const char* pe = getenv("BIHABA_VIS_PROF")) prof = atoi(pe) != 0;
            if (fast) {
                if (const char* g = getenv("BIHABA_VIS_GPF")) gpf = atoi(g) != 0 ? 1 : 0;
                for (int ep = 0; ep < 4 && fast; ++ep) {
                    MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
                    [fc setConstantValue:&ep type:MTLDataTypeInt atIndex:0];
                    [fc setConstantValue:&gpf type:MTLDataTypeInt atIndex:1];
                    id<MTLFunction> f = [lib newFunctionWithName:@"vis_gemm64" constantValues:fc error:&e];
                    pso_g64[ep] = f ? [dev newComputePipelineStateWithFunction:f error:&e] : nil;
                    if (!pso_g64[ep]) fast = false;
                }
                if (const char* g = getenv("BIHABA_VIS_G128")) g128 = atoi(g) != 0;
                if (const char* g = getenv("BIHABA_VIS_GK16")) gk16 = atoi(g) != 0;
                for (int ep = 0; ep < 4 && gk16; ++ep) {
                    MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
                    [fc setConstantValue:&ep type:MTLDataTypeInt atIndex:0];
                    [fc setConstantValue:&gpf type:MTLDataTypeInt atIndex:1];
                    id<MTLFunction> f = [lib newFunctionWithName:@"vis_gemm_k16" constantValues:fc error:&e];
                    pso_gk16[ep] = f ? [dev newComputePipelineStateWithFunction:f error:&e] : nil;
                    if (!pso_gk16[ep]) gk16 = false;
                }
                for (int ep = 0; ep < 4 && g128; ++ep) {
                    MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
                    [fc setConstantValue:&ep type:MTLDataTypeInt atIndex:0];
                    [fc setConstantValue:&gpf type:MTLDataTypeInt atIndex:1];
                    id<MTLFunction> f = [lib newFunctionWithName:@"vis_gemm128" constantValues:fc error:&e];
                    pso_g128[ep] = f ? [dev newComputePipelineStateWithFunction:f error:&e] : nil;
                    if (!pso_g128[ep]) g128 = false;
                    else if (int([pso_g128[ep] maxTotalThreadsPerThreadgroup]) < 256) {   // register terlalu banyak untuk 256 thread
                        fprintf(stderr, "vision: ubin GEMM 128 hanya %d thread/TG — memakai vis_gemm64\n",
                                int([pso_g128[ep] maxTotalThreadsPerThreadgroup]));
                        g128 = false;
                    }
                }
                pso_rope_f = mk(@"vis_rope_split_f");
                if (const char* q = getenv("BIHABA_VIS_FREG")) freg = atoi(q) != 0;
                pso_flash = mk([NSString stringWithFormat:(freg ? @"vis_flash_r_%d" : @"vis_flash_%d"), hid / heads]);   // 64 / 72 / 80
                if (!pso_rope_f || !pso_flash) fast = false;
                if (!fast) fprintf(stderr, "vision: jalur cepat tidak tersedia (head_dim %d) — memakai jalur V2\n", hid / heads);
            }

            // ── bobot ──
            const size_t H = size_t(hid), I = size_t(inter), Dp = size_t(inch) * temporal * patch * patch;
            {   // patch embed: susun ke [hid, C·T·P·P] (urutan masukan patch C, T, P, P)
                std::vector<float> w; std::vector<int64_t> sh;
                if (!read_f32("patch_embed.proj.weight", w, sh)) return false;
                if (w.size() != H * Dp || (sh.size() != 5 && sh.size() != 2)) { err = "patch_embed.proj.weight: bentuk tak terduga"; return false; }
                // Qwen4: Linear 2D [hid, C·T·P·P], kolom berurutan (C, T, P, P) seperti PyTorch (mlx-lm qwen4_exp/vision.py)
                std::vector<float> o(w.size());
                const bool ndhwc = sh.size() == 5 && sh[4] == inch;   // [hid, T, P, P, C] (MLX) vs [hid, C, T, P, P] (PyTorch)
                for (size_t oc = 0; oc < H; ++oc)
                for (int c = 0; c < inch; ++c) for (int t = 0; t < temporal; ++t)
                for (int y = 0; y < patch; ++y) for (int x = 0; x < patch; ++x) {
                    const size_t dst = oc * Dp + size_t(((c * temporal + t) * patch + y) * patch + x);
                    const size_t src = ndhwc ? oc * Dp + size_t(((t * patch + y) * patch + x) * inch + c) : dst;
                    o[dst] = w[src];
                }
                pe_w = half_buf(o);
            }
            if (!(pe_b = load_half("patch_embed.proj.bias", H))) return false;
            { std::vector<int64_t> sh; if (!read_f32("pos_embed.weight", pos_embed, sh)) return false; }
            blk.resize(size_t(depth));
            for (int l = 0; l < depth; ++l) {
                const std::string b = "blocks." + std::to_string(l) + ".";
                Blk& k = blk[size_t(l)];
                if (!(k.qkv_w = load_half(b + "attn.qkv.weight", 3 * H * H)) || !(k.qkv_b = load_half(b + "attn.qkv.bias", 3 * H)) ||
                    !(k.proj_w = load_half(b + "attn.proj.weight", H * H)) || !(k.proj_b = load_half(b + "attn.proj.bias", H)) ||
                    !(k.fc1_w = load_half(b + "mlp.linear_fc1.weight", I * H)) || !(k.fc1_b = load_half(b + "mlp.linear_fc1.bias", I)) ||
                    !(k.fc2_w = load_half(b + "mlp.linear_fc2.weight", H * I)) || !(k.fc2_b = load_half(b + "mlp.linear_fc2.bias", H)) ||
                    !(k.n1_w = load_half(b + "norm1.weight", H)) || !(k.n1_b = load_half(b + "norm1.bias", H)) ||
                    !(k.n2_w = load_half(b + "norm2.weight", H)) || !(k.n2_b = load_half(b + "norm2.bias", H))) return false;
            }
            const size_t MH = H * size_t(merge * merge);
            if (!(m_nw = load_half("merger.norm.weight", H)) || !(m_nb = load_half("merger.norm.bias", H)) ||
                !(m_fc1w = load_half("merger.linear_fc1.weight", MH * MH)) || !(m_fc1b = load_half("merger.linear_fc1.bias", MH)) ||
                !(m_fc2w = load_half("merger.linear_fc2.weight", size_t(out_hidden) * MH)) ||
                !(m_fc2b = load_half("merger.linear_fc2.bias", size_t(out_hidden)))) return false;
        }
        load_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        return true;
    }

    struct GemmP { int M, N, K, lda, ldw, ldc; long sA, sW, sC; float alpha; int has_bias; };
    void gemm(id<MTLComputeCommandEncoder> e, int epi, id<MTLBuffer> A, size_t aoff, id<MTLBuffer> W, id<MTLBuffer> bias,
              id<MTLBuffer> C, size_t coff, int M, int N, int K, int lda, int ldw, int ldc, float alpha = 1.0f, size_t woff = 0) {
        GemmP p{M, N, K, lda, ldw, ldc, 0, 0, 0, alpha, bias ? 1 : 0};
        if (fast && epi < 4) {
            const int vec = (lda % 4 == 0 && ldw % 4 == 0 && aoff % 8 == 0 && woff % 8 == 0) ? 1 : 0;
            const bool use128 = g128 && !gk16;
            [e setComputePipelineState:(gk16 ? pso_gk16[epi] : (use128 ? pso_g128[epi] : pso_g64[epi]))];
            [e setBuffer:A offset:aoff atIndex:0];
            [e setBuffer:W offset:woff atIndex:1];
            [e setBuffer:(bias ? bias : A) offset:0 atIndex:2];
            [e setBuffer:C offset:coff atIndex:3];
            [e setBuffer:C offset:coff atIndex:4];
            [e setBytes:&p length:sizeof(p) atIndex:5];
            [e setBytes:&vec length:sizeof(vec) atIndex:6];
            if (use128) [e dispatchThreadgroups:MTLSizeMake(NSUInteger((N + 63) / 64), NSUInteger((M + 127) / 128), 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            else      [e dispatchThreadgroups:MTLSizeMake(NSUInteger((N + 63) / 64), NSUInteger((M + 63) / 64), 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        [e setComputePipelineState:pso_gemm[epi]];
        [e setBuffer:A offset:aoff atIndex:0];
        [e setBuffer:W offset:woff atIndex:1];
        [e setBuffer:(bias ? bias : A) offset:0 atIndex:2];
        [e setBuffer:C offset:coff atIndex:3];
        [e setBuffer:C offset:coff atIndex:4];
        [e setBytes:&p length:sizeof(p) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(NSUInteger((N + 63) / 64), NSUInteger((M + 31) / 32), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    void layernorm(id<MTLComputeCommandEncoder> e, id<MTLBuffer> x, id<MTLBuffer> w, id<MTLBuffer> b, id<MTLBuffer> y, int rows, int D) {
        [e setComputePipelineState:pso_ln];
        [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:w offset:0 atIndex:1]; [e setBuffer:b offset:0 atIndex:2];
        [e setBuffer:y offset:0 atIndex:3]; [e setBytes:&D length:sizeof(D) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(NSUInteger(rows), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // in: hasil vision_preprocess (satu gambar, t = 1). out: [N/merge², out_hidden] float.
    bool run(const VisionPreOut& in, std::vector<float>& out, double* gpu_ms = nullptr) {
        const int N = in.grid_t * in.grid_h * in.grid_w, H = hid, I = inter, m2 = merge * merge, NM = N / m2, MH = H * m2;
        const int Dp = inch * temporal * patch * patch, half_d = hd / 2;
        if (in.grid_t != 1) { err = "video (grid_t > 1) belum didukung"; return false; }
        if (int(in.pix.size()) != N * Dp) { err = "ukuran pixel_values tidak sesuai config vision"; return false; }
        auto fbuf = [&](size_t n) { return [dev newBufferWithLength:std::max<size_t>(n * 4, 16) options:MTLResourceStorageModeShared]; };
        auto hbuf = [&](size_t n) { return [dev newBufferWithLength:std::max<size_t>(n * 2, 16) options:MTLResourceStorageModeShared]; };
        id<MTLBuffer> b_pix = hbuf(size_t(N) * Dp), b_hidden = fbuf(size_t(N) * H), b_ln = hbuf(size_t(N) * H);
        // jalur cepat: Q/K/V [heads, Np, hd] dengan Np = N dibulatkan ke 32, bantalan nol; tanpa S/P N×N
        const int Np = fast ? (N + 31) / 32 * 32 : N;
        id<MTLBuffer> b_qkv = fbuf(size_t(N) * 3 * H), b_Q = hbuf(size_t(Np) * H), b_K = hbuf(size_t(Np) * H), b_Vt = hbuf(size_t(Np) * H);
        if (fast) { memset([b_Q contents], 0, [b_Q length]); memset([b_K contents], 0, [b_K length]); memset([b_Vt contents], 0, [b_Vt length]); }
        id<MTLBuffer> b_S = fast ? nil : fbuf(size_t(N) * N), b_P = fast ? nil : hbuf(size_t(N) * N);
        id<MTLBuffer> b_O = hbuf(size_t(N) * H), b_H = hbuf(size_t(N) * I);
        id<MTLBuffer> b_M1 = hbuf(size_t(NM) * MH), b_out = fbuf(size_t(NM) * out_hidden);
        id<MTLBuffer> b_cos = fbuf(size_t(N) * half_d), b_sin = fbuf(size_t(N) * half_d);
        {   // piksel → half
            uint16_t* h = (uint16_t*)[b_pix contents];
            for (size_t i = 0; i < in.pix.size(); ++i) h[i] = f32_to_f16_bits(in.pix[i]);
        }
        // Embedding posisi: interpolasi bilinear grid side×side → (grid_h, grid_w), disusun ke urutan blok merge.
        // Ditulis langsung ke aliran residual; patch embed ditambahkan di atasnya (EPI 3).
        {
            float* hs = (float*)[b_hidden contents];
            const int gh = in.grid_h, gw = in.grid_w;
            auto lin = [&](int i, int n) { return n > 1 ? float(i) * (float(side - 1) / float(n - 1)) : 0.0f; };
            int n = 0;
            for (int bh = 0; bh < gh / merge; ++bh) for (int bw = 0; bw < gw / merge; ++bw)
            for (int iy = 0; iy < merge; ++iy) for (int ix = 0; ix < merge; ++ix, ++n) {
                const int py = bh * merge + iy, px = bw * merge + ix;
                const float fy = lin(py, gh), fx = lin(px, gw);
                const int y0 = int(fy), x0 = int(fx), y1 = std::min(y0 + 1, side - 1), x1 = std::min(x0 + 1, side - 1);
                const float dy = fy - float(y0), dx = fx - float(x0);
                const float w00 = (1 - dy) * (1 - dx), w01 = (1 - dy) * dx, w10 = dy * (1 - dx), w11 = dy * dx;
                const float* e00 = pos_embed.data() + size_t(y0 * side + x0) * H;
                const float* e01 = pos_embed.data() + size_t(y0 * side + x1) * H;
                const float* e10 = pos_embed.data() + size_t(y1 * side + x0) * H;
                const float* e11 = pos_embed.data() + size_t(y1 * side + x1) * H;
                float* dst = hs + size_t(n) * H;
                for (int c = 0; c < H; ++c) dst[c] = e00[c] * w00 + e01[c] * w01 + e10[c] * w10 + e11[c] * w11;
            }
            // RoPE 2D: inv_freq[j] = 10000^(−2j/(hd/2)), j < hd/4; sudut = [baris·inv_freq, kolom·inv_freq]
            float* cs = (float*)[b_cos contents]; float* sn = (float*)[b_sin contents];
            const int qd = half_d / 2;
            n = 0;
            for (int bh = 0; bh < gh / merge; ++bh) for (int bw = 0; bw < gw / merge; ++bw)
            for (int iy = 0; iy < merge; ++iy) for (int ix = 0; ix < merge; ++ix, ++n) {
                const float py = float(bh * merge + iy), px = float(bw * merge + ix);
                for (int j = 0; j < qd; ++j) {
                    const float inv = 1.0f / std::pow(10000.0f, float(2 * j) / float(half_d));
                    const float ar = py * inv, ac = px * inv;
                    cs[size_t(n) * half_d + j] = std::cos(ar);      sn[size_t(n) * half_d + j] = std::sin(ar);
                    cs[size_t(n) * half_d + qd + j] = std::cos(ac); sn[size_t(n) * half_d + qd + j] = std::sin(ac);
                }
            }
        }
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];   // serial: tiap dispatch menunggu yang sebelumnya
        // profil: potong command buffer setelah tiap operasi, jumlahkan waktu GPU per jenis
        static const char* pnames[] = {"patch", "layernorm", "qkv", "rope", "atensi", "proj", "fc1", "fc2", "merger"};
        double pms[9] = {0};
        auto cut = [&](int cat) {
            if (!prof) return;
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            pms[cat] += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            cb = [queue commandBuffer]; e = [cb computeCommandEncoder];
        };
        gemm(e, 3, b_pix, 0, pe_w, pe_b, b_hidden, 0, N, H, Dp, Dp, Dp, H); cut(0);
        const float scale = 1.0f / std::sqrt(float(hd));
        const int rp[4] = {N, heads, hd, half_d};
        for (int l = 0; l < depth; ++l) {
            const Blk& k = blk[size_t(l)];
            layernorm(e, b_hidden, k.n1_w, k.n1_b, b_ln, N, H); cut(1);
            gemm(e, 0, b_ln, 0, k.qkv_w, k.qkv_b, b_qkv, 0, N, 3 * H, H, H, H, 3 * H); cut(2);
            [e setComputePipelineState:(fast ? pso_rope_f : pso_rope)];
            [e setBuffer:b_qkv offset:0 atIndex:0]; [e setBuffer:b_cos offset:0 atIndex:1]; [e setBuffer:b_sin offset:0 atIndex:2];
            [e setBuffer:b_Q offset:0 atIndex:3]; [e setBuffer:b_K offset:0 atIndex:4]; [e setBuffer:b_Vt offset:0 atIndex:5];
            [e setBytes:rp length:sizeof(rp) atIndex:6];
            if (fast) [e setBytes:&Np length:sizeof(Np) atIndex:7];
            [e dispatchThreads:MTLSizeMake(NSUInteger(N * heads * half_d), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            cut(3);
            if (fast) {
                struct { int N, Np, ldo; float scale_log2; } ap{N, Np, H, scale * 1.4426950408889634f};
                [e setComputePipelineState:pso_flash];
                [e setBuffer:b_Q offset:0 atIndex:0]; [e setBuffer:b_K offset:0 atIndex:1]; [e setBuffer:b_Vt offset:0 atIndex:2];
                [e setBuffer:b_O offset:0 atIndex:3]; [e setBytes:&ap length:sizeof(ap) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(NSUInteger((N + 31) / 32), NSUInteger(heads), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            for (int h = 0; h < heads && !fast; ++h) {
                const size_t qo = size_t(h) * N * hd * 2;   // byte offset Q/K/Vt kepala h
                gemm(e, 4, b_Q, qo, b_K, nil, b_S, 0, N, N, hd, hd, hd, N, scale, qo);
                [e setComputePipelineState:pso_sm];
                [e setBuffer:b_S offset:0 atIndex:0]; [e setBuffer:b_P offset:0 atIndex:1]; [e setBytes:&N length:sizeof(N) atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake(NSUInteger(N), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                gemm(e, 5, b_P, 0, b_Vt, nil, b_O, size_t(h) * hd * 2, N, hd, N, N, N, H, 1.0f, qo);
            }
            cut(4);
            gemm(e, 3, b_O, 0, k.proj_w, k.proj_b, b_hidden, 0, N, H, H, H, H, H); cut(5);
            layernorm(e, b_hidden, k.n2_w, k.n2_b, b_ln, N, H); cut(1);
            gemm(e, 1, b_ln, 0, k.fc1_w, k.fc1_b, b_H, 0, N, I, H, H, H, I); cut(6);
            gemm(e, 3, b_H, 0, k.fc2_w, k.fc2_b, b_hidden, 0, N, H, I, I, I, H); cut(7);
        }
        layernorm(e, b_hidden, m_nw, m_nb, b_ln, N, H);                       // [N, H] = [N/4, 4H] (blok merge berurutan)
        gemm(e, 2, b_ln, 0, m_fc1w, m_fc1b, b_M1, 0, NM, MH, MH, MH, MH, MH);
        gemm(e, 0, b_M1, 0, m_fc2w, m_fc2b, b_out, 0, NM, out_hidden, MH, MH, MH, out_hidden);
        cut(8);
        [e endEncoding];
        [cb commit]; [cb waitUntilCompleted];
        if (cb.error) { err = std::string("GPU: ") + [[cb.error localizedDescription] UTF8String]; return false; }
        if (prof) {
            double tot = 0; for (double v : pms) tot += v;
            // FLOP per jenis (2·M·N·K), untuk TFLOPS efektif
            const double n = N, h = H, i = I, f[9] = {2 * n * h * Dp, 0, 2 * n * 3 * h * h * depth, 0, 4.0 * n * n * h * depth,
                                                     2 * n * h * h * depth, 2 * n * i * h * depth, 2 * n * i * h * depth,
                                                     2.0 * NM * MH * (MH + out_hidden)};
            fprintf(stderr, "▸ profil ViT (N=%d, cepat %d, freg %d, gpf %d, g128 %d, jumlah %.1f ms GPU):", N, int(fast), int(freg), gpf, int(g128), tot);
            for (int c = 0; c < 9; ++c) {
                fprintf(stderr, " %s %.1f", pnames[c], pms[c]);
                if (f[c] > 0 && pms[c] > 0) fprintf(stderr, " (%.2f TF)", f[c] / (pms[c] * 1e9));
                fprintf(stderr, c < 8 ? " |" : "\n");
            }
        }
        if (gpu_ms) *gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        out.assign((const float*)[b_out contents], (const float*)[b_out contents] + size_t(NM) * out_hidden);
        return true;
    }
};
