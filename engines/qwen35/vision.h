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
