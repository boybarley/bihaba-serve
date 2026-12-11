// bihaba — kartu Bihaba Modular (format bihaba-card/1) untuk engine transformer (1.8.6.dev2).
//
// Kontrak: CARD_FORMAT.md (bihaba-trainer). Per modul linear target: `<path>.a` (in, rank) dan `<path>.b` (rank, out),
// f32 row-major; skala di metadata safetensors (`scale`, string). Format adapter mlx-lm (`.lora_a`/`.lora_b`) juga
// dibaca; skalanya diberikan pemanggil (`--card nama=path,skala`) karena ada di adapter_config.json.
// Aturan: rank, layer, dan modul dibaca DARI TENSOR (kartu berikutnya bisa rank 64 / layer lain). Validasi base_hash
// dilakukan di sisi Python (cards.py) sebelum engine dijalankan dengan --card.
#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fcntl.h>
#include <unistd.h>

enum LoraKey { LK_Q = 0, LK_K, LK_V, LK_O, LK_GATE, LK_UP, LK_DOWN, LK_N };
static const char* const LORA_KEY_NAMES[LK_N] = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"};

static inline int lora_key_index(const std::string& k) {
    for (int i = 0; i < LK_N; ++i) if (k == LORA_KEY_NAMES[i]) return i;
    return -1;
}

struct LoraMod {
    id<MTLBuffer> a = nil, b = nil;   // A (din × rank), B (rank × dout), f32
    int din = 0, dout = 0, rank = 0;
};

struct LoraCard {
    std::string name, path, err;
    float scale = 0.0f;
    int rank = 0, n_mod = 0, first = -1, last = -1;
    int roff = 0;                  // offset kolom kartu ini di buffer t (diisi lora_finalize)
    bool merged = false;           // dilebur ke bobot saat start (--merge): tidak dipakai lagi di runtime
    float merged_alpha = 0.0f;
    size_t bytes = 0;
    std::vector<std::array<LoraMod, LK_N>> L;   // [layer][kunci]

    // Muat kartu. scale_override > 0 dipakai untuk adapter mlx-lm (tanpa metadata scale).
    bool load(id<MTLDevice> dev, const std::string& card_name, const std::string& file, int n_layers,
              float scale_override = 0.0f) {
        name = card_name; path = file;
        L.assign(size_t(n_layers), {});
        const int fd = open(file.c_str(), O_RDONLY);
        if (fd < 0) { err = "tidak bisa dibuka: " + file; return false; }
        struct Closer { int fd; ~Closer() { close(fd); } } closer{fd};
        uint64_t hlen = 0;
        if (pread(fd, &hlen, 8, 0) != 8 || hlen == 0 || hlen > (64ull << 20)) { err = "bukan safetensors"; return false; }
        std::vector<char> hb(hlen);
        if (pread(fd, hb.data(), hlen, 8) != ssize_t(hlen)) { err = "header terpotong"; return false; }
        NSData* hd = [NSData dataWithBytes:hb.data() length:hlen];
        NSDictionary* h = [NSJSONSerialization JSONObjectWithData:hd options:0 error:nil];
        if (![h isKindOfClass:[NSDictionary class]]) { err = "header JSON rusak"; return false; }
        const uint64_t data0 = 8 + hlen;
        NSDictionary* meta = h[@"__metadata__"];
        if ([meta isKindOfClass:[NSDictionary class]] && meta[@"scale"]) scale = [meta[@"scale"] floatValue];
        if (scale_override > 0.0f) scale = scale_override;

        bool mlx = false;
        for (NSString* k in h) if ([k hasSuffix:@".lora_a"]) { mlx = true; break; }
        NSString* sa = mlx ? @".lora_a" : @".a";
        NSString* sb = mlx ? @".lora_b" : @".b";
        if (!(scale > 0.0f)) { err = mlx ? "adapter mlx-lm butuh skala (--card nama=path,skala)" : "metadata tanpa scale"; return false; }

        // Mengembalikan buffer (nil = gagal, err terisi). Bukan parameter referensi: di ARC, `id<…>&` disimpulkan
        // __autoreleasing sehingga tidak bisa diikat ke anggota __strong (LoraMod::a/b).
        auto read_f32 = [&](NSDictionary* info, size_t expect_elems) -> id<MTLBuffer> {
            NSArray* offs = info[@"data_offsets"];
            const uint64_t s = [offs[0] unsignedLongLongValue], e = [offs[1] unsignedLongLongValue];
            if (e - s != expect_elems * 4) { err = "ukuran data tensor tidak cocok dengan bentuknya"; return nil; }
            id<MTLBuffer> out = [dev newBufferWithLength:std::max<size_t>(size_t(e - s), 16) options:MTLResourceStorageModeShared];
            if (!out || pread(fd, [out contents], size_t(e - s), off_t(data0 + s)) != ssize_t(e - s)) { err = "gagal membaca data tensor"; return nil; }
            bytes += size_t(e - s);
            return out;
        };

        for (NSString* kn in h) {
            if (![kn hasSuffix:sa]) continue;
            const std::string k = [kn UTF8String];
            const std::string mpath = k.substr(0, k.size() - [sa length]);
            NSString* kb = [[NSString stringWithUTF8String:mpath.c_str()] stringByAppendingString:sb];
            NSDictionary* ia = h[kn];
            NSDictionary* ib = h[kb];
            if (!ib) { err = "tensor " + k + " tanpa pasangan B"; return false; }
            if (![ia[@"dtype"] isEqualToString:@"F32"] || ![ib[@"dtype"] isEqualToString:@"F32"]) { err = mpath + ": A/B harus F32"; return false; }
            NSArray* shA = ia[@"shape"]; NSArray* shB = ib[@"shape"];
            if ([shA count] != 2 || [shB count] != 2) { err = mpath + ": A/B harus 2 dimensi"; return false; }
            const int din = [shA[0] intValue], r = [shA[1] intValue], r2 = [shB[0] intValue], dout = [shB[1] intValue];
            if (r != r2 || r <= 0) { err = mpath + ": rank A ≠ rank B"; return false; }
            if (rank == 0) rank = r;
            else if (r != rank) { err = "rank tidak seragam di " + mpath; return false; }
            const size_t lp = mpath.find("layers.");
            if (lp == std::string::npos) { err = "nomor layer tidak ditemukan di " + mpath; return false; }
            const int layer = atoi(mpath.c_str() + lp + 7);
            const size_t dot = mpath.rfind('.');
            const int ki = lora_key_index(mpath.substr(dot + 1));
            if (ki < 0) { err = "modul tidak dikenal: " + mpath.substr(dot + 1); return false; }
            if (layer < 0 || layer >= n_layers) { err = mpath + ": layer di luar model (" + std::to_string(n_layers) + " layer)"; return false; }
            LoraMod& m = L[size_t(layer)][size_t(ki)];
            if (m.a) { err = "modul ganda: " + mpath; return false; }
            m.din = din; m.dout = dout; m.rank = r;
            m.a = read_f32(ia, size_t(din) * size_t(r));
            if (!m.a) return false;
            m.b = read_f32(ib, size_t(r) * size_t(dout));
            if (!m.b) return false;
            ++n_mod;
            first = (first < 0) ? layer : std::min(first, layer);
            last = std::max(last, layer);
        }
        if (n_mod == 0) { err = "tidak ada tensor adapter"; return false; }
        return true;
    }
};

// Baca satu tensor dari safetensors kecil (uji golden). dtype & shape ikut dikembalikan.
static bool lora_st_read(const std::string& file, const char* name, std::string& dtype, std::vector<int64_t>& shape,
                         std::vector<uint8_t>& data, std::string& err) {
    const int fd = open(file.c_str(), O_RDONLY);
    if (fd < 0) { err = "tidak bisa dibuka: " + file; return false; }
    struct Closer { int fd; ~Closer() { close(fd); } } closer{fd};
    uint64_t hlen = 0;
    if (pread(fd, &hlen, 8, 0) != 8 || hlen == 0 || hlen > (64ull << 20)) { err = "bukan safetensors"; return false; }
    std::vector<char> hb(hlen);
    if (pread(fd, hb.data(), hlen, 8) != ssize_t(hlen)) { err = "header terpotong"; return false; }
    NSDictionary* h = [NSJSONSerialization JSONObjectWithData:[NSData dataWithBytes:hb.data() length:hlen] options:0 error:nil];
    NSDictionary* info = h[[NSString stringWithUTF8String:name]];
    if (!info) { err = std::string("tensor tidak ada: ") + name; return false; }
    dtype = [info[@"dtype"] UTF8String];
    shape.clear();
    for (NSNumber* d in info[@"shape"]) shape.push_back([d longLongValue]);
    NSArray* offs = info[@"data_offsets"];
    const uint64_t s0 = [offs[0] unsignedLongLongValue], e0 = [offs[1] unsignedLongLongValue];
    data.resize(e0 - s0);
    if (pread(fd, data.data(), e0 - s0, off_t(8 + hlen + s0)) != ssize_t(e0 - s0)) { err = "gagal membaca data"; return false; }
    return true;
}

// bf16 dengan pembulatan ke genap terdekat (sama dengan astype(bfloat16) di MLX).
static inline uint16_t lora_f32_to_bf16(float f) {
    uint32_t x = 0; memcpy(&x, &f, 4);
    if ((x & 0x7f800000u) == 0x7f800000u) return uint16_t(x >> 16);   // inf/NaN
    x += 0x7fffu + ((x >> 16) & 1u);
    return uint16_t(x >> 16);
}

static inline std::string lora_json_esc(const std::string& in) {
    std::string o;
    for (char ch : in) {
        if (ch == '"' || ch == '\\') { o += '\\'; o += ch; }
        else if (ch == '\n') o += "\\n";
        else if (static_cast<unsigned char>(ch) < 0x20) o += ' ';
        else o += ch;
    }
    return o;
}
