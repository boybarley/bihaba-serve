// ============================================================================
// DBagah: draft model native untuk bihaba-qwen35 ("bagah" = cepat, bahasa Aceh).
// Created by Boy Barley from Bihaba (Team Pasai Aceh)
//
// Bobot dan arsitektur draft model: DFlash 2 (Inco AI, Apache-2.0; lanjutan DFlash, Z Lab, MIT). Implementasi ini milik sendiri;
// semantik dicocokkan dengan port MLX di mlx-dspark (MIT) lewat scripts/dbagah/cek_acuan_draf.py.
//
// Satu ronde: jangkar + 7 topeng -> 5 layer dua arah yang membaca 5 lapis residual target -> lm_head target -> top-16 per
// posisi -> selector memilih satu jalur (CPU, 28 ribu perkalian). Yang membedakan dari pemakaian aslinya:
//   1. lebar draf dipilih per ronde (0..7) dari keyakinan selector yang dikalibrasi terhadap penerimaan nyata;
//   2. draft model berhenti sendiri (mundur bertahap) bila teksnya sulit ditebak, sehingga tidak lebih lambat dari decode biasa;
//   3. n-gram yang gratis tetap dipakai bila laju harapannya lebih tinggi.
// Kebenaran jawaban tidak bergantung pada berkas ini: setiap token draf diverifikasi model target.
//
// Dimasukkan oleh engines/qwen35/main.mm sesudah definisi Qwen35Engine.
// ============================================================================
#pragma once

struct DbNormP  { int32_t M, dim; float eps; };
struct DbDenseP { int32_t M, K, N; };
struct DbConvP  { int32_t M, dim, G, side; };
struct DbRopeP  { int32_t M, nh, pos, slot0, ring, mode; float eps; };
struct DbAttnP  { int32_t M, nh, nkv, lo, end, ring, window; };

// Kuantisasi afin 4-bit satu grup (aturan tepi mlx.quantize). Skala dan bias dibulatkan ke format simpan LEBIH DULU, lalu
// kode dihitung dari nilai yang benar-benar dipakai kernel. codes: satu byte per bobot.
static inline void db_q4_group(const float* w, int n, bool bf16, uint8_t* codes, uint16_t& so, uint16_t& bo) {
    float lo = w[0], hi = w[0];
    for (int i = 1; i < n; ++i) { lo = std::min(lo, w[i]); hi = std::max(hi, w[i]); }
    const bool neg = std::fabs(lo) > std::fabs(hi);
    float s = std::max((hi - lo) / 15.0f, 1e-7f);
    if (!neg) s = -s;
    const float edge = neg ? lo : hi, q0 = std::nearbyint(edge / s);
    float b = 0.0f;
    if (q0 != 0.0f) { s = edge / q0; b = edge; }
    so = bf16 ? f32_to_bf16_bits(s) : f32_to_f16_bits(s);
    bo = bf16 ? f32_to_bf16_bits(b) : f32_to_f16_bits(b);
    const float sr = bf16 ? bf16_to_f32(so) : f16_bits_to_f32(so), br = bf16 ? bf16_to_f32(bo) : f16_bits_to_f32(bo);
    for (int i = 0; i < n; ++i) {
        const float q = sr != 0.0f ? std::nearbyint((w[i] - br) / sr) : 0.0f;
        codes[i] = uint8_t(std::min(15.0f, std::max(0.0f, q)));
    }
}

#include "kebijakan.h"

struct DBagah {
    static constexpr int BLK = 8, WIN_RING = 2048, TAP_RING = 2560, TOPK = 16;
    Qwen35Engine& eng;
    std::string err;
    int nl = 0, H = 0, nh = 0, nkv = 0, ff = 0, G = 0, mask_id = 0, rank = 0, window = 0, n_tap = 0;
    float eps = 1e-6f;

    struct Layer {
        QTensor q, k, v, o, gate, up, down;
        id<MTLBuffer> n1, n2, qn, kn, ab, ap, mb, mp;   // norm, norm q/k, konvolusi attention dan MLP (basis, proyeksi)
        id<MTLBuffer> kc, vc;                           // ring konteks [nkv][WIN_RING][128]
    };
    std::vector<Layer> L;
    QTensor fc;
    id<MTLBuffer> hnorm = nil, fnorm = nil, selp = nil, inv = nil;
    id<MTLBuffer> b_tok = nil, b_emb = nil, b_res = nil, b_xn = nil, b_xc = nil, b_co = nil, b_q = nil, b_kr = nil, b_vr = nil, b_qh = nil,
                  b_kb = nil, b_vb = nil, b_at = nil, b_y = nil, b_ff = nil, b_fc = nil, b_hc = nil, b_ck = nil, b_cv = nil, b_hs = nil;
    id<MTLComputePipelineState> p_tap = nil, p_init = nil, p_norm = nil, p_dense = nil, p_cin = nil, p_cout = nil, p_head = nil, p_attn = nil;
    const uint16_t *cbA = nullptr, *cbB = nullptr;      // tabel kode selector [vocab][rank] bf16 (mmap)
    std::vector<std::pair<void*, size_t>> maps;

    long epoch = -1;
    int ctx_from = 0, ctx_end = 0;                      // posisi konteks yang ada di ring K/V
    DbPolicy pol;
    double load_ms = 0.0, last_ms = 0.0, last_gpu = 0.0;
    double mb = 0.0;

    explicit DBagah(Qwen35Engine& e) : eng(e) {}
    ~DBagah() { for (auto& m : maps) munmap(m.first, m.second); }
    DBagah(const DBagah&) = delete;
    DBagah& operator=(const DBagah&) = delete;

    // ── muat ──
    struct Ten { const uint8_t* p = nullptr; int dt = 0; std::vector<long> sh; size_t n = 0; };   // dt 0 = bf16, 1 = fp16, 2 = fp32
    std::unordered_map<std::string, Ten> ts;
    static float val(const Ten& t, size_t i) {
        if (t.dt == 2) { float f; memcpy(&f, t.p + i * 4, 4); return f; }
        uint16_t u; memcpy(&u, t.p + i * 2, 2);
        return t.dt == 0 ? bf16_to_f32(u) : f16_bits_to_f32(u);
    }
    bool fail(const std::string& m) { err = m; return false; }
    const Ten* get(const std::string& n, std::vector<long> sh) {
        auto it = ts.find(n);
        if (it == ts.end()) { err = "tensor tidak ada: " + n; return nullptr; }
        if (it->second.sh != sh) { err = "bentuk tensor tidak cocok: " + n; return nullptr; }
        return &it->second;
    }
    std::vector<id<MTLBuffer>> all;                     // semua buffer draft model, ikut dijaga ter-wire oleh residency set
    id<MTLBuffer> buf(size_t n) {
        mb += double(n) / 1e6;
        all.push_back([eng.dev newBufferWithLength:std::max<size_t>(n, 16) options:MTLResourceStorageModeShared]);
        return all.back();
    }
    bool half_buf(const std::string& n, std::vector<long> sh, __strong id<MTLBuffer>& out) {
        const Ten* t = get(n, sh);
        if (!t) return false;
        out = buf(t->n * 2);
        uint16_t* d = (uint16_t*)[out contents];
        for (size_t i = 0; i < t->n; ++i) d[i] = f32_to_f16_bits(val(*t, i));
        return true;
    }
    bool quant(const std::string& n, int N, int K, QTensor& q) {
        const Ten* t = get(n, {N, K});
        if (!t) return false;
        const int gs = 64;
        if (K % 128) return fail("K bukan kelipatan 128: " + n);
        q.bits = 4; q.gs = gs; q.gs_shift = 6; q.N = N; q.K = K;
        q.w_buf = buf(size_t(N) * size_t(K) / 2);
        q.s_buf = buf(size_t(N) * size_t(K / gs) * 2);
        q.b_buf = buf(size_t(N) * size_t(K / gs) * 2);
        uint8_t* w = (uint8_t*)[q.w_buf contents];
        uint16_t *s = (uint16_t*)[q.s_buf contents], *b = (uint16_t*)[q.b_buf contents];
        const Ten tt = *t;
        const bool bf = eng.scales_bf16;
        dispatch_apply(size_t(N), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
            float g[64]; uint8_t c[64];
            for (int k = 0; k < K; k += gs) {
                const size_t at = r * size_t(K) + size_t(k), gi = r * size_t(K / gs) + size_t(k / gs);
                for (int i = 0; i < gs; ++i) g[i] = val(tt, at + size_t(i));
                db_q4_group(g, gs, bf, c, s[gi], b[gi]);
                for (int i = 0; i < gs; i += 2) w[(at + size_t(i)) / 2] = uint8_t(c[i] | (c[i + 1] << 4));
            }
        });
        return true;
    }
    bool map_file(const std::string& path) {
        const int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) return fail("tidak bisa membuka " + path);
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 8) { close(fd); return fail("berkas rusak: " + path); }
        void* m = mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (m == MAP_FAILED) return fail("mmap gagal: " + path);
        maps.push_back({m, size_t(st.st_size)});
        const uint8_t* p = (const uint8_t*)m;
        uint64_t hl = 0; memcpy(&hl, p, 8);
        const size_t fs = size_t(st.st_size);
        if (hl > fs - 8) return fail("header rusak: " + path);
        NSDictionary* h = [NSJSONSerialization JSONObjectWithData:[NSData dataWithBytesNoCopy:(void*)(p + 8) length:size_t(hl) freeWhenDone:NO] options:0 error:nil];
        if (![h isKindOfClass:[NSDictionary class]]) return fail("header bukan JSON: " + path);
        const size_t base = 8 + size_t(hl);
        for (NSString* k in h) {
            if ([k isEqualToString:@"__metadata__"]) continue;
            NSDictionary* d = h[k];
            NSString* dt = d[@"dtype"]; NSArray* sh = d[@"shape"]; NSArray* of = d[@"data_offsets"];
            Ten t;
            if ([dt isEqualToString:@"BF16"]) t.dt = 0; else if ([dt isEqualToString:@"F16"]) t.dt = 1; else if ([dt isEqualToString:@"F32"]) t.dt = 2;
            else continue;
            t.n = 1;
            for (NSNumber* v in sh) { t.sh.push_back([v longValue]); t.n *= size_t([v longValue]); }
            const size_t a = size_t([of[0] unsignedLongLongValue]), b = size_t([of[1] unsignedLongLongValue]);
            if (b < a || base + b > fs || b - a != t.n * (t.dt == 2 ? 4 : 2)) return fail("ukuran tensor salah: " + std::string([k UTF8String]));
            t.p = p + base + a;
            ts[[k UTF8String]] = t;
        }
        return true;
    }

    bool load(const std::string& dir) {
        const auto t0 = std::chrono::steady_clock::now();
        NSData* cd = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:(dir + "/config.json").c_str()]];
        NSDictionary* c = cd ? [NSJSONSerialization JSONObjectWithData:cd options:0 error:nil] : nil;
        if (![c isKindOfClass:[NSDictionary class]]) return fail("config.json draft model tidak terbaca di " + dir);
        NSDictionary* f = c[@"dflash_config"];
        if (![f isKindOfClass:[NSDictionary class]] || !f[@"selector_rank"]) return fail("bukan draft model DFlash 2 (dflash_config.selector_rank tidak ada)");
        auto gi = [&](NSDictionary* d, NSString* k, int def) { id v = d[k]; return [v isKindOfClass:[NSNumber class]] ? [v intValue] : def; };
        nl = gi(c, @"num_hidden_layers", 0); H = gi(c, @"hidden_size", 0); nh = gi(c, @"num_attention_heads", 0);
        nkv = gi(c, @"num_key_value_heads", 0); ff = gi(c, @"intermediate_size", 0); window = gi(c, @"sliding_window", 0);
        rank = gi(f, @"selector_rank", 0);
        mask_id = gi(f, @"mask_token_id", gi(c, @"mask_token_id", 0));
        const int bs = gi(f, @"block_size", gi(c, @"block_size", 0)), gsz = gi(f, @"conv_group_size", 16);
        if (c[@"rms_norm_eps"]) eps = [c[@"rms_norm_eps"] floatValue];
        double theta = 1e6;
        if ([c[@"rope_theta"] isKindOfClass:[NSNumber class]]) theta = [c[@"rope_theta"] doubleValue];
        else if ([c[@"rope_parameters"] isKindOfClass:[NSDictionary class]] && c[@"rope_parameters"][@"rope_theta"]) theta = [c[@"rope_parameters"][@"rope_theta"] doubleValue];
        // Yang tidak didukung ditolak di sini, bukan menghasilkan draf buruk diam-diam
        if (eng.q4 || eng.is_moe) return fail("DBagah baru untuk qwen35 dense");
        if (H != eng.dim) return fail("hidden_size draft model (" + std::to_string(H) + ") tidak sama dengan model target (" + std::to_string(eng.dim) + ")");
        if (gi(c, @"vocab_size", 0) != eng.vocab) return fail("vocab draft model tidak sama dengan model target");
        if (gi(c, @"num_target_layers", eng.n_layers) != eng.n_layers) return fail("jumlah layer target tidak sama");
        if (gi(c, @"head_dim", 0) != 128 || nkv <= 0 || nh % nkv || H % 128 || ff % 128) return fail("bentuk attention/MLP tidak didukung");
        if (bs != BLK || gi(f, @"selector_top_k", 0) != TOPK || gi(f, @"conv_kernel_size", 0) != 2 || gsz != 16) return fail("block/selector/konvolusi tidak didukung");
        if (rank < 1 || rank > 1024) return fail("selector_rank tidak didukung");
        if (window <= BLK || window > WIN_RING) return fail("sliding_window harus 9..2048");
        for (NSString* t in (NSArray*)c[@"layer_types"]) if (![t isEqualToString:@"sliding_attention"]) return fail("hanya sliding_attention yang didukung");
        if (![c[@"layer_types"] isKindOfClass:[NSArray class]]) return fail("layer_types tidak ada");
        if (![c[@"is_causal"] isKindOfClass:[NSNumber class]] || [c[@"is_causal"] boolValue]) return fail("blok harus dua arah (is_causal: false)");
        id rs = c[@"rope_scaling"];
        if (rs && rs != [NSNull null]) return fail("rope_scaling tidak didukung");
        if (f[@"final_logit_softcapping"] && f[@"final_logit_softcapping"] != [NSNull null]) return fail("softcap logit tidak didukung");
        if (f[@"output_multiplier"] && std::fabs([f[@"output_multiplier"] doubleValue] - 1.0) > 1e-9) return fail("output_multiplier tidak didukung");
        NSArray* tl = f[@"target_layer_ids"] ?: c[@"target_layer_ids"];
        if (![tl isKindOfClass:[NSArray class]]) return fail("target_layer_ids tidak ada");
        n_tap = int(tl.count);
        if (n_tap < 1 || n_tap > 8) return fail("target_layer_ids harus 1..8 layer");
        for (int i = 0; i < n_tap; ++i) if ([tl[size_t(i)] intValue] < 0 || [tl[size_t(i)] intValue] >= eng.n_layers) return fail("target_layer_ids di luar model");
        G = H / 16;

        for (NSString* n in [[[NSFileManager defaultManager] contentsOfDirectoryAtPath:[NSString stringWithUTF8String:dir.c_str()] error:nil] sortedArrayUsingSelector:@selector(compare:)])
            if ([n hasSuffix:@".safetensors"] && !map_file(dir + "/" + [n UTF8String])) return false;

        if (!pipelines()) return false;
        const int D = 128;
        if (!quant("fc.weight", H, H * n_tap, fc) || !half_buf("hidden_norm.weight", {H}, hnorm) || !half_buf("norm.weight", {H}, fnorm)) return false;
        L.resize(size_t(nl));
        for (int l = 0; l < nl; ++l) {
            Layer& y = L[size_t(l)];
            const std::string p = "layers." + std::to_string(l) + ".", a = p + "self_attn.", m = p + "mlp.";
            if (!quant(a + "q_proj.weight", nh * D, H, y.q) || !quant(a + "k_proj.weight", nkv * D, H, y.k) || !quant(a + "v_proj.weight", nkv * D, H, y.v)
                || !quant(a + "o_proj.weight", H, nh * D, y.o) || !quant(m + "gate_proj.weight", ff, H, y.gate) || !quant(m + "up_proj.weight", ff, H, y.up)
                || !quant(m + "down_proj.weight", H, ff, y.down)
                || !half_buf(p + "input_layernorm.weight", {H}, y.n1) || !half_buf(p + "post_attention_layernorm.weight", {H}, y.n2)
                || !half_buf(a + "q_norm.weight", {D}, y.qn) || !half_buf(a + "k_norm.weight", {D}, y.kn)
                || !half_buf(p + "attention_conv.base_kernel", {2, 2, H}, y.ab) || !half_buf(p + "attention_conv.kernel_projection.weight", {4 * G, H}, y.ap)
                || !half_buf(p + "mlp_conv.base_kernel", {2, 2, H}, y.mb) || !half_buf(p + "mlp_conv.kernel_projection.weight", {4 * G, H}, y.mp)) return false;
            y.kc = buf(size_t(nkv) * WIN_RING * D * 2);
            y.vc = buf(size_t(nkv) * WIN_RING * D * 2);
        }
        const std::string s = "candidate_selector.";
        if (!half_buf(s + "hidden_projection.weight", {rank, H}, selp)) return false;
        const Ten *A = get(s + "predecessor_codebook", {eng.vocab, rank}), *B = A ? get(s + "successor_codebook", {eng.vocab, rank}) : nullptr;
        if (!A || !B) return false;
        if (A->dt != 0 || B->dt != 0) return fail("tabel kode selector harus bf16");
        cbA = (const uint16_t*)A->p; cbB = (const uint16_t*)B->p;

        inv = buf(64 * 4);
        for (int i = 0; i < 64; ++i) ((float*)[inv contents])[i] = float(std::pow(theta, -2.0 * i / 128.0));
        b_tok = buf(BLK * 4);                     b_emb = buf(size_t(BLK) * H * 2);  b_res = buf(size_t(BLK) * H * 4);
        b_xn = buf(size_t(BLK) * H * 2);          b_xc = buf(size_t(BLK) * H * 2);   b_co = buf(size_t(BLK) * 4 * G * 4);
        b_q = buf(size_t(BLK) * nh * D * 2);      b_qh = buf(size_t(BLK) * nh * D * 2);
        b_kr = buf(size_t(BLK) * nkv * D * 2);    b_vr = buf(size_t(BLK) * nkv * D * 2);
        b_kb = buf(size_t(BLK) * nkv * D * 2);    b_vb = buf(size_t(BLK) * nkv * D * 2);
        b_at = buf(size_t(BLK) * nh * D * 2);     b_y = buf(size_t(BLK) * H * 2);    b_ff = buf(size_t(BLK) * ff * 2);
        b_fc = buf(size_t(WIN_RING) * H * 2);     b_hc = buf(size_t(WIN_RING) * H * 2);
        b_ck = buf(size_t(nl) * WIN_RING * nkv * D * 2); b_cv = buf(size_t(nl) * WIN_RING * nkv * D * 2);
        b_hs = buf(size_t(BLK) * rank * 4);

        // sejak titik ini engine menyalin residual layer-layer itu ke ring setiap langkah
        eng.tap_ids.clear();
        for (int i = 0; i < n_tap; ++i) eng.tap_ids.push_back([tl[size_t(i)] intValue]);
        eng.tap_ring = TAP_RING;
        eng.pso_tap = p_tap;
        eng.tap_buf = buf(size_t(TAP_RING) * size_t(n_tap) * size_t(H) * 2);
        eng.tap_epoch++;
        eng.tap_from = int(eng.cached_ids.size());
        load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "▸ DBagah siap: draft model %d layer, blok %d, konteks %d token, %.2f GB, %.1f s\n", nl, BLK, window, mb / 1e3, load_ms / 1e3);
        return true;
    }

    bool pipelines() {
        auto rd = [](const std::string& p) -> NSString* { return [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:p.c_str()] encoding:NSUTF8StringEncoding error:nil]; };
        NSString* src = nil;
        if (const char* d = getenv("BIHABA_SHADER_DIR")) src = rd(std::string(d) + "/dbagah_draf.metal");
        char eb[4096], rb[4096]; uint32_t es = sizeof(eb);
        if (!src && _NSGetExecutablePath(eb, &es) == 0) {
            const std::string x = dirname(const_cast<char*>(realpath(eb, rb) ? rb : eb));
            src = rd(x + "/dbagah_draf.metal");
            if (!src) src = rd(x + "/../engines/dbagah/draf.metal");
        }
        if (!src) return fail("dbagah_draf.metal tidak ditemukan");
        NSError* e = nil;
        MTLCompileOptions* o = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) { o.mathMode = MTLMathModeFast; }
        id<MTLLibrary> lib = [eng.dev newLibraryWithSource:src options:o error:&e];
        if (!lib) return fail(std::string("kompilasi draf.metal: ") + [[e localizedDescription] UTF8String]);
        auto mk = [&](const char* n, __strong id<MTLComputePipelineState>& p) {
            id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:n]];
            p = f ? [eng.dev newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!p) err = std::string("pipeline ") + n + " gagal";
            return p != nil;
        };
        return mk("db_tap", p_tap) && mk("db_res_init", p_init) && mk("db_norm", p_norm) && mk("db_dense", p_dense) && mk("db_conv_in", p_cin)
            && mk("db_conv_out", p_cout) && mk("db_head", p_head) && mk("db_attn", p_attn);
    }

    // ── satu ronde draf ──
    using Enc = id<MTLComputeCommandEncoder>;
    static MTLSize sz(long a, long b, long c) { return MTLSizeMake(NSUInteger(a), NSUInteger(b), NSUInteger(c)); }
    void norm(Enc e, int M, id<MTLBuffer> x, NSUInteger off, id<MTLBuffer> w, id<MTLBuffer> out) {
        DbNormP p{M, H, eps};
        [e setComputePipelineState:p_norm];
        [e setBuffer:x offset:off atIndex:0]; [e setBuffer:w offset:0 atIndex:1]; [e setBuffer:out offset:0 atIndex:2]; [e setBytes:&p length:sizeof(p) atIndex:3];
        [e dispatchThreadgroups:sz(M, 1, 1) threadsPerThreadgroup:sz(256, 1, 1)];
    }
    void dense(Enc e, int M, id<MTLBuffer> x, id<MTLBuffer> w, int N, id<MTLBuffer> out) {
        DbDenseP p{M, H, N};
        [e setComputePipelineState:p_dense];
        [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:w offset:0 atIndex:1]; [e setBuffer:out offset:0 atIndex:2]; [e setBytes:&p length:sizeof(p) atIndex:3];
        [e dispatchThreadgroups:sz((N + 7) / 8, 1, 1) threadsPerThreadgroup:sz(256, 1, 1)];
    }
    void conv(Enc e, int side, id<MTLBuffer> x, id<MTLBuffer> base, id<MTLBuffer> out) {
        DbConvP p{BLK, H, G, side};
        [e setComputePipelineState:side ? p_cout : p_cin];
        [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:base offset:0 atIndex:1]; [e setBuffer:b_co offset:0 atIndex:2]; [e setBuffer:out offset:0 atIndex:3];
        [e setBytes:&p length:sizeof(p) atIndex:4];
        [e dispatchThreads:sz(H / 4, BLK, 1) threadsPerThreadgroup:sz(64, 1, 1)];
    }
    void head(Enc e, int M, int heads, int mode, int pos, int slot0, int ring, id<MTLBuffer> in, NSUInteger off, id<MTLBuffer> wn, id<MTLBuffer> out) {
        DbRopeP p{M, heads, pos, slot0, ring, mode, eps};
        [e setComputePipelineState:p_head];
        [e setBuffer:in offset:off atIndex:0]; [e setBuffer:wn offset:0 atIndex:1]; [e setBuffer:out offset:0 atIndex:2]; [e setBuffer:inv offset:0 atIndex:3];
        [e setBytes:&p length:sizeof(p) atIndex:4];
        [e dispatchThreadgroups:sz(heads, M, 1) threadsPerThreadgroup:sz(32, 1, 1)];
    }
    // residual target posisi [a, a + S) -> K/V konteks semua layer. Baris fc bersebelahan di ring, jadi satu GEMM per potongan.
    void context(Enc e, int a, int S) {
        eng.enc_qmv(e, S, eng.tap_buf, fc, b_fc, false, a % TAP_RING, 0);
        eng.bar(e);
        NormParams np{H, eps};
        eng.set_pso(e, eng.pso_rms);
        [e setBuffer:b_fc offset:0 atIndex:0]; [e setBuffer:hnorm offset:0 atIndex:1]; [e setBuffer:b_hc offset:0 atIndex:2]; [e setBytes:&np length:sizeof(np) atIndex:3];
        [e dispatchThreadgroups:sz(S, 1, 1) threadsPerThreadgroup:sz(256, 1, 1)];
        eng.bar(e);
        for (int l = 0; l < nl; ++l) {
            eng.enc_qmv(e, S, b_hc, L[size_t(l)].k, b_ck, false, 0, l * S);
            eng.enc_qmv(e, S, b_hc, L[size_t(l)].v, b_cv, false, 0, l * S);
        }
        eng.bar(e);
        for (int l = 0; l < nl; ++l) {
            const Layer& y = L[size_t(l)];
            const NSUInteger off = NSUInteger(l) * NSUInteger(S) * NSUInteger(nkv) * 256;
            head(e, S, nkv, 1, a, a % WIN_RING, WIN_RING, b_ck, off, y.kn, y.kc);
            head(e, S, nkv, 2, a, a % WIN_RING, WIN_RING, b_cv, off, y.kn, y.vc);
        }
        eng.bar(e);
    }

    // Susun 7 token draf sesudah `anchor` (belum diumpankan) di posisi pos. conf = peluang selector untuk token terpilih.
    void draft(int32_t anchor, int pos, int32_t out[7], float conf[7]) {
        const auto t0 = std::chrono::steady_clock::now();
        if (epoch != eng.tap_epoch) { epoch = eng.tap_epoch; ctx_from = ctx_end = eng.tap_from; }
        const int need = std::max(ctx_end, pos - (window - 1));
        if (need > ctx_end) ctx_from = need;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [eng.queue commandBuffer];
            Enc e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            for (int a = need; a < pos;) {
                const int S = std::min(pos - a, TAP_RING - a % TAP_RING);
                context(e, a, S);
                a += S;
            }
            ctx_end = std::max(ctx_end, pos);

            int32_t* tk = (int32_t*)[b_tok contents];
            tk[0] = anchor;
            for (int i = 1; i < BLK; ++i) tk[i] = mask_id;
            const QTensor& em = eng.embed;
            QMVParams ep{H, eng.vocab, em.gs_shift};
            const int eb = em.bits;
            eng.set_pso(e, eng.pso_embed);
            [e setBuffer:b_tok offset:0 atIndex:0];
            [e setBuffer:em.w_buf offset:em.w atIndex:1]; [e setBuffer:em.s_buf offset:em.s atIndex:2]; [e setBuffer:em.b_buf offset:em.b atIndex:3];
            [e setBuffer:b_emb offset:0 atIndex:4]; [e setBytes:&ep length:sizeof(ep) atIndex:5]; [e setBytes:&eb length:sizeof(eb) atIndex:6];
            [e dispatchThreads:sz(H, BLK, 1) threadsPerThreadgroup:sz(64, 1, 1)];
            eng.bar(e);
            [e setComputePipelineState:p_init];
            [e setBuffer:b_emb offset:0 atIndex:0]; [e setBuffer:b_res offset:0 atIndex:1];
            [e dispatchThreads:sz(long(BLK) * H / 4, 1, 1) threadsPerThreadgroup:sz(64, 1, 1)];
            eng.bar(e);

            const DbAttnP ap{BLK, nh, nkv, ctx_from, pos, WIN_RING, window};
            for (int l = 0; l < nl; ++l) {
                const Layer& y = L[size_t(l)];
                norm(e, BLK, b_res, 0, y.n1, b_xn);                 eng.bar(e);
                dense(e, BLK, b_xn, y.ap, 4 * G, b_co);             eng.bar(e);
                conv(e, 0, b_xn, y.ab, b_xc);                       eng.bar(e);
                eng.enc_qmv(e, BLK, b_xc, y.q, b_q, false);
                eng.enc_qmv(e, BLK, b_xc, y.k, b_kr, false);
                eng.enc_qmv(e, BLK, b_xc, y.v, b_vr, false);        eng.bar(e);
                head(e, BLK, nh, 0, pos, 0, 1, b_q, 0, y.qn, b_qh);
                head(e, BLK, nkv, 1, pos, 0, BLK, b_kr, 0, y.kn, b_kb);
                head(e, BLK, nkv, 2, pos, 0, BLK, b_vr, 0, y.kn, b_vb);  eng.bar(e);
                [e setComputePipelineState:p_attn];
                [e setBuffer:b_qh offset:0 atIndex:0]; [e setBuffer:y.kc offset:0 atIndex:1]; [e setBuffer:y.vc offset:0 atIndex:2];
                [e setBuffer:b_kb offset:0 atIndex:3]; [e setBuffer:b_vb offset:0 atIndex:4]; [e setBuffer:b_at offset:0 atIndex:5];
                [e setBytes:&ap length:sizeof(ap) atIndex:6];
                [e dispatchThreadgroups:sz(nh, BLK, 1) threadsPerThreadgroup:sz(256, 1, 1)];   eng.bar(e);
                eng.enc_qmv(e, BLK, b_at, y.o, b_y, false);         eng.bar(e);
                conv(e, 1, b_y, y.ab, b_res);                       eng.bar(e);

                norm(e, BLK, b_res, 0, y.n2, b_xn);                 eng.bar(e);
                dense(e, BLK, b_xn, y.mp, 4 * G, b_co);             eng.bar(e);
                conv(e, 0, b_xn, y.mb, b_xc);                       eng.bar(e);
                eng.enc_swiglu(e, BLK, b_xc, y.gate, y.up, b_ff);   eng.bar(e);
                eng.enc_qmv(e, BLK, b_ff, y.down, b_y, false);      eng.bar(e);
                conv(e, 1, b_y, y.mb, b_res);                       eng.bar(e);
            }
            const int S = BLK - 1;                                  // baris 1..7 = posisi topeng
            norm(e, S, b_res, NSUInteger(H) * 4, fnorm, b_xn);      eng.bar(e);
            dense(e, S, b_xn, selp, rank, b_hs);
            eng.enc_qmv(e, S, b_xn, eng.lm_head, eng.b_logits, false);  eng.bar(e);
            eng.enc_top64(e, S);
            [e endEncoding];
            [cb commit];
            if (eng.spin_wait) { while ([cb status] < MTLCommandBufferStatusCompleted) { __asm__ __volatile__("yield"); } }
            else [cb waitUntilCompleted];
            last_gpu = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        }
        select(anchor, out, conf);
        last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // Jalur serakah selector: skor(c) = logit(c) + <A[pendahulu] * proj(h), B[c]>
    void select(int32_t anchor, int32_t out[7], float conf[7]) {
        int32_t* ids = (int32_t*)[eng.b_top64_ids contents];
        float* vals = (float*)[eng.b_top64_vals contents];
        const int32_t* flag = (const int32_t*)[eng.b_top64_flag contents];
        const float* hs = (const float*)[b_hs contents];
        int32_t prev = anchor;
        for (int s = 0; s < BLK - 1; ++s) {
            if (flag[s]) eng.cpu_top64(s, ids + s * 64, vals + s * 64);
            const uint16_t* a = cbA + size_t(prev) * size_t(rank);
            float pre[1024], sc[TOPK], mx = -1e30f, z = 0.0f;
            const int R = rank;
            for (int r = 0; r < R; ++r) pre[r] = bf16_to_f32(a[r]) * hs[s * rank + r];
            int bi = 0;
            for (int c = 0; c < TOPK; ++c) {
                const uint16_t* b = cbB + size_t(ids[s * 64 + c]) * size_t(rank);
                float v = vals[s * 64 + c];
                for (int r = 0; r < R; ++r) v += pre[r] * bf16_to_f32(b[r]);
                sc[c] = v;
                if (v > mx) { mx = v; bi = c; }
            }
            for (int c = 0; c < TOPK; ++c) z += std::exp(sc[c] - mx);
            out[s] = prev = ids[s * 64 + bi];
            conf[s] = 1.0f / z;
        }
    }
};

static DBagah* g_db = nullptr;   // satu draft model per proses; nullptr = perilaku lama persis
