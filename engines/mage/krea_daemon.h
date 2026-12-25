// bihaba-mage — Krea 2 Turbo daemon (included by main.mm). Created by Boy Barley (Bihaba — Team Pasai Aceh)
//
// --daemon KREA_DIR: DiT + VAE loaded once; one JSON request per line on stdin:
//   {"ids": [...], "seed": 42, "width": 1024, "height": 1024, "steps": 8, "out": "/abs/out.png"}
// ids = prompt tokens in Krea's text-encoder template; they are encoded here in fp32 (te32.h), and the same ids are not
// encoded twice. Replies: {"step": i, "of": n} after every step, then {"done": true, ...}. The content gate runs BEFORE
// this, in the caller (python/bihaba_serve/krea.py). Sizes: multiples of 64 px, 512..2048 per side, at most 1024x1024 pixels
// in total (VAE limit); only 1024x1024 is measured against the fp32 truth.
//
// Watermark: Gaussian Shading like Mage-Flow (noise.h), with our own message. Mage-Flow's noise has the same sign pattern
// for every seed of a key; the official Krea noise is independent per seed, so here the pad also depends on seed mod 1024.
// A single image keeps the exact normal distribution, seeds stay varied, and a detector needs at most 1024 tries.
static std::vector<float> krea_noise(const std::vector<uint32_t>& key, uint32_t seed, int h, int w) {
    std::vector<uint32_t> k = key;
    k.push_back(0x4B524541u);                                      // "KREA"
    k.push_back(seed & 1023u);
    return mage::encode_noise(64, h, w, k, seed, sha256s, nullptr, "Bihaba-Krea2:");
}

static int daemon_krea(Eng& e, const std::string& model) {
    KDit M; muat_krea(e, model, M);
    KVae V; muat_kvae(e, model, V);
    KTeks TE; TE.buka(model);
    std::vector<int32_t> ids0; std::vector<float> hs;              // text states of the last prompt
    const std::vector<uint32_t> key = kunci_gs();
    KKerja K;                                                      // one shape at a time (about 2 GB at 1024x1024)
    printf("{\"ready\":true,\"engine\":\"bihaba-krea\",\"ctx\":%d,\"layers\":%d}\n", M.Ctx, M.NL);
    fflush(stdout);
    char* line = nullptr; size_t cap = 0; ssize_t n;
    while ((n = getline(&line, &cap, stdin)) > 0) {
        @autoreleasepool {
            auto balas = [](NSDictionary* o) {
                NSData* j = [NSJSONSerialization dataWithJSONObject:o options:0 error:nil];
                printf("%.*s\n", int(j.length), (const char*)j.bytes); fflush(stdout);
            };
            NSDictionary* r = [NSJSONSerialization JSONObjectWithData:[NSData dataWithBytes:line length:size_t(n)] options:0 error:nil];
            if (![r isKindOfClass:[NSDictionary class]]) { balas(@{@"done": @YES, @"error": @"request bukan JSON"}); continue; }
            const auto t0 = std::chrono::steady_clock::now();
            NSString* out = r[@"out"];
            std::vector<int32_t> ids;
            if ([r[@"ids"] isKindOfClass:[NSArray class]]) for (id v in (NSArray*)r[@"ids"]) ids.push_back([v isKindOfClass:[NSNumber class]] ? [v intValue] : -1);
            const int T = int(ids.size()) - 34, W = r[@"width"] ? [r[@"width"] intValue] : 1024;
            const int H = r[@"height"] ? [r[@"height"] intValue] : 1024, steps = r[@"steps"] ? [r[@"steps"] intValue] : 8;
            const uint32_t seed = uint32_t([r[@"seed"] unsignedLongLongValue]);
            std::string err;
            if (![out isKindOfClass:[NSString class]] || ![out hasPrefix:@"/"]) err = "out harus path absolut";
            else if (T < 1 || T > 1024) err = "ids harus 35..1058 token";
            else if (W % 64 || H % 64 || W < 512 || H < 512 || W > 2048 || H > 2048 || W * H > 1024 * 1024)
                err = "ukuran harus kelipatan 64, sisi 512..2048, luas paling besar 1024x1024";
            else if (steps < 1 || steps > 50) err = "steps 1..50";
            if (err.empty() && ids != ids0) {
                ids0.clear();
                err = TE.jalan(ids, hs);
                if (err.empty() && hs.size() != size_t(T) * M.NL * M.Ctx) err = "text encoder: ukuran tidak cocok dengan DiT";
                if (err.empty()) ids0 = ids;
            }
            const auto tt = std::chrono::steady_clock::now();
            if (!err.empty()) { balas(@{@"done": @YES, @"error": [NSString stringWithUTF8String:err.c_str()]}); continue; }
            const int hh = H / 16, ww = W / 16;
            if (K.T != T || K.h != hh || K.w != ww) { K = KKerja(); K = siapkan_krea(e, M, T, hh, ww); }
            memcpy(K.hid.contents, hs.data(), hs.size() * 4);
            K.ctx_siap = false;
            std::vector<float> x = krea_noise(key, seed, hh, ww);
            const auto t1 = std::chrono::steady_clock::now();
            krea_denoise(e, M, K, x, krea_ts(steps), [&](int i, const float*, double) {
                printf("{\"step\":%d,\"of\":%d}\n", i + 1, steps); fflush(stdout);
            });
            const auto t2 = std::chrono::steady_clock::now();
            const std::vector<float> z = krea_latent(x.data(), hh, ww);
            const std::vector<float> rgb = kvae_decode(e, V, z.data(), 2 * hh, 2 * ww);
            const auto t3 = std::chrono::steady_clock::now();
            // NaN / Inf anywhere would otherwise become a black or white picture that looks like a result
            for (size_t i = 0; err.empty() && i < x.size(); ++i) if (!std::isfinite(x[i])) err = "latent bukan bilangan (kesalahan hitung)";
            std::vector<uint8_t> b(rgb.size());
            for (size_t i = 0; i < b.size(); ++i) b[i] = uint8_t(rgb[i]);     // truncated like the official .byte()
            if (err.empty() && !tulis_png([out UTF8String], b.data(), W, H)) err = "PNG gagal ditulis";
            auto ms = [](auto a, auto c) { return std::chrono::duration<double, std::milli>(c - a).count(); };
            if (!err.empty()) balas(@{@"done": @YES, @"error": [NSString stringWithUTF8String:err.c_str()]});
            else balas(@{@"done": @YES, @"ms": @(ms(t0, std::chrono::steady_clock::now())), @"te_ms": @(ms(t0, tt)), @"noise_ms": @(ms(tt, t1)),
                         @"dit_ms": @(ms(t1, t2)), @"vae_ms": @(ms(t2, t3)), @"width": @(W), @"height": @(H)});
        }
    }
    free(line);
    return 0;
}
