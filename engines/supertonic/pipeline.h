// bihaba-serve — pipeline Supertonic 3 native: id teks → gelombang (Created by Boy Barley, Bihaba — Team Pasai Aceh)
//
// Sama dengan Supertonic.__call__ di SDK resmi (core.py), satu potongan teks, batch 1:
//   dur = DP(ids, style_dp) / speed;  text_emb = TE(ids, style_ttl)
//   panjang laten L = int((dur·44100 + 3071) / 3072) (float, seperti numpy), mask = t < ceil(int(dur·44100) / 3072)
//   x ~ N(0, 1) · mask;  x ← VE(x, langkah s / total) untuk s = 0..total−1;  wav = vocoder(x)
// Praproses teks, indexer unicode, dan pemotongan teks panjang dikerjakan adapter Python (port langsung kode SDK,
// stdlib saja); di sini hanya angka.
#pragma once
#include "vocoder.h"
#include "vector_estimator.h"
#include "text_modules.h"
#include <map>
#include <random>

struct StVoice { std::vector<float> ttl, dp; };   // [50, 256], [8, 16]

struct StPipeline {
    static constexpr int SR = 44100, CHUNK = 512 * 6, LD = 144;
    std::string err;
    StTextEncoder te;
    StDurationPredictor dp;
    StVectorEstimator ve;
    StVocoder voc;
    std::map<std::string, StVoice> voices;
    double load_ms = 0.0;

    static void flatten(id obj, std::vector<float>& out) {
        if ([obj isKindOfClass:[NSArray class]]) { for (id x in (NSArray*)obj) flatten(x, out); }
        else if ([obj isKindOfClass:[NSNumber class]]) out.push_back([(NSNumber*)obj floatValue]);
    }
    bool load_voice(const std::string& path, StVoice& v) {
        NSData* d = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]];
        NSDictionary* j = d ? [NSJSONSerialization JSONObjectWithData:d options:0 error:nil] : nil;
        if (![j isKindOfClass:[NSDictionary class]]) { err = "gaya suara rusak: " + path; return false; }
        NSDictionary* t = j[@"style_ttl"]; NSDictionary* p = j[@"style_dp"];
        if (![t isKindOfClass:[NSDictionary class]] || ![p isKindOfClass:[NSDictionary class]]) { err = "gaya suara tanpa style_ttl/style_dp: " + path; return false; }
        flatten(t[@"data"], v.ttl); flatten(p[@"data"], v.dp);
        if (v.ttl.size() != 50 * 256 || v.dp.size() != 128) { err = "ukuran gaya suara tak terduga: " + path; return false; }
        return true;
    }
    // model_dir/voice_styles/*.json; bobot di weights_dir (keluaran scripts/supertonic_konversi.py)
    bool load(const std::string& model_dir, const std::string& weights_dir) {
        auto t0 = std::chrono::high_resolution_clock::now();
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { err = "tidak ada perangkat Metal"; return false; }
        if (!te.load(weights_dir + "/text_encoder.safetensors")) { err = "text encoder: " + te.err; return false; }
        if (!dp.load(weights_dir + "/duration_predictor.safetensors")) { err = "duration predictor: " + dp.err; return false; }
        if (!ve.load(weights_dir + "/vector_estimator.safetensors", dev)) { err = "vector estimator: " + ve.err; return false; }
        if (!voc.load(weights_dir + "/vocoder.safetensors", dev)) { err = "vocoder: " + voc.err; return false; }
        @autoreleasepool {
            NSString* vd = [NSString stringWithUTF8String:(model_dir + "/voice_styles").c_str()];
            NSArray* files = [[[NSFileManager defaultManager] contentsOfDirectoryAtPath:vd error:nil] sortedArrayUsingSelector:@selector(compare:)];
            for (NSString* f in files) {
                if (![f hasSuffix:@".json"]) continue;
                StVoice v;
                if (!load_voice(model_dir + "/voice_styles/" + [f UTF8String], v)) return false;
                voices[[[f stringByDeletingPathExtension] UTF8String]] = std::move(v);
            }
        }
        if (voices.empty()) { err = "tidak ada gaya suara di " + model_dir + "/voice_styles"; return false; }
        load_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        return true;
    }

    struct Stats { float dur = 0; int L = 0; double ms = 0, te_ms = 0, ve_ms = 0, voc_ms = 0; };
    bool synth(const std::vector<int>& ids, const StVoice& v, float speed, int steps, uint64_t seed,
               std::vector<float>& wav, Stats& st) {
        auto now = [] { return std::chrono::high_resolution_clock::now(); };
        auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        const auto t0 = now();
        if (ids.empty()) { err = "teks kosong"; return false; }
        if (steps < 1 || steps > 100) { err = "steps harus 1..100"; return false; }
        if (!(speed >= 0.7f && speed <= 2.0f)) { err = "speed harus 0.7..2.0"; return false; }
        float d = 0;
        if (!dp.run(ids, v.dp, d)) { err = "duration predictor: " + dp.err; return false; }
        d = d / speed;
        std::vector<float> temb;
        if (!te.run(ids, v.ttl, temb)) { err = "text encoder: " + te.err; return false; }
        const auto t1 = now();
        const float wl = d * float(SR);
        int L = int((wl + float(CHUNK - 1)) / float(CHUNK));
        if (L < 1) L = 1;
        const long long wli = (long long)(d * float(SR));
        const long long lv = (wli + CHUNK - 1) / CHUNK;
        std::vector<float> mask(static_cast<size_t>(L));
        for (int t = 0; t < L; ++t) mask[size_t(t)] = t < lv ? 1.0f : 0.0f;
        if (lv < 1) mask[0] = 1.0f;
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> x(size_t(LD) * L), y;
        for (int c = 0; c < LD; ++c) for (int t = 0; t < L; ++t) x[size_t(c) * L + t] = nd(rng) * mask[size_t(t)];
        if (!ve.prepare(temb, int(ids.size()), v.ttl, mask)) { err = "vector estimator: " + ve.err; return false; }
        for (int s = 0; s < steps; ++s) {
            if (!ve.step(x, float(s), float(steps), y)) { err = "vector estimator: " + ve.err; return false; }
            x.swap(y);
        }
        const auto t2 = now();
        if (!voc.run(x, L, wav)) { err = "vocoder: " + voc.err; return false; }
        const auto t3 = now();
        st.dur = d; st.L = L; st.te_ms = ms(t0, t1); st.ve_ms = ms(t1, t2); st.voc_ms = ms(t2, t3); st.ms = ms(t0, t3);
        return true;
    }
};
