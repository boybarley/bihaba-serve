// bihaba-supertonic — port Metal Supertonic 3 (Created by Boy Barley, Bihaba — Team Pasai Aceh)
//
// Tahap 2a: vocoder; 2b: vector estimator (flow matching). Uji terhadap acuan ONNX (scripts/supertonic_ekstrak.py):
//   ./build/bihaba-supertonic --ve-test ~/bihaba-acuan/supertonic [--wav /tmp/ve.wav]
//   ./build/bihaba-supertonic --text-test ~/bihaba-acuan/supertonic        (2c: text encoder + duration predictor, CPU)
//   ./build/bihaba-supertonic --vocoder-test ~/bihaba-acuan/supertonic [--mode half|f32|both] [--wav /tmp/voc.wav]
// half = GEMM half (cepat), f32 = GEMM float32 (presisi); both (bawaan) menjalankan keduanya.
// Membaca <dir>/vocoder.safetensors dan <dir>/ref/vocoder_0.npz (in_latent → out_wav_tts).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include "vocoder.h"
#include "vector_estimator.h"
#include "text_modules.h"
#include "pipeline.h"
#include <iostream>

static bool write_wav16(const std::string& path, const std::vector<float>& x, int sr) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    const uint32_t n = uint32_t(x.size()), data = n * 2, riff = 36 + data, br = uint32_t(sr) * 2, fmt = 16, srr = uint32_t(sr);
    const uint16_t pcm = 1, ch = 1, ba = 2, bits = 16;
    fwrite("RIFF", 1, 4, f); fwrite(&riff, 4, 1, f); fwrite("WAVEfmt ", 1, 8, f); fwrite(&fmt, 4, 1, f);
    fwrite(&pcm, 2, 1, f); fwrite(&ch, 2, 1, f); fwrite(&srr, 4, 1, f); fwrite(&br, 4, 1, f); fwrite(&ba, 2, 1, f); fwrite(&bits, 2, 1, f);
    fwrite("data", 1, 4, f); fwrite(&data, 4, 1, f);
    for (float v : x) { const int16_t s = int16_t(std::lround(std::max(-1.0f, std::min(1.0f, v)) * 32767.0f)); fwrite(&s, 2, 1, f); }
    fclose(f);
    return true;
}

static int vocoder_test(const std::string& dir, const std::string& wav_out, bool f32) {
    std::vector<uint8_t> z;
    const std::string npz = dir + "/ref/vocoder_0.npz";
    if (!st_read_file(npz, z)) { fprintf(stderr, "tidak bisa membaca %s\n", npz.c_str()); return 1; }
    std::vector<float> lat, ref; std::vector<long> sl, sr;
    if (!st_npz_get(z, "in_latent", lat, sl) || sl.size() != 3 || sl[0] != 1 || sl[1] != 144) {
        fprintf(stderr, "in_latent tidak ada / bukan float32 [1, 144, L]\n"); return 1;
    }
    const bool has_ref = st_npz_get(z, "out_wav_tts", ref, sr);
    const int L = int(sl[2]);
    StVocoder voc;
    voc.f32 = f32;
    if (!voc.load(dir + "/vocoder.safetensors", MTLCreateSystemDefaultDevice())) { fprintf(stderr, "vocoder: %s\n", voc.err.c_str()); return 1; }
    std::vector<float> wav; double gpu = 0, best = 1e30, wall = 1e30;
    for (int r = 0; r < 4; ++r) {   // 1 pemanasan + 3
        auto t0 = std::chrono::high_resolution_clock::now();
        if (!voc.run(lat, L, wav, &gpu)) { fprintf(stderr, "vocoder: %s\n", voc.err.c_str()); return 1; }
        const double w = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        if (r > 0) { best = std::min(best, gpu); wall = std::min(wall, w); }
    }
    const double sec = wav.size() / 44100.0;
    printf("▸ vocoder [%s]: latent [144, %d] → %zu sampel (%.2f s @ 44.1 kHz) | muat %.0f ms | GPU %.1f ms, dinding %.1f ms (%.0f× real-time)\n",
           f32 ? "f32" : "half", L, wav.size(), sec, voc.load_ms, best, wall, sec * 1000.0 / wall);
    if (has_ref) {
        if (ref.size() != wav.size()) printf("   ⚠ panjang acuan %zu ≠ %zu — dibandingkan sepanjang yang lebih pendek\n", ref.size(), wav.size());
        const size_t n = std::min(ref.size(), wav.size());
        double ab = 0, aa = 0, bb = 0, ee = 0, mx = 0;
        for (size_t i = 0; i < n; ++i) {
            const double a = wav[i], b = ref[i];
            ab += a * b; aa += a * a; bb += b * b; ee += (a - b) * (a - b); mx = std::max(mx, std::fabs(a - b));
        }
        const double cs = ab / (std::sqrt(aa * bb) + 1e-30), snr = 10.0 * std::log10(bb / (ee + 1e-30));
        printf("   vs ONNX: cos %.6f | SNR %.1f dB | maks |Δ| %.5f | puncak acuan %.4f\n", cs, snr, mx,
               double(*std::max_element(ref.begin(), ref.begin() + long(n), [](float x, float y) { return std::fabs(x) < std::fabs(y); })));
        printf("   %s\n", cs >= 0.9999 ? "✓ LULUS (cos ≥ 0.9999)" : cs >= 0.999 ? "~ hampir (0.999 ≤ cos < 0.9999)" : "✗ GAGAL (cos < 0.999)");
    } else printf("   out_wav_tts tidak ada di npz — tanpa perbandingan\n");
    if (!wav_out.empty()) {
        if (write_wav16(wav_out, wav, 44100)) printf("   → %s\n", wav_out.c_str());
        else fprintf(stderr, "gagal menulis %s\n", wav_out.c_str());
    }
    return 0;
}


struct StCmp { double cs, snr, mx; };
static StCmp st_compare(const std::vector<float>& a, const std::vector<float>& b) {
    const size_t n = std::min(a.size(), b.size());
    double ab = 0, aa = 0, bb = 0, ee = 0, mx = 0;
    for (size_t i = 0; i < n; ++i) {
        const double x = a[i], y = b[i];
        ab += x * y; aa += x * x; bb += y * y; ee += (x - y) * (x - y); mx = std::max(mx, std::fabs(x - y));
    }
    return {ab / (std::sqrt(aa * bb) + 1e-30), 10.0 * std::log10(bb / (ee + 1e-30)), mx};
}

// vector estimator: tiap langkah dari masukan acuan, lalu berantai 8 langkah dari derau awal (+ vocoder bila ada)
static int ve_test(const std::string& dir, const std::string& wav_out, bool profil) {
    struct Ref { std::vector<float> x, temb, sty, lm, tm, cur, tot, out; std::vector<long> sx, st; };
    std::vector<Ref> refs;
    for (int k = 0;; ++k) {
        std::vector<uint8_t> z;
        if (!st_read_file(dir + "/ref/vector_estimator_" + std::to_string(k) + ".npz", z)) break;
        Ref r; std::vector<long> s;
        if (!st_npz_get(z, "in_noisy_latent", r.x, r.sx) || !st_npz_get(z, "in_text_emb", r.temb, r.st) ||
            !st_npz_get(z, "in_style_ttl", r.sty, s) || !st_npz_get(z, "in_latent_mask", r.lm, s) ||
            !st_npz_get(z, "in_text_mask", r.tm, s) || !st_npz_get(z, "in_current_step", r.cur, s) ||
            !st_npz_get(z, "in_total_step", r.tot, s) || !st_npz_get(z, "out_denoised_latent", r.out, s)) {
            fprintf(stderr, "vector_estimator_%d.npz: kunci hilang / bukan float32\n", k); return 1;
        }
        refs.push_back(std::move(r));
    }
    if (refs.empty()) { fprintf(stderr, "tidak ada %s/ref/vector_estimator_0.npz\n", dir.c_str()); return 1; }
    const Ref& r0 = refs[0];
    if (r0.sx.size() != 3 || r0.sx[1] != 144 || r0.st.size() != 3 || r0.st[1] != 256) { fprintf(stderr, "bentuk masukan tak terduga\n"); return 1; }
    const int L = int(r0.sx[2]), Lt = int(r0.st[2]);
    for (float v : r0.tm) if (v != 1.0f) { fprintf(stderr, "text_mask tidak penuh (batch > 1?) — belum didukung\n"); return 1; }
    StVectorEstimator ve;
    if (!ve.load(dir + "/vector_estimator.safetensors", MTLCreateSystemDefaultDevice())) { fprintf(stderr, "vector estimator: %s\n", ve.err.c_str()); return 1; }
    auto t0 = std::chrono::high_resolution_clock::now();
    if (!ve.prepare(r0.temb, Lt, r0.sty, r0.lm)) { fprintf(stderr, "vector estimator: %s\n", ve.err.c_str()); return 1; }
    const double prep_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    printf("▸ vector estimator: L %d, teks %d | muat %.0f ms | siapkan K/V teks+gaya %.1f ms | kepala teks %d×%d, gaya %d×%d | CFG %.3f / %.3f\n",
           L, Lt, ve.load_ms, prep_ms, ve.H, ve.D, ve.sH, ve.sD, ve.cfg_c3, ve.cfg_c4);
    std::vector<float> y; double gpu = 0, worst = 1.0, gsum = 0;
    for (size_t k = 0; k < refs.size(); ++k) {
        const Ref& r = refs[k];
        if (!ve.step(r.x, r.cur[0], r.tot[0], y, &gpu)) { fprintf(stderr, "vector estimator: %s\n", ve.err.c_str()); return 1; }
        // bandingkan perubahan (out − x), bukan hanya out: x mendominasi out sehingga cos out terlalu longgar
        std::vector<float> dy(y.size()), dr(y.size());
        for (size_t i = 0; i < y.size(); ++i) { dy[i] = y[i] - r.x[i]; dr[i] = r.out[i] - r.x[i]; }
        const StCmp c = st_compare(y, r.out), cd = st_compare(dy, dr);
        worst = std::min(worst, cd.cs); gsum += gpu;
        printf("   langkah %zu (t=%.0f/%.0f): keluaran cos %.6f, maks |Δ| %.5f | perubahan cos %.6f, SNR %.1f dB | GPU %.1f ms\n",
               k, r.cur[0], r.tot[0], c.cs, c.mx, cd.cs, cd.snr, gpu);
    }
    printf("   %s (perubahan per langkah, cos minimum %.6f) | rata-rata GPU %.1f ms/langkah\n",
           worst >= 0.9999 ? "✓ LULUS" : worst >= 0.999 ? "~ hampir" : "✗ GAGAL", worst, gsum / refs.size());
    if (profil) {   // waktu GPU per jenis kernel, rata-rata 3 langkah (command buffer per kategori → total > jalur biasa)
        std::map<std::string, double> pr; double tot = 0;
        for (int r = 0; r < 3; ++r) {
            double g = 0;
            if (!ve.step(refs[0].x, refs[0].cur[0], refs[0].tot[0], y, &g, &pr)) { fprintf(stderr, "vector estimator: %s\n", ve.err.c_str()); return 1; }
            tot += g;
        }
        std::vector<std::pair<double, std::string>> rows;
        for (auto& kv : pr) rows.push_back({kv.second / 3, kv.first});
        std::sort(rows.rbegin(), rows.rend());
        printf("   profil per langkah (GPU, rata-rata 3×; total %.1f ms karena tiap kategori command buffer sendiri):\n", tot / 3);
        for (auto& r : rows) printf("     %-32s %6.2f ms  %5.1f%%\n", r.second.c_str(), r.first, 100.0 * r.first / (tot / 3));
    }
    // berantai: derau awal → semua langkah dengan keluaran kita sendiri
    std::vector<float> x = r0.x;
    auto tc = std::chrono::high_resolution_clock::now();
    for (size_t k = 0; k < refs.size(); ++k) {
        if (!ve.step(x, refs[k].cur[0], refs[k].tot[0], y, nullptr)) { fprintf(stderr, "vector estimator: %s\n", ve.err.c_str()); return 1; }
        x.swap(y);
    }
    const double chain_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tc).count();
    const StCmp cc = st_compare(x, refs.back().out);
    printf("   berantai %zu langkah: latent akhir cos %.6f, SNR %.1f dB, maks |Δ| %.5f | dinding %.0f ms\n", refs.size(), cc.cs, cc.snr, cc.mx, chain_ms);
    std::vector<uint8_t> z;
    std::vector<float> wref; std::vector<long> sw;
    if (st_read_file(dir + "/ref/vocoder_0.npz", z) && st_npz_get(z, "out_wav_tts", wref, sw)) {
        StVocoder voc;
        if (!voc.load(dir + "/vocoder.safetensors", ve.dev)) { fprintf(stderr, "vocoder: %s\n", voc.err.c_str()); return 1; }
        std::vector<float> wav;
        if (!voc.run(x, L, wav)) { fprintf(stderr, "vocoder: %s\n", voc.err.c_str()); return 1; }
        const StCmp cw = st_compare(wav, wref);
        printf("   + vocoder: gelombang akhir vs ONNX cos %.6f, SNR %.1f dB\n", cw.cs, cw.snr);
        if (!wav_out.empty() && write_wav16(wav_out, wav, 44100)) printf("   → %s\n", wav_out.c_str());
    }
    return 0;
}


// text encoder + duration predictor (CPU) terhadap acuan ONNX
static int text_test(const std::string& dir) {
    std::vector<uint8_t> z;
    std::vector<float> ids_f, sty, tm, ref_emb, sdp, dm, ref_dur; std::vector<long> s, se;
    if (!st_read_file(dir + "/ref/text_encoder_0.npz", z) || !st_npz_get(z, "in_text_ids", ids_f, s) ||
        !st_npz_get(z, "in_style_ttl", sty, s) || !st_npz_get(z, "in_text_mask", tm, s) || !st_npz_get(z, "out_text_emb", ref_emb, se)) {
        fprintf(stderr, "text_encoder_0.npz tidak ada / kunci hilang\n"); return 1;
    }
    for (float v : tm) if (v != 1.0f) { fprintf(stderr, "text_mask tidak penuh — belum didukung\n"); return 1; }
    std::vector<int> ids(ids_f.size());
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = int(ids_f[i]);
    StTextEncoder te;
    auto t0 = std::chrono::high_resolution_clock::now();
    if (!te.load(dir + "/text_encoder.safetensors")) { fprintf(stderr, "text encoder: %s\n", te.err.c_str()); return 1; }
    const double lte = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    std::vector<float> emb; double best = 1e30;
    for (int r = 0; r < 4; ++r) {
        auto t1 = std::chrono::high_resolution_clock::now();
        if (!te.run(ids, sty, emb)) { fprintf(stderr, "text encoder: %s\n", te.err.c_str()); return 1; }
        if (r) best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t1).count());
    }
    const StCmp c = st_compare(emb, ref_emb);
    printf("▸ text encoder (CPU): %zu token | muat %.0f ms | %.1f ms | vs ONNX cos %.6f, SNR %.1f dB, maks |Δ| %.5f %s\n",
           ids.size(), lte, best, c.cs, c.snr, c.mx, c.cs >= 0.9999 ? "✓ LULUS" : "✗ GAGAL");
    if (!st_read_file(dir + "/ref/duration_predictor_0.npz", z) || !st_npz_get(z, "in_text_ids", ids_f, s) ||
        !st_npz_get(z, "in_style_dp", sdp, s) || !st_npz_get(z, "in_text_mask", dm, s) || !st_npz_get(z, "out_duration", ref_dur, s)) {
        fprintf(stderr, "duration_predictor_0.npz tidak ada / kunci hilang\n"); return 1;
    }
    for (float v : dm) if (v != 1.0f) { fprintf(stderr, "text_mask tidak penuh — belum didukung\n"); return 1; }
    ids.assign(ids_f.size(), 0);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = int(ids_f[i]);
    StDurationPredictor dp;
    t0 = std::chrono::high_resolution_clock::now();
    if (!dp.load(dir + "/duration_predictor.safetensors")) { fprintf(stderr, "duration predictor: %s\n", dp.err.c_str()); return 1; }
    const double ldp = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    float dur = 0; best = 1e30;
    for (int r = 0; r < 4; ++r) {
        auto t1 = std::chrono::high_resolution_clock::now();
        if (!dp.run(ids, sdp, dur)) { fprintf(stderr, "duration predictor: %s\n", dp.err.c_str()); return 1; }
        if (r) best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t1).count());
    }
    const double rel = std::fabs(dur - ref_dur[0]) / std::max(1e-9, double(std::fabs(ref_dur[0])));
    printf("▸ duration predictor (CPU): muat %.0f ms | %.2f ms | durasi %.6f s vs ONNX %.6f s (selisih relatif %.2e) %s\n",
           ldp, best, dur, ref_dur[0], rel, rel <= 1e-4 ? "✓ LULUS" : "✗ GAGAL");
    return 0;
}


// ─── daemon: NDJSON lewat stdin/stdout (dipakai adapter supertonic-metal di python/bihaba_serve/tts.py) ─────────
//   ← {"ready": true, "voices": [...], "sample_rate": 44100, "load_ms": …}
//   → {"ids": [..], "voice": "F1", "speed": 1.05, "steps": 8, "seed": 123 (opsional), "out": "/tmp/x.pcm"}
//   ← {"ok": true, "samples": N, "dur": s, "ms": …}  (PCM16 mono 44.1 kHz mentah ditulis ke "out")
//   ← {"ok": false, "error": "…"}
static void emit_json(NSDictionary* d) {
    NSData* j = [NSJSONSerialization dataWithJSONObject:d options:0 error:nil];
    if (!j) j = [@"{\"ok\":false,\"error\":\"json\"}" dataUsingEncoding:NSUTF8StringEncoding];
    fwrite([j bytes], 1, [j length], stdout); fputc('\n', stdout); fflush(stdout);
}

static int serve(const std::string& model_dir, const std::string& weights_dir) {
    StPipeline p;
    if (!p.load(model_dir, weights_dir)) {
        emit_json(@{@"ready": @NO, @"error": [NSString stringWithUTF8String:p.err.c_str()]});
        return 1;
    }
    NSMutableArray* vs = [NSMutableArray new];
    for (auto& kv : p.voices) [vs addObject:[NSString stringWithUTF8String:kv.first.c_str()]];
    emit_json(@{@"ready": @YES, @"voices": vs, @"sample_rate": @(StPipeline::SR), @"load_ms": @(std::round(p.load_ms))});
    std::random_device rd;
    std::string line;
    while (std::getline(std::cin, line)) {
        @autoreleasepool {
            if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
            NSData* d = [NSData dataWithBytes:line.data() length:line.size()];
            NSDictionary* r = [NSJSONSerialization JSONObjectWithData:d options:0 error:nil];
            auto fail = [&](const std::string& m) { emit_json(@{@"ok": @NO, @"error": [NSString stringWithUTF8String:m.c_str()]}); };
            if (![r isKindOfClass:[NSDictionary class]] || ![r[@"ids"] isKindOfClass:[NSArray class]] || ![r[@"out"] isKindOfClass:[NSString class]]) {
                fail("permintaan harus berisi ids (array) dan out (path)"); continue;
            }
            std::vector<int> ids;
            for (id x in (NSArray*)r[@"ids"]) ids.push_back([x intValue]);
            std::string voice = [r[@"voice"] isKindOfClass:[NSString class]] ? [r[@"voice"] UTF8String] : "";
            if (voice.empty()) voice = p.voices.count("F1") ? "F1" : p.voices.begin()->first;
            auto it = p.voices.find(voice);
            if (it == p.voices.end()) { fail("suara '" + voice + "' tidak ada"); continue; }
            const float speed = [r[@"speed"] isKindOfClass:[NSNumber class]] ? [r[@"speed"] floatValue] : 1.05f;
            const int steps = [r[@"steps"] isKindOfClass:[NSNumber class]] ? [r[@"steps"] intValue] : 8;
            const uint64_t seed = [r[@"seed"] isKindOfClass:[NSNumber class]] ? uint64_t([r[@"seed"] unsignedLongLongValue])
                                                                              : (uint64_t(rd()) << 32) ^ uint64_t(rd());
            std::vector<float> wav; StPipeline::Stats st;
            if (!p.synth(ids, it->second, speed, steps, seed, wav, st)) { fail(p.err); continue; }
            std::vector<int16_t> pcm(wav.size());
            for (size_t i = 0; i < wav.size(); ++i) pcm[i] = int16_t(std::max(-1.0f, std::min(1.0f, wav[i])) * 32767.0f);
            FILE* f = fopen([r[@"out"] UTF8String], "wb");
            if (!f || fwrite(pcm.data(), 2, pcm.size(), f) != pcm.size()) { if (f) fclose(f); fail("gagal menulis keluaran"); continue; }
            fclose(f);
            emit_json(@{@"ok": @YES, @"samples": @(pcm.size()), @"sample_rate": @(StPipeline::SR), @"dur": @(st.dur), @"latent": @(st.L),
                        @"ms": @(std::round(st.ms * 10) / 10), @"te_ms": @(std::round(st.te_ms * 10) / 10),
                        @"ve_ms": @(std::round(st.ve_ms * 10) / 10), @"voc_ms": @(std::round(st.voc_ms * 10) / 10)});
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string vt, ve, tt, sv, wdir, wav, mode = "both";
        bool profil = false;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--vocoder-test" && i + 1 < argc) vt = argv[++i];
            else if (a == "--ve-test" && i + 1 < argc) ve = argv[++i];
            else if (a == "--text-test" && i + 1 < argc) tt = argv[++i];
            else if (a == "--serve" && i + 1 < argc) sv = argv[++i];
            else if (a == "--weights" && i + 1 < argc) wdir = argv[++i];
            else if (a == "--wav" && i + 1 < argc) wav = argv[++i];
            else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
            else if (a == "--profil") profil = true;
            else { fprintf(stderr, "argumen tidak dikenal: %s\n", a.c_str()); vt.clear(); ve.clear(); tt.clear(); sv.clear(); break; }
        }
        auto home = [](std::string& x) { if (!x.empty() && x[0] == '~') if (const char* h = getenv("HOME")) x = std::string(h) + x.substr(1); };
        if (!sv.empty()) {
            home(sv); home(wdir);
            return serve(sv, wdir.empty() ? sv + "/bihaba" : wdir);
        }
        if (!tt.empty()) {
            if (tt[0] == '~') if (const char* h = getenv("HOME")) tt = std::string(h) + tt.substr(1);
            return text_test(tt);
        }
        if (!ve.empty()) {
            if (ve[0] == '~') if (const char* h = getenv("HOME")) ve = std::string(h) + ve.substr(1);
            return ve_test(ve, wav, profil);
        }
        if (vt.empty()) {
            fprintf(stderr, "pakai: bihaba-supertonic --vocoder-test DIR_ACUAN [--mode half|f32|both] [--wav keluar.wav]\n"
                            "       bihaba-supertonic --ve-test DIR_ACUAN [--wav keluar.wav] [--profil]\n"
                            "       bihaba-supertonic --text-test DIR_ACUAN\n"
                            "       bihaba-supertonic --serve DIR_MODEL [--weights DIR_BOBOT]   (daemon NDJSON; bobot bawaan DIR_MODEL/bihaba)\n"
                            "  DIR_ACUAN = keluaran scripts/supertonic_ekstrak.py (vocoder.safetensors, ref/vocoder_0.npz)\n");
            return 2;
        }
        if (vt[0] == '~') if (const char* h = getenv("HOME")) vt = std::string(h) + vt.substr(1);
        if (mode != "half" && mode != "f32" && mode != "both") { fprintf(stderr, "--mode: half | f32 | both\n"); return 2; }
        int rc = 0;
        if (mode != "f32") rc |= vocoder_test(vt, mode == "half" ? wav : "", false);
        if (mode != "half") rc |= vocoder_test(vt, wav, true);
        return rc;
    }
}
