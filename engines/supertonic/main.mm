// bihaba-supertonic — port Metal Supertonic 3 (Created by Boy Barley, Bihaba — Team Pasai Aceh)
//
// Tahap 2a: vocoder. Uji terhadap acuan ONNX (scripts/supertonic_ekstrak.py):
//   ./build/bihaba-supertonic --vocoder-test ~/bihaba-acuan/supertonic [--mode half|f32|both] [--wav /tmp/voc.wav]
// half = GEMM half (cepat), f32 = GEMM float32 (presisi); both (bawaan) menjalankan keduanya.
// Membaca <dir>/vocoder.safetensors dan <dir>/ref/vocoder_0.npz (in_latent → out_wav_tts).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include "vocoder.h"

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

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string vt, wav, mode = "both";
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--vocoder-test" && i + 1 < argc) vt = argv[++i];
            else if (a == "--wav" && i + 1 < argc) wav = argv[++i];
            else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
            else { fprintf(stderr, "argumen tidak dikenal: %s\n", a.c_str()); vt.clear(); break; }
        }
        if (vt.empty()) {
            fprintf(stderr, "pakai: bihaba-supertonic --vocoder-test DIR_ACUAN [--mode half|f32|both] [--wav keluar.wav]\n"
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
