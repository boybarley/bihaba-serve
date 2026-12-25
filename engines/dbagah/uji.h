// Uji DBagah (dipanggil dari bihaba-qwen35): --uji-dbagah BERKAS [N] dan --acuan-draf BERKAS FOLDER.
// BERKAS: satu prompt per baris, "nama id id id ..." (dibuat scripts/dbagah/cek_dbagah.py).
// Ambang ditetapkan sebelum pengukuran pertama (25-12-2026):
//   jawaban  : sama dengan greedy biasa; bila berbeda, token pertama yang berbeda harus nyaris seri (selisih logit <= 0.125)
//   kecepatan: rata-rata rasio per prompt >= 1.5x decode biasa, dan tidak ada prompt di bawah 0.95x
#pragma once

struct DbPrompt { std::string name; std::vector<int32_t> ids; };
static std::vector<DbPrompt> db_prompts(const char* path, int vocab) {
    std::vector<DbPrompt> out;
    FILE* f = fopen(path, "r");
    if (!f) { fprintf(stderr, "✗ tidak bisa membuka %s\n", path); return out; }
    char* line = nullptr; size_t cap = 0;
    while (getline(&line, &cap, f) > 0) {
        DbPrompt p;
        char* sv = nullptr;
        for (char* t = strtok_r(line, " \t\r\n", &sv); t; t = strtok_r(nullptr, " \t\r\n", &sv)) {
            if (p.name.empty()) { p.name = t; continue; }
            const long v = strtol(t, nullptr, 10);
            if (v < 0 || v >= vocab) { fprintf(stderr, "✗ token id di luar vocab: %s\n", t); free(line); fclose(f); return {}; }
            p.ids.push_back(int32_t(v));
        }
        if (!p.ids.empty()) out.push_back(p);
    }
    free(line); fclose(f);
    return out;
}

static int uji_dbagah(Qwen35Engine& eng, const char* path, int n, const double cost[9]) {
    DBagah* const db = g_db;
    if (!db) { fprintf(stderr, "✗ --uji-dbagah butuh --draft FOLDER_DRAFT_MODEL\n"); return 1; }
    const auto ps = db_prompts(path, eng.vocab);
    if (ps.empty()) return 1;
    for (const auto& p : ps) if (int(p.ids.size()) + n + 9 > eng.max_seq) { fprintf(stderr, "✗ prompt %s terlalu panjang\n", p.name.c_str()); return 1; }
    SamplingConfig g; g.temperature = 0.0f;
    auto run = [&](const DbPrompt& p, int spec, DBagah* d) {
        g_db = d;
        eng.reset_states(); eng.ram_snap = StateSnapshot{};
        SpecStats s = generate_adaptive(eng, p.ids, 0, n, spec, g, cost, false, false);
        g_db = db;
        return s;
    };
    auto tps = [](const SpecStats& s) { return double(std::max<size_t>(s.tokens.size(), 1) - 1) * 1e3 / std::max(s.decode_ms, 0.01); };
    printf("== DBagah: greedy, sampai %d token, terbaik dari 2 kali\n", n);
    printf("%-10s %7s %7s %7s %6s | %6s %7s %7s | %s\n", "prompt", "biasa", "n-gram", "DBagah", "rasio", "ronde", "terima", "ms/draf", "jawaban");
    double sr = 0.0, mr = 1e9, tb = 0.0, td = 0.0;
    bool same_ok = true;
    run(ps[0], 0, nullptr);                                          // pemanasan
    run(ps[0], 7, db);
    db->pol = DbPolicy{};
    for (const auto& p : ps) {
        SpecStats a = run(p, 0, nullptr), b = run(p, 7, nullptr), c = run(p, 7, db);
        SpecStats a2 = run(p, 0, nullptr), b2 = run(p, 7, nullptr), c2 = run(p, 7, db);
        const double va = std::max(tps(a), tps(a2)), vb = std::max(tps(b), tps(b2)), vc = std::max(tps(c), tps(c2));
        if (tps(c2) > tps(c)) std::swap(c, c2);
        std::string ket = "identik";
        for (const SpecStats* s : {&c, &c2}) {
            size_t i = 0;
            while (i < s->tokens.size() && i < a.tokens.size() && s->tokens[i] == a.tokens[i]) ++i;
            if (i == s->tokens.size() && i == a.tokens.size()) continue;
            if (i >= s->tokens.size() || i >= a.tokens.size()) { ket = "PANJANG BERBEDA"; same_ok = false; break; }
            // seberapa dekat kedua token itu di model target sendiri? (prefill sampai tepat sebelum titik berbeda)
            std::vector<int32_t> q = p.ids;
            q.insert(q.end(), a.tokens.begin(), a.tokens.begin() + long(i));
            int pos = 0, re = 0; int32_t ti[64]; float tv[64];
            eng.reset_states();
            eng.prefill_incremental(q, 0, pos, re, true, ti, tv);
            float x = -1e30f, y = -1e30f;
            for (int k = 0; k < 64; ++k) { if (ti[k] == a.tokens[i]) x = tv[k]; if (ti[k] == s->tokens[i]) y = tv[k]; }
            const float gap = std::fabs(x - y);
            char bf[96]; snprintf(bf, sizeof bf, "beda di token %zu, selisih logit %.4f%s", i, gap, gap <= 0.125f ? " (nyaris seri)" : " ✗");
            ket = bf;
            if (!(gap <= 0.125f)) { same_ok = false; break; }
        }
        const double r = vc / va;
        sr += r; mr = std::min(mr, r); tb += 1.0 / va; td += 1.0 / vc;
        printf("%-10s %7.1f %7.1f %7.1f %5.2fx | %6d %7.2f %7.1f | %s\n", p.name.c_str(), va, vb, vc, r, c.db_rounds,
               double(std::max<size_t>(c.tokens.size(), 1) - 1) / std::max(c.steps, 1), c.db_rounds ? c.db_ms / c.db_rounds : 0.0, ket.c_str());
        fflush(stdout);
    }
    const double ar = sr / double(ps.size());
    printf("kalibrasi keyakinan selector -> diterima:");
    for (int i = 0; i < 10; ++i) if (db->pol.tot[i] >= 1.0) printf(" %.2f:%.2f", 0.1 * i + 0.05, db->pol.acc[i] / db->pol.tot[i]);
    printf("\n");
    const bool ok = same_ok && ar >= 1.5 && mr >= 0.95;
    printf("rata-rata rasio %.2fx (ambang 1.5) | terendah %.2fx (ambang 0.95) | waktu total %.2fx | jawaban %s\n", ar, mr, tb / td, same_ok ? "✓" : "✗");
    printf("▸ uji-dbagah: %s\n", ok ? "LULUS" : "GAGAL");
    return ok ? 0 : 1;
}

// Apakah verifikasi beberapa token sekaligus memilih token yang sama dengan langkah satu token? Tidak memakai draft model:
// jawaban greedy M = 1 diputar ulang dalam blok 2, 3, 4 dan 8 (draf sempurna), lalu tiap argmax dibandingkan.
//   "tok nama id..."                       jawaban greedy M = 1
//   "seri nama i a b selisih"              posisi yang dua token teratasnya berjarak <= 0.5 logit
//   "balik nama jalur i a b selisih"       posisi yang argmax-nya berbeda; selisih = keunggulan a atas b pada M = 1
// Jalur "8lama" = blok 8 dengan kernel sebelum DBagah (BIHABA_VB8=0).
static int titik_seri(Qwen35Engine& eng, const char* path, int n) {
    const auto ps = db_prompts(path, eng.vocab);
    if (ps.empty()) return 1;
    const RepRowsParams rp{};
    for (const auto& p : ps) {
        if (int(p.ids.size()) + n + 9 > eng.max_seq) { fprintf(stderr, "✗ prompt %s terlalu panjang\n", p.name.c_str()); return 1; }
        std::vector<int32_t> t, ti;                       // t[i+1] = argmax sesudah t[i]; ti/tv: top-64 langkah itu
        std::vector<float> tv;
        int pos0 = 0, re = 0;
        eng.reset_states(); eng.ram_snap = StateSnapshot{};
        t.push_back(eng.prefill_incremental(p.ids, 0, pos0, re));
        for (int i = 0; i < n && !eng.is_eos(t.back()); ++i) {
            int32_t o = 0, k[64]; float v[64];
            eng.run_step_m(&t[size_t(i)], 1, pos0 + i, &o, true, rp, nullptr, true, k, v);
            t.push_back(o);
            ti.insert(ti.end(), k, k + 64); tv.insert(tv.end(), v, v + 64);
        }
        const int L = int(t.size()) - 1;
        printf("tok %s", p.name.c_str());
        for (int32_t x : t) printf(" %d", x);
        printf("\n");
        for (int i = 0; i < L; ++i) {
            const float d = tv[size_t(i) * 64] - tv[size_t(i) * 64 + 1];
            if (d <= 0.5f) printf("seri %s %d %d %d %.4f\n", p.name.c_str(), i + 1, ti[size_t(i) * 64], ti[size_t(i) * 64 + 1], d);
        }
        const bool sv = eng.vb8;
        const struct { const char* nama; int M; bool vb8; } jalur[] = {{"2", 2, true}, {"3", 3, true}, {"4", 4, true}, {"8", 8, true}, {"8lama", 8, false}};
        for (const auto& j : jalur) {
            eng.vb8 = sv && j.vb8;
            eng.reset_states(); eng.ram_snap = StateSnapshot{};
            int q = 0;
            eng.prefill_incremental(p.ids, 0, q, re);
            for (int i = 0; i + j.M <= L; i += j.M) {
                int32_t o[8];
                eng.run_step_m(&t[size_t(i)], j.M, q + i, o, true, rp);
                eng.pending_dn_commit = j.M;              // semua "draf" benar → seluruh blok dipakai
                for (int m = 0; m < j.M; ++m) {
                    const int32_t a = t[size_t(i + m + 1)];
                    if (o[m] == a) continue;
                    float x = -1e30f, y = -1e30f;
                    for (int k = 0; k < 64; ++k) {
                        if (ti[size_t(i + m) * 64 + size_t(k)] == a) x = tv[size_t(i + m) * 64 + size_t(k)];
                        if (ti[size_t(i + m) * 64 + size_t(k)] == o[m]) y = tv[size_t(i + m) * 64 + size_t(k)];
                    }
                    printf("balik %s %s %d %d %d %.4f\n", p.name.c_str(), j.nama, i + m + 1, a, o[m], x - y);
                }
            }
        }
        eng.vb8 = sv;
        fflush(stdout);
    }
    return 0;
}

// --uji-ekor ULANG: prefill prompt pendek, cara lama (satu potongan GEMM) lawan ekor per 8 baris (Qwen35Engine::pf_ekor).
// Ambang, ditetapkan sebelum pengukuran pertama (25-12-2026):
//   kecepatan: rata-rata waktu untuk 12..56 token <= 0.80x cara lama; tidak ada panjang yang lebih lambat dari 1.03x
//   kebenaran: token pertama sama; bila berbeda, selisih logit kedua token <= 0.125 (nyaris seri)
static int uji_ekor(Qwen35Engine& eng, int ulang) {
    if (eng.is_moe || eng.q4 || !eng.vb8) { printf("uji-ekor: hanya model qwen35 dense dengan kernel VB8\n"); return 1; }
    // teks alami: lanjutan greedy model sendiri, mulai dari satu token
    const RepRowsParams rp{};
    std::vector<int32_t> t{16};
    eng.reset_states();
    for (int i = 0; i < 520; ++i) { int32_t o = 0; eng.run_step_m(&t[size_t(i)], 1, i, &o, true, rp); t.push_back(o); }
    struct Hasil { double ms; int32_t id, ti[64]; float tv[64]; };
    auto baca = [&](int n, int geser, bool on) {
        Hasil h{};
        const std::vector<int32_t> p(t.begin() + geser, t.begin() + geser + n);
        int pos = 0, re = 0;
        eng.pf_ekor_on = on;
        eng.reset_states(); eng.ram_snap = StateSnapshot{};
        const auto t0 = std::chrono::steady_clock::now();
        h.id = eng.prefill_incremental(p, 0, pos, re, true, h.ti, h.tv);
        h.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return h;
    };
    const bool sv = eng.pf_ekor_on;
    baca(64, 0, false); baca(40, 0, true);                           // pemanasan
    printf("== prefill pendek, terbaik dari %d\n%5s %9s %9s %7s %6s | %s\n", ulang, "token", "lama ms", "ekor ms", "rasio", "ekor", "token pertama");
    double jml = 0.0, buruk = 0.0; int nj = 0; bool sama = true;
    for (int n : {4, 9, 12, 16, 20, 26, 32, 40, 48, 56, 58, 60, 64, 72, 80, 88, 96, 100, 104, 112, 120, 128, 140, 200, 264, 300}) {
        double a = 1e18, b = 1e18; std::string ket = "sama";
        for (int u = 0; u < ulang; ++u) {
            const Hasil x = baca(n, 37 * u, false), y = baca(n, 37 * u, true);
            a = std::min(a, x.ms); b = std::min(b, y.ms);
            if (x.id == y.id) continue;
            float p = -1e30f, q = -1e30f;
            for (int k = 0; k < 64; ++k) { if (x.ti[k] == x.id) p = x.tv[k]; if (x.ti[k] == y.id) q = x.tv[k]; }
            char bf[96]; snprintf(bf, sizeof bf, "BERBEDA, selisih logit %.4f%s", p - q, p - q <= 0.125f ? " (nyaris seri)" : " ✗");
            ket = bf; sama = sama && p - q <= 0.125f;
        }
        eng.pf_ekor_on = true;
        const double r = b / a;
        if (n >= 12 && n <= 56) { jml += r; ++nj; }
        buruk = std::max(buruk, r);
        printf("%5d %9.1f %9.1f %6.2fx %6d | %s\n", n, a, b, r, eng.pf_ekor(n), ket.c_str());
        fflush(stdout);
    }
    eng.pf_ekor_on = sv;
    const bool ok = sama && jml / nj <= 0.80 && buruk <= 1.03;
    printf("12..56 token: rata-rata %.2fx (ambang 0.80) | terburuk %.2fx (ambang 1.03) | token pertama %s\n", jml / nj, buruk, sama ? "✓" : "✗");
    printf("▸ uji-ekor: %s\n", ok ? "LULUS" : "GAGAL");
    return ok ? 0 : 1;
}

// Hanya kecepatan, untuk dibandingkan dengan engine lain: median dari `ulang` kali per prompt. Baris "laju nama tok/s terima".
static int laju_dbagah(Qwen35Engine& eng, const char* path, int n, int ulang, const double cost[9]) {
    if (!g_db) { fprintf(stderr, "✗ --laju-dbagah butuh --draft FOLDER_DRAFT_MODEL\n"); return 1; }
    const auto ps = db_prompts(path, eng.vocab);
    if (ps.empty()) return 1;
    SamplingConfig g; g.temperature = 0.0f;
    auto run = [&](const DbPrompt& p) {
        eng.reset_states(); eng.ram_snap = StateSnapshot{};
        return generate_adaptive(eng, p.ids, 0, n, 7, g, cost, false, false);
    };
    run(ps[0]);                                                      // pemanasan
    g_db->pol = DbPolicy{};
    for (const auto& p : ps) {
        std::vector<double> v, a;
        for (int i = 0; i < ulang; ++i) {
            const SpecStats s = run(p);
            const double t = double(std::max<size_t>(s.tokens.size(), 1) - 1);
            v.push_back(t * 1e3 / std::max(s.decode_ms, 0.01)); a.push_back(t / std::max(s.steps, 1));
        }
        std::sort(v.begin(), v.end()); std::sort(a.begin(), a.end());
        const size_t m = v.size() / 2;
        printf("laju %s %.2f %.2f\n", p.name.c_str(), v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]), a[m]);
        fflush(stdout);
    }
    return 0;
}

// Simpan masukan dan keluaran satu ronde draf per prompt, untuk dibandingkan dengan implementasi acuan (fp32).
static int acuan_draf(Qwen35Engine& eng, const char* path, const std::string& dir) {
    DBagah* const db = g_db;
    if (!db) { fprintf(stderr, "✗ --acuan-draf butuh --draft FOLDER_DRAFT_MODEL\n"); return 1; }
    const auto ps = db_prompts(path, eng.vocab);
    if (ps.empty()) return 1;
    for (const auto& p : ps) {
        if (int(p.ids.size()) > db->window - 1) { printf("  %s dilewati (lebih panjang dari jendela)\n", p.name.c_str()); continue; }
        eng.reset_states(); eng.ram_snap = StateSnapshot{};
        int pos = 0, re = 0;
        const int32_t nx = eng.prefill_incremental(p.ids, 0, pos, re);
        int32_t out[7]; float conf[7];
        db->draft(nx, pos, out, conf);
        FILE* f = fopen((dir + "/" + p.name + ".draf").c_str(), "wb");
        if (!f) { fprintf(stderr, "✗ tidak bisa menulis ke %s\n", dir.c_str()); return 1; }
        const int32_t hd[4] = {pos, db->n_tap, db->H, nx};
        fwrite(hd, 4, 4, f);
        fwrite([eng.tap_buf contents], 2, size_t(pos) * size_t(db->n_tap) * size_t(db->H), f);   // reset → posisi 0 = slot 0
        fwrite([db->b_xn contents], 2, size_t(7) * size_t(db->H), f);
        for (int s = 0; s < 7; ++s) fwrite((const int32_t*)[eng.b_top64_ids contents] + s * 64, 4, DBagah::TOPK, f);
        fwrite(out, 4, 7, f);
        fwrite(conf, 4, 7, f);
        fclose(f);
        printf("  %-10s %d token | draf %.1f ms (GPU %.1f, termasuk konteks prompt)\n", p.name.c_str(), pos, db->last_ms, db->last_gpu);
    }
    return 0;
}
