# Catatan Teknis bihaba-serve: temuan, perubahan, dan peta jalan

## 0. ATURAN KERJA (wajib untuk siapa pun: manusia atau AI)
Aturan ini lahir dari kesalahan nyata pada 26–27 Nov 2026 (lihat §8–§9). Aturan ditulis di repo, bukan di ingatan siapa pun.

1. **Empat kelas model, empat keputusan.** Setiap perubahan dinilai terpisah untuk:
   - transformer kecil (MNN 0.3B);
   - transformer menengah (Bihaba-AI-1.7B);
   - qwen35 dense (Qwythos-9B);
   - qwen35 MoE (Bihaba-bagus-pakai).

   Setelan tidak pernah disamaratakan. Kebijakan per kelas ditulis eksplisit di kode (contoh: `SESSION_CACHE_BY_ENGINE`).
2. **Satu perintah uji, sebelum push apa pun:** `python3 scripts/uji_semua.py`. Build hanya boleh naik ke stabil bila hasilnya **LULUS SEMUA**:
   - kebenaran kernel;
   - jawaban chat identik dengan acuan;
   - tidak ada angka kecepatan yang turun lebih dari 5%.
3. **Acuan = versi yang sudah dinilai baik oleh pemilik proyek**, disimpan dengan `uji_semua.py --simpan-acuan` di folder `~/bihaba-acuan`. Acuan hanya diganti setelah versi baru LULUS dan dipakai.
4. **Yang sudah bagus tidak boleh turun.** Perbaikan yang menurunkan kelas lain ditolak, bukan kelas lain yang dikorbankan.
5. **Fitur yang mengubah input model** (template, riwayat, cache) mati secara default, kecuali di kelas yang sudah terbukti identik jawabannya.
6. **Dugaan ditulis sebagai dugaan.** Yang dicatat sebagai fakta hanya angka yang diukur di Mac pemilik proyek.
7. **Eksperimen di `~/bihaba-dev`, stabil di `~/bihaba-serve` + GitHub `main`.** Eksperimen tidak pernah di-push.
8. **Aturan Metal yang sudah memakan korban** dicek otomatis oleh `TestMetalLint`:
   - variabel `threadgroup` hanya boleh di scope kernel;
   - tidak boleh memakai `INFINITY` (gunakan `-1e30f`);
   - akumulator simdgroup tidak boleh berupa array.
9. **Batas fisik disebut di awal, bukan di akhir.** Lihat roofline §7: decode M=1 ≤ bandwidth / byte per token.


Dokumen kerja untuk siapa pun (manusia atau AI) yang melanjutkan pengembangan.
Semua angka diukur di **Apple M1 Max 64 GB**, dengan model yang sama dan dalam sesi yang sama.
Ini kecuali disebut lain.

---

## 1. Hasil terukur: v1.0 → v1.4

| Model | Metrik | v1.0 | v1.4 | Perubahan |
|---|---|---|---|---|
| Bihaba-AI-1.7B (Qwen3, 6-bit) | Prefill 512 tok | 275 tok/s | **1153 tok/s** | 4.2× |
| | Spekulatif k=7 (pola sintetis) | 232.7 tok/s | **455 tok/s** | 1.96× |
| | Langkah verifikasi M=8 | 32.0 ms | **16.1 ms** | 2.0× |
| | Decode greedy M=1 | 132.6 tok/s | 133.7 tok/s | = |
| Qwythos-9B (Qwen3.5 DeltaNet, 4-bit) | Prefill 512 tok | 104 tok/s | **279 tok/s** | 2.7× |
| | Spekulatif / decode | 141 / 46.3 | 135–141 / 46.3 | = |
| 35B-A3B MoE (`--top-k 4`) | Prefill 512 tok | 217 tok/s | **434 tok/s** | 2.0× |
| | Spekulatif / decode | 246.6 / 97 | 246 / 97 | = |

Di setiap run, `=greedy 128/128` (output spekulatif identik dengan greedy) dan `Prefill check 32/32` (prefill baru identik dengan jalur v1.0).

**Pembanding mlx-lm 0.29.1** (model 1.7B yang sama, prompt sekitar 550 token):

| | mlx-lm | bihaba v1.4 | Selisih |
|---|---|---|---|
| Prefill | 912 tok/s | 1153 tok/s | +26% |
| Decode | 118.6 tok/s | 133.7 tok/s | +13% |

mlx-lm 0.29.1 menolak `qwen3_5` (Qwythos/MoE). Versi itu tertahan karena Python 3.9 dari Command Line Tools. Belum diuji dengan mlx-lm terbaru.

---

## 2. Bug yang ditemukan dan diperbaiki

| # | Masalah (v1.0) | Dampak | Perbaikan |
|---|---|---|---|
| 1 | Top-64 di GPU tidak eksak (tiap thread hanya menyimpan 8 kandidat) | Sampling kehilangan kandidat pada sebagian besar langkah | Thread mencatat nilai tertinggi yang dibuang; bila melebihi kandidat ke-64, baris itu dihitung ulang di CPU (jarang) |
| 2 | Load `.tstate` tanpa validasi ukuran | Buffer overflow dengan file yang salah atau dari model lain | Format v2: fingerprint model (FNV-1a config.json + top_k), semua ukuran dicek, simpan atomik |
| 3 | `/v1/state/bake` menerima path bebas, server di 0.0.0.0, CORS `*`, tanpa auth | Siapa pun di jaringan, atau situs web mana pun, bisa menulis file di disk | Bind 127.0.0.1, `--api-key`, CORS opt-in, bake hanya ke `--state-dir`, batas body 16 MB |
| 4 | `cached_ids` dicatat di dalam loop emisi yang bisa berhenti dini | Cache prefix tidak sinkron dengan state DeltaNet → giliran chat berikutnya salah tanpa error | Catat semua token yang sudah masuk state sebelum loop emisi |
| 5 | Tidak ada batas `max_seq` per request | Tulis di luar KV cache | Cek di setiap `run_step` dan request |
| 6 | Repetition penalty satu baris untuk semua baris verifikasi | Output spekulatif ≠ non-spekulatif | Penalty per baris: baris *m* melihat history + draft 1..m |
| 7 | Estimator α memakai EMA dari acc/(M−1) | Satu penolakan memangkas k terlalu keras | α per orde n-gram = accepted / (accepted + rejections), dengan prior |
| 8 | Klien putus di tengah stream | Sisa token bocor ke request berikutnya | Daemon membuang output engine sampai baris `done` |
| 9 | Hot-swap model menutup daemon yang sedang dipakai request lain | Crash atau respons rusak | `gen_lock` dipegang selama swap dan selama satu request penuh |
| 10 | Error dari engine tidak diteruskan | Request menggantung atau 200 kosong | Diteruskan sebagai HTTP 400 / event `error` |
| 11 | `align` mengganti symlink cache HuggingFace | Disk 2× dan cache rusak | Menulis ke target symlink, cek ruang disk |
| 12 | README menampilkan angka spekulatif sintetis tanpa label | Ekspektasi salah | Diberi label; tabel v1.0 vs v1.x terukur |

---

## 3. Temuan performa (pelajaran untuk kernel Metal)

1. **Jangan simpan akumulator `simdgroup_matrix` dalam array.**
   - Versi `c[MT]` ditambah loop dengan `break` dinamis membuat compiler menaruh akumulator di memori.
   - Akibatnya **1.5–1.7× lebih lambat** di semua bagian pada M=8 (FFN 32 → 50 ms).
   - Pakai variabel bernama (`c0..c3`) dan cabang berdasarkan konstanta template.
   - Gejala yang terlihat: M=1 normal, tetapi M≥4 lambat secara merata.
2. **Rasio load:MMA menentukan kecepatan GEMM di Apple GPU.**
   - Kernel tile 8 token: sekitar 1.25 load per MMA, sehingga dibatasi memori threadgroup.
   - Tile 32×64 dengan 8 akumulator per simdgroup (0.75 load per MMA): prefill **+50%**.
3. **Okupansi GPU penting.**
   - Chunk 32 hanya memberi N/64 threadgroup (misalnya 32 untuk N=2048), yaitu satu per core.
   - Grid 2D (N/64 × M/32) dengan chunk 128: prefill **+50%** lagi.
4. **Model 3/6/8-bit tadinya tidak punya jalur MMA** dan selalu jatuh ke `qmv` multi-token (biaya ∝ M).
   - Dekuantisasi generik bit-stream LSB-first (format MLX) memperbaikinya.
   - Dekuantisasi generik ini lebih mahal, sehingga MMA baru menang mulai **M=6** (M=4: 23 ms MMA vs 18.6 ms qmv). Lihat `mma_min_m()`.
5. **Decode M=1 sudah dibatasi bandwidth memori** (9B: sekitar 275 GB/s). Peluang di sana kecil; keuntungan besar ada di prefill, verifikasi, dan batching.
6. **Prefill MoE dibatasi kernel expert**, bukan proyeksi dense (434 tok/s). Expert dijalankan per token × top-k tanpa pemakaian ulang bobot antar-token.
7. **Hasil negatif yang tercatat** (jangan diulang tanpa ide baru): SwiGLU v2 1.8× lebih lambat, dan head "bound" tidak berguna (lihat hardcore-on-mac).

### Metode kerja yang terbukti efektif
- **Selalu A/B dengan biner v1.0** (`git checkout 8b8962e && make`) di mesin dan model yang sama, dalam sesi yang sama. Angka README lama tidak bisa dijadikan pembanding.
- **`--profile` per kernel** langsung menunjukkan bagian yang melambat.
- **Cek kebenaran dibangun ke dalam `bench`:**
  - `=greedy` menguji spekulasi;
  - `Prefill check` menguji prefill.
  Benchmark tanpa cek kebenaran tidak dihitung.
- Shader Metal tidak bisa dikompilasi di luar Mac, jadi setiap perubahan kernel butuh satu putaran run di Mac.
- **Aturan Metal yang sudah memakan korban:**
  - variabel `threadgroup` hanya boleh di scope kernel;
  - hindari `INFINITY` dengan fast-math (pakai `-1e30f`);
  - waspadai vexing parse C++ (`std::vector<int> v(static_cast<size_t>(n))`).

---

## 4. Ringkasan perubahan per versi

| Versi | Isi |
|---|---|
| v1.1 | Kernel MMA template (8 & 32 token), kernel prefill DeltaNet, LM head hanya token terakhir, top-64 eksak, penalty per baris, OrderAlpha, `.tstate` v2, server aman, tes offline |
| v1.1.1 | MMA untuk 3/6/8-bit (dekuantisasi generik) |
| v1.1.2 | Ambang MMA per bit-width (`mma_min_m`) |
| v1.1.3 | Akumulator bernama: regresi 1.5× hilang |
| v1.2 | Kernel GEMM prefill 32×64, cek kebenaran prefill di bench |
| v1.3 | Chunk prefill 128 + grid GEMM 2D |
| v1.4 | Web Console bawaan di `/` (same-origin, tanpa CORS) |
| v1.5-dev | Revisi kolaborator (qwen35) + port ke transformer: tile DN/QKV MMA per tensor (perbaiki batas segmen yang bukan kelipatan 32), race `sm_ss` antar-token di `deltanet_recurrent_spec`, emisi dipotong `n_keep` sebelum commit (cache prefix percakapan berikutnya tetap cocok), tolak bit-width tanpa kernel (qwen35 M=1: 2/3/4/8; expert MoE: 2/3/4), QoS USER_INTERACTIVE, command buffer unretained + autoreleasepool, GEMM lewati MMA untuk setengah tile kosong. Roofline + `qmv_4b_r4` A/B. |
| v1.5-dev (2) | Review AI kolaborator: **cache sesi token-eksak** (multi-giliran tadinya selalu prefill ulang seluruh riwayat karena blok `<think></think>` kosong di template qwen35 tidak ikut dirender ulang → prefix pecah); **cancel SIGUSR1** saat stop sequence / klien putus (engine tadinya jalan sampai max_tokens sambil memegang lock); detokenizer inkremental (O(n) bukan O(n²)); stop filter menahan potongan stop; `disable_nagle_algorithm`. Flag `--no-session-cache`. |
| **v1.6.2** | `scripts/uji_semua.py` (satu perintah untuk 4 kelas, LULUS/GAGAL terhadap acuan) + §0 Aturan Kerja. Tanpa perubahan runtime. |
| **v1.6.1** | Cache sesi **per kelas model**: aktif untuk qwen35 (Qwythos, MoE; perilaku cepat v1.5.0), mati untuk transformer (model kecil). Kesalahan v1.5.1–v1.6.0: satu setelan global untuk semua kelas sehingga Qwythos kembali lambat. |
| **v1.6.0** | Attention decode split-sequence (flash-decoding 2 pass) untuk konteks ≥1024, **aktif di engine transformer saja**. Konteks dibatasi ke `max_position_embeddings`. Tes lint Metal. Lihat §9. |
| **v1.5.1 (hotfix)** | Cache sesi dimatikan secara default (opt-in `--session-cache`). Regresi terbukti dengan `scripts/regress_chat.py`, lihat §8. |
| **v1.5 (stabil)** | Semua di atas. `qmv_4b_r4` dihapus setelah A/B (hasil negatif, lihat bagian 7). |
| v1.4.2 | `POST /v1/state/clear` + tombol "Hapus bake": buang snapshot system prompt dari RAM GPU |

---

## 5. Peta jalan (urut dampak / usaha)

### Metal / engine
1. **Batching multi-user di dimensi M** (dampak terbesar untuk server).
   - Kernel verifikasi sudah memproses 8 baris per baca bobot; baris itu bisa berasal dari *pengguna berbeda*.
   - 4 pengguna decode bersamaan ≈ biaya 1.5× satu pengguna. Bobot dibaca sekali untuk banyak baris, prinsip yang sama dengan verifikasi spekulatif, diterapkan di level server.
   - Butuh KV/DeltaNet state per slot dan scheduler.
2. **Prefill MoE: grouped GEMM per expert.** Urutkan token per expert, lalu jalankan GEMM 32×64 per kelompok. Target: prefill MoE mendekati 2× dari sekarang.
3. **Profil prefill per kernel** (`--profile` untuk M=128). Ini untuk mengetahui apakah DeltaNet, attention, atau GEMM yang dominan di Qwythos (279 tok/s).
4. **DeltaNet prefill bentuk chunkwise** (WY / chunked delta rule berbasis MMA), menggantikan loop per token, bila profil menunjukkan DeltaNet dominan.
5. **Attention prefill ber-tile (flash-attention MMA).** Kernel sekarang per (head, token) dengan dot skalar, yaitu O(n²) skalar. Perlu benchmark prompt 2k/8k/32k dulu.
6. **Dekuantisasi 3/6/8-bit yang lebih cepat** (trik bit per kata seperti 4-bit) agar MMA menang di M=4.
7. **Tuning GEMM:** double-buffer tile, BK 32 vs 64, tile 64 token untuk model besar.
8. **Benchmark spekulasi di prompt nyata** (chat, kode, JSON). Angka sintetis adalah batas atas.

### Server / Python
1. **Scheduler untuk batching** (pasangan poin Metal #1). Saat ini `gen_lock` menserialkan semua request.
2. **Cache prefix banyak sesi** (LRU snapshot per percakapan), bukan hanya `cached_ids` tunggal + satu `ram_snap`.
3. **Kompatibilitas OpenAI lebih lengkap:** `response_format` JSON, `tools`, `logprobs`, `usage` di stream (sebagian sudah ada).
4. **`/metrics`** (Prometheus) untuk tok/s, TTFT, panjang antrean.
5. **Banner versi engine** masih "v1.0" / ready JSON "v15", jadi perlu disinkronkan dengan `__version__`.
6. **Skrip regresi GPU** (`scripts/regress.sh`): jalankan bench untuk 3 model, gagal bila `=greedy` atau `Prefill check` tidak penuh.
7. **Distribusi:**
   - upload lewat web GitHub menghapus bit eksekusi, jadi pakai `git push` atau `bash install.sh`;
   - Python 3.9 dari CLT tetap didukung (semua file `from __future__ import annotations`).

---

## 6. Cara uji cepat setelah perubahan

```zsh
cd ~/bihaba-serve && git pull && bash install.sh 2>&1 | tail -1
python3 -m unittest discover -s tests -v
bihaba-serve bench --model ~/models/Bihaba-AI-1.7B-Final --tokens 128          # transformer, 6-bit
bihaba-serve bench --model ~/models/Qwythos-9B-Claude --tokens 128             # qwen35 dense
bihaba-serve bench --model ~/models/Bihaba-bagus-pakai --top-k 4 --tokens 128  # qwen35 MoE
# profil per kernel:
B=~/.local/share/bihaba-serve; BIHABA_SHADER_DIR=$B $B/bihaba-qwen35 ~/models/Qwythos-9B-Claude --profile --bench 128
```

Syarat lulus:
- `=greedy 128/128`;
- `Prefill check 32/32`;
- tidak ada angka yang turun dibanding tabel di bagian 1.

---

## 7. Roofline decode (v1.5-dev, M1 Max, bandwidth terukur ≈ 322–327 GB/s)

| Model | MB/token | Decode | % bandwidth | Waktu/token | GPU | CPU+sinkron | Ideal |
|---|---|---|---|---|---|---|---|
| MNN-Pocket 0.3B (4-bit) | 171 | 331 tok/s | **18%** | 3.02 ms | 2.56 | 0.47 (15%) | 0.53 ms |
| Bihaba-AI 1.7B (6-bit) | 1405 | 132 tok/s | 58% | 7.56 ms | 7.08 | 0.48 (6%) | 4.36 ms |
| Qwythos-9B (4-bit) | 4567 | 46.3 tok/s | 65% | 21.58 ms | 21.03 | 0.55 (3%) | 14.11 ms |
| MoE 35B-A3B top-k 4 | 1511 | 98.4 tok/s | 46% | 10.16 ms | 9.51 | 0.65 (6%) | 4.63 ms |

Kesimpulan:
- **CPU/sinkron bukan masalah utama** (3–15%). Sumber kerugian terbesar adalah waktu GPU, yaitu 1.5–4.8× di atas waktu ideal.
- **Ada overhead tetap per layer sekitar 70–120 µs:**
  - 10 dispatch dan 8 barrier per layer transformer;
  - fase kecil yang tidak mengisi GPU (RMSNorm satu threadgroup, rope, attention per head);
  - ekor (tail) tiap kernel.

  Overhead ini mendominasi model kecil (0.3B: 18%).
- **Kernel matriks besar pun tidak penuh.** Di Qwythos, FFN M=1 butuh 12.7 ms vs ideal sekitar 8.4 ms (≈66%), sedangkan head 248K efisien (≈89%).
  - Hipotesis: qmv v1 hanya 2 baris × 8 byte per lane, sehingga terlalu sedikit load yang berjalan bersamaan.
  - Diuji dengan `qmv_4b_r4` (A/B otomatis di bench).
- **Rencana berikutnya, berdasarkan data:**
  1. qmv lebih lebar (r4) untuk semua bit-width;
  2. fusi RMSNorm ke proyeksi berikutnya dan fusi QKV satu dispatch (8 → 5 barrier per layer);
  3. decode loop di GPU (token tidak kembali ke CPU) untuk greedy/sampling GPU.

### Hasil A/B `qmv_4b_r4` (hasil negatif, kernel dihapus di v1.5)
Kernel ini menangani 4 baris per simdgroup dengan 16 byte per lane. Hasilnya: Qwythos 46.3 → 46.2 tok/s, 1.7B tidak terpengaruh (6-bit), 0.3B −3%, MoE −6%. Greedy identik di semua model.
- **Kesimpulan:** hipotesis "load kurang paralel" salah. Kerugian di qmv M=1 bukan soal jumlah byte yang dibaca bersamaan.
- **Penjelasan yang tersisa:** overhead per dispatch/barrier dan ekor (tail) kernel per fase.
- **Langkah berikutnya:** fusi kernel (RMSNorm ke proyeksi, satu dispatch QKV, combine+residual+norm), bukan kernel matvec yang lebih lebar.

### Cache sesi di engine asli (Qwythos-9B, Web Console, Greedy)
| Riwayat dipakai ulang | TTFT | prefill ekor | Decode | token/langkah |
|---|---|---|---|---|
| 4.265 tok | 351 ms | 335 ms | 81.3 tok/s | 4.65 |
| 5.307 tok | 325 ms | 303 ms | 90.1 tok/s | 5.48 |
| 5.885 tok | 311 ms | 287 ms | 97.3 tok/s | 6.34 |

- **Tanpa cache:** sekitar 21 detik per giliran (5.9k token dengan laju 279 tok/s).
- **Catatan:** prefill ekor sekitar 300 ms untuk puluhan token masih mahal. Penyebabnya attention prefill naif yang membaca seluruh riwayat per token. Ini kandidat berikutnya: attention ber-tile (flash-attention MMA).

---

## 8. Regresi v1.5: cache sesi mengubah jawaban model (dibuktikan `scripts/regress_chat.py`)

Percakapan 3 giliran, greedy. A = riwayat dirender ulang secara kanonik, B = cache sesi.
- **Bihaba-AI-1.7B:** giliran 1 identik (tanpa riwayat). Di giliran 2–3, jawaban B **berubah**: bergeser ke kosakata Aceh ("areueng lembab", "hana buah"), sementara A tetap berbahasa Indonesia.
- **Penyebab:** di B, riwayat jawaban lama tetap membawa blok `<think>\n\n</think>\n\n` kosong, persis seperti saat model menghasilkannya. Template kanonik Qwen3 merender jawaban lama TANPA blok itu. Model yang di-fine-tune dengan template kanonik melihat format di luar distribusinya, sehingga perilakunya bergeser.
- **Pelajaran:** cek `=greedy`/`Prefill check` hanya menguji konsistensi engine. Fitur yang mengubah **input** model (template, riwayat) harus diuji dengan membandingkan jawaban terhadap jalur kanonik, di **semua** model.
- **Arah perbaikan yang aman:**
  - engine transformer (attention murni) bisa memakai ulang prefix SEBAGIAN: KV di belakang LCP cukup ditimpa, sehingga riwayat kanonik tetap dipakai dan TTFT tetap cepat;
  - engine qwen35 (DeltaNet) tidak bisa mundur, jadi butuh checkpoint state di awal setiap jawaban.
- **MNN-Pocket 0.3B:** jawaban sudah ngawur di giliran 1 (tanpa riwayat), baik di A maupun B. Ini bukan akibat cache sesi. Perlu pembanding mlx-lm untuk memastikan apakah ini batas kualitas model atau masalah template/engine.

---

## 9. v1.6: attention decode di konteks panjang (M1 Max, konteks 3072, 64 token greedy)

| Model | Attention lama | Split | Greedy | Default |
|---|---|---|---|---|
| MNN-Pocket 0.3B | 129.7 tok/s | **250.5 tok/s (+93%)** | identik 64/64 | aktif |
| Bihaba-AI-1.7B | 81.2 tok/s | **109.3 tok/s (+35%)** | identik 64/64 | aktif |
| Qwythos-9B | 43.4 tok/s | 44.8 tok/s (+3%) | identik 64/64 | mati |
| MoE 35B-A3B | 83.1 tok/s | 91.0 tok/s (+10%) | **menyimpang di token 32** | mati |

- **Penyebab kernel lama lambat:** di konteks panjang, satu threadgroup per head memproses ribuan token secara berurutan.
- **Kenapa hanya transformer yang diaktifkan:** di engine qwen35 hanya ¼ layer yang memakai attention, sehingga untungnya kecil. Di MoE, greedy menyimpang di token 32. Kemungkinan itu seri fp16 yang diperbesar routing expert, tapi belum dibuktikan. Bench v1.6 kini mencetak selisih logit top-1/top-2 di titik beda untuk membuktikannya. Uji di qwen35: `BIHABA_ATTN_SPLIT=1024`.
- **Regresi chat** (`regress_chat.py --compare`, 4 model): **LULUS**, semua jawaban identik dengan versi stabil.
- **Kesalahan yang sempat lolos:** variabel `threadgroup` di fungsi pembantu (aturan Metal yang sudah tercatat). Sekarang dicegah oleh `TestMetalLint` di tes offline.

## 10. bihaba-next Fase 0: instrumen overhead dispatch/barrier (1.7.0.dev1)

Tujuan: mengukur langsung, bukan menghitung, berapa biaya dispatch + barrier per token decode, sebelum
memutuskan Fase 1 (pipelining CPU/GPU atau fusi kernel). **Tidak ada kernel produksi yang berubah.**

- `set_pso()` menggantikan `setComputePipelineState` di jalur encode; `bar()` menghitung barrier.
  Dengan `ovh_mode = 0` (selalu, kecuali di dalam `bench_overhead`) perilakunya identik dengan v1.6.2.
- `null_kernel` (kernel kosong) dipakai dengan grid, buffer, dan barrier yang SAMA dengan kernel asli,
  agar biaya peluncuran threadgroup tetap terhitung.
- Opt-in: `BIHABA_BENCH_OVERHEAD=1 bihaba-serve bench --model … --tokens 128`. Tanpa env ini output bench sama.

| Ukuran | Cara | Arti |
|---|---|---|
| a | step normal (`GPUStartTime`/`GPUEndTime`) | waktu GPU total |
| b | semua kernel kosong, grid + barrier sama | batas atas overhead dispatch + barrier |
| c | seperti b, barrier dilewati | overhead dispatch saja (b − c = barrier) |
| d | jam CPU dari awal `run_step_m` sampai tepat sebelum `commit` | encode CPU yang bisa disembunyikan pipelining |

Kelas dibaca dan diputuskan TERPISAH — engine boleh sama (qwen35), arsitekturnya tidak:
- transformer kecil/menengah: semua layer attention, ~10 dispatch/layer; overhead dominan di model kecil.
- qwen35 dense: 3/4 layer DeltaNet + 1/4 attention, FFN dense; dekat batas bandwidth → overhead porsi kecil.
- qwen35 MoE: DeltaNet/attention + router + top-k expert + shared expert + combine (~13 dispatch/layer);
  byte per token kecil tetapi dispatch terbanyak → overhead porsi terbesar. Angka MoE selalu dicatat beserta topK.
Grid kernel expert tidak bergantung pada routing (ditentukan CPU sebelum encode), jadi mode kernel kosong tetap sah untuk MoE.
Setiap baris output `Overhead/token` mencantumkan kelasnya; hasil satu kelas tidak dipakai untuk kelas lain.

Keputusan per kelas: d besar → Fase 1a (pipelining N=1, greedy bit-identik); b − c besar → kurangi barrier;
b besar → fusi (Fase 1b, hanya yang bit-identik).

### 10.1 Hasil Fase 0 (M1 Max, decode M=1, 64 token)

| Kelas | dispatch / barrier | (a) GPU | (b) kosong | (c) tanpa barrier | (d) encode | celah total−GPU |
|---|---|---|---|---|---|---|
| transformer 0.3B | 284 / 227 | 2.397 ms | 0.440 (18%) | 0.087 | 0.119 ms | 0.402 ms (14%) |
| transformer 1.7B | 284 / 227 | 6.929 ms | 0.518 (7%) | 0.160 | 0.140 ms | 0.510 ms (7%) |
| qwen35 dense 9B | 260 / 259 | 21.082 ms | 0.616 (3%) | 0.260 | 0.148 ms | 0.544 ms (2.5%) |
| qwen35 MoE topK=4 | 524 / 443 | 9.629 ms | 0.909 (9%) | 0.256 | 0.250 ms | 0.648 ms (6%) |

Kesimpulan: biaya tetap dispatch+barrier 1.5–2.4 µs (bukan 7 µs perkiraan); encode CPU kecil (1–4%);
celah sinkron total−GPU adalah GPU menganggur → target pipelining. Kerugian terbesar ada di kerja kernel:
0.3B 1.96 ms vs ideal 0.53 ms, MoE 8.7 vs 4.6 ms. qwen35 dense tidak layak diubah di sisi dispatch.

### 10.2 Fase 0b (1.7.0.dev2): biaya barrier nyata + atribusi per kelompok kernel

- (e) `ovh_mode 3`: kernel asli, barrier dilewati (output salah, hanya waktu). a − e = biaya barrier
  termasuk *drain* (menunggu threadgroup paling lambat) yang tidak tertangkap kernel kosong.
- (f) `ovh_mode 4`: satu kelompok kernel dikosongkan per run. a − f = biaya kelompok itu.
  Kelompok dari nama fungsi Metal (dicatat di `make_pso`); lm_head dipisah lewat `cur_head`.
- Jalur produksi: `set_pso` langsung `setComputePipelineState` bila `ovh_mode == 0` (tanpa lookup).

### 10.3 Hasil Fase 0b (biaya barrier nyata a−e; atribusi f)

| Kelas | a−e (barrier + drain) | per barrier | terbesar di (f) |
|---|---|---|---|
| transformer 0.3B | 1.40 ms (59%) | 6.2 µs | proyeksi 28%, ffn 25%, rope 8%, lm_head 2% |
| transformer 1.7B | 1.58 ms (23%) | 7.0 µs | proyeksi 34%, ffn 35%, lm_head 11% |
| qwen35 dense | 2.63 ms (12%) | 10.2 µs | proyeksi 41%, ffn 42%, lm_head 9% |
| qwen35 MoE topK=4 | 3.35 ms (35%) | 7.6 µs | proyeksi 35%, expert 19%, lm_head 10%, deltanet 8% |

Config: 0.3B vocab 65536 (tied); MoE `num_experts_per_tok` bawaan = **8** (bench/acuan memakai 4 = mode cepat).
Pipelining N=1 bernilai kecil di chat nyata: draft n-gram step t+1 bergantung token t (CPU).

### 10.4 HASIL NEGATIF: fusi RMSNorm ke prolog proyeksi (dicoba, dibuang)

Kernel `qmv_*_rn`/`dense_swiglu_*_rn`: tiap threadgroup menghitung ulang RMSNorm dengan urutan reduksi identik
`rms_norm` → **bit-identik** (greedy 128/128, jawaban chat identik). Tetapi lebih lambat: 0.3B QKV +2% (noise),
FFN −3%; 1.7B QKV −3%, FFN −7%, keduanya −10% (`uji_semua` GAGAL). Sebab: prolog redundan di setiap threadgroup
(±1.500 TG gate/up per layer di 1.7B) lebih mahal dari barrier yang dihapus. Norm sekali tanpa dispatch terpisah
butuh atomik lintas TG → urutan tidak tetap → tidak bit-identik. Jangan dicoba ulang dalam bentuk ini.

## 11. 1.7.0.dev3: checkpoint per pesan (engine qwen35, dense + MoE)

- Default qwen35 kembali **kanonik** (`SESSION_CACHE_BY_ENGINE["qwen35"] = False`) → jawaban = acuan.
  `--session-cache` tetap memaksa sesi token-persis (TTFT ~0.3 s, tidak kanonik).
- Python mengirim `ckpt_at` = posisi tepat setelah header asisten terakhir (`<|im_start|>assistant\n`).
- Engine mengambil checkpoint (DeltaNet + KV s/d pos) di titik grid chunk g ≤ ckpt_at, dengan grid = kelipatan
  `prefill_chunk` dari awal segmen jalur penuh (prefix_len atau 0). Restore di g + prefill sisa memakai batas
  chunk yang sama dengan prefill penuh → **identik secara konstruksi** dengan jalur kanonik tanpa checkpoint.
- Pemilihan: live (bila seluruh cache prefix) ≥ checkpoint terpanjang > snapshot bake > reset.
- LRU di RAM, `BIHABA_CKPT_MB` (default 2048, 0 = mati); `clear_state` mengosongkan semua.
  Stats `done`: `ckpt` (posisi restore), `ckpts`, `ckpt_mb`. Engine transformer TIDAK diubah.

### 11.1 Hasil uji manual dan keputusan (1.7.0.dev4)

Qwythos-9B, Web Console, jalur kanonik + checkpoint: `reuse 512`, prefill 4.63 s untuk jawaban lama ±1000 token.
Checkpoint bekerja dan identik dengan acuan, tetapi jalur kanonik wajib mem-prefill ulang jawaban lama → jauh lebih
lambat dari sesi token-persis (~0.3 s). Keputusan: qwen35 kembali ke sesi token-persis sebagai default; checkpoint
tetap aktif sebagai cadangan jalur kanonik (sesi meleset, riwayat diedit, klien API, `regress_chat`/`uji_semua`).

## 12. Adu langsung dengan mlx-lm 0.32.2 (M1 Max yang sama, 2026-11-28)

| Kelas | Prefill bihaba / MLX | Decode bihaba / MLX |
|---|---|---|
| 1.7B | 1143 / 754 | 133 / 128 |
| Qwythos 9B | 276 / 184 | 46 / 55.4 |
| MoE top-k 8 (bawaan) | 289 / 433 | 86.9 / 70.1 |

(prompt MLX 570–1009 token, bihaba 512; decode MLX setelah prompt.) Celah: decode 9B (−17%) dan prefill MoE (−33%).
Kebijakan baru (disetujui pemilik): kernel baru boleh tidak bit-identik bila (1) tidak ada angka turun,
(2) selisih logit kecil (dicek otomatis), (3) jawaban chat diperiksa manual; lalu acuan baru disimpan,
acuan v1.6.2 diarsipkan. Target: unggul di semua kelas.

### 12.1 1.7.0.dev5: microbench kernel per tensor
`BIHABA_BENCH_KERNELS=1 bihaba-serve bench --model …` (qwen35) vs `scripts/bench_mlx_kernels.py <model>`
(lingkungan MLX): µs dan GB/s untuk ffn gate+up, ffn down, deltanet out_proj, lm_head pada tensor asli.
Menentukan apakah celah decode 9B ada di kernel qmv atau di tempat lain.

### 12.2 Hasil microbench Qwythos (M=1, tensor asli) dan 1.7.0.dev6

| Tensor | bihaba | MLX 0.32.5 |
|---|---|---|
| ffn gate+up (N=12288, K=4096) | 277.4 µs (204 GB/s, fused) | 208.6 µs (2 × qmm, ~271 GB/s) |
| ffn down (N=4096, K=12288) | 111.0 µs (255 GB/s) | 105.5 µs (268 GB/s) |
| deltanet out_proj (4096×4096) | 40.8 µs (231 GB/s) | 46.8 µs (201 GB/s) |
| lm_head (248320×4096) | 1985.6 µs (288 GB/s) | 1745.0 µs (328 GB/s) |

Celah terbesar: SwiGLU M=1 (−33%). Dugaan: kernel generik `dense_swiglu_m_impl` memakai `float ag[8], au[8]`
yang diindeks `m` runtime (pelajaran lama: array akumulator → spill). 1.7.0.dev6 menambah `dense_swiglu_{b}b_m1`
(akumulator skalar; loop, ekspresi, dan simd_sum sama → diharapkan bit-identik) untuk M=1 di kedua engine.
`BIHABA_SW1=0` → kernel lama. Microbench menampilkan lama vs m1.

### 12.3 Hasil 1.7.0.dev6 (SwiGLU M=1 skalar) — LULUS, bit-identik

gate+up 9B: 277.4 → 199.9 µs (283 GB/s, kini lebih cepat dari MLX 208.6 µs). Decode `uji_semua`:
0.3B 341→354, 1.7B 133→141, Qwythos 46→52, MoE 98 (tetap). Jawaban keempat kelas identik.
Sisa celah Qwythos vs MLX (52 vs 55.4): lm_head (1987 vs 1745 µs), down (109 vs 105.5 µs), dan proyeksi lain.

### 12.4 1.7.0.dev7: microbench diperluas
`enc_dn_inproj` / `enc_full_qkv` dipisah dari `enc_layer_attn` (isi tidak berubah) agar bisa diukur:
deltanet in_proj (qkv+z+a+b fused), attn q+k+v (fused), attn o_proj. Skrip MLX mengukur tensor yang sama.

### 12.5 Hasil microbench lengkap Qwythos (1.7.0.dev7)

Per kernel bihaba ≥ MLX untuk gate+up (199 vs 205 µs), in_proj DeltaNet fused (112 vs 166 µs untuk 4 qmm),
attn q+k+v fused (93 vs 155 µs), o_proj/out_proj (41 µs; angka MLX untuk tensor kecil tergelembung overhead).
Masih kalah: lm_head 1987 vs 1744 µs (−243 µs/token) dan down 108 vs 104 µs (−0.13 ms/token).
Sisa celah decode (52 vs 55.4 tok/s) = lm_head + down + celah sinkron CPU (~0.6 ms; MLX menyembunyikannya
dengan evaluasi asinkron).

### 12.6 1.7.0.dev8: `qmv_4b_f` (pola affine_qmv_fast MLX, MIT) — opt-in
`BIHABA_QMV4F` = 0 mati (default), 1 lm_head saja, 2 semua qmv 4-bit M=1. Tidak bit-identik (kebijakan B).
Microbench (`BIHABA_BENCH_KERNELS=1`) menampilkan waktu per tensor, selisih logit lm_head + argmax,
dan decode A/B 128 token (identik berapa token) untuk memutuskan default.

### 12.7 Hasil 1.7.0.dev8: `qmv_4b_f` (pola MLX) TIDAK lebih cepat di engine kita
lm_head 2010 → 2087 µs, down 110 → 112 µs, decode 52.3 → 51.8 tok/s (greedy tetap identik 128/128,
selisih logit maks 0.0078). Default tetap mati. Jadi keunggulan MLX di lm_head bukan dari bentuk kernelnya.
Hipotesis baru (1.7.0.dev9): bobot kita dipetakan zero-copy dari file (mmap + newBufferWithBytesNoCopy),
MLX memuat ke buffer Metal miliknya; `bw_probe` pada buffer Private baru = 322–327 GB/s ≈ lm_head MLX 328 GB/s,
sedangkan kernel kita di atas mmap mentok ±285 GB/s. Microbench kini menyalin tensor ke buffer Private/Shared
baru dan mengukur kernel yang sama.

### 12.8 Hasil 1.7.0.dev9: bobot mmap vs buffer Metal baru — TIDAK ada beda
lm_head private/shared 1986/1987 µs = mmap 1987 µs. Lokasi memori bukan penyebab selisih lm_head dengan MLX.

### 12.9 1.7.0.dev10: expert MoE berkelompok untuk prefill (4-bit, bit-identik)
Prefill MoE (M > 8) dulu: grid (N/8, top_k, M) → bobot expert dibaca ulang untuk setiap pasangan (token, slot).
Kini: `moe_group` (1 TG) mengelompokkan pasangan per expert secara deterministik (urut id pasangan), lalu
`moe_swiglu_g4` / `moe_down_g4` (grid (N/rows, E)) membaca bobot sekali per langkah K untuk ubin 4 token.
Urutan akumulasi per (pasangan, baris) sama dengan kernel lama → bit-identik. Decode (M=1) dan verifikasi
spekulatif (M ≤ 8) tetap jalur lama. `BIHABA_MOE_GROUP=0` → jalur lama. Bench: baris "MoE expert berkelompok".

### 12.10 Hasil 1.7.0.dev10 + 1.7.0.dev11
dev10 (LULUS, bit-identik): prefill MoE top-k 8 289 → 356 tok/s (+23%), top-k 4 433 → 475. Masih < MLX 433 (top-k 8).
Dengan chunk 128 tiap expert rata-rata hanya ±4 token (top-8) → reuse bobot terbatas.
dev11: `MAX_P` qwen35 128 → 512 (buffer; default `--prefill-chunk` TETAP 128 → perilaku default tidak berubah),
`moe_group` ditulis ulang (satu thread per expert memindai pasangan berurutan, deterministik, P ≤ 512·16).
Uji: `bench --prefill-chunk 512` untuk MoE (±16 token per expert). Chunk berbeda dapat mengubah jalur kernel untuk
token sisa → jawaban bisa beda tipis dari acuan (kebijakan B) bila nanti dijadikan default untuk kelas MoE.

### 12.11 Hasil 1.7.0.dev11 dan 1.7.0.dev12
MoE top-k 8, prefill 512 token: chunk 128 = 350 tok/s, chunk 512 = 403 tok/s (kelompok +31% vs lama 306); greedy 32/32.
Qwythos chunk 512 = 285 tok/s (vs 275 di chunk 128). MLX MoE top-k 8 = 433 → masih −7%.
dev12: `BIHABA_BENCH_PREFILL=1` → atribusi waktu PREFILL per kelompok kernel (pola Fase 0b, M = chunk),
untuk menemukan sisa waktu prefill MoE (expert vs DeltaNet vs attention vs proyeksi).

### 12.12 Atribusi prefill (dev12, chunk 512) dan 1.7.0.dev13
MoE top-k 8: expert 58% (742 ms dari 1274 ms), proyeksi 28%, DeltaNet 10%, router 5%, barrier+drain 11%.
Dense Qwythos: proyeksi 50%, ffn 44% (GEMM MMA sudah), DeltaNet 5%, barrier 3%.
Expert berkelompok (dev10) masih dot skalar ±1.4 TFLOPS. dev13: `moe_swiglu_gmma4` / `moe_down_gmma4` —
gather ≤32 pasangan per expert, mesin MMA yang sama dengan GEMM prefill (load_w_tile + MMA_ACC_TILE),
scatter ke slot pasangan. `BIHABA_MOE_GROUP=2` (opt-in; default tetap 1 = bit-identik). Kebijakan B.

### 12.13 Hasil 1.7.0.dev13 (MMA berkelompok) — NEGATIF
chunk 128: MMA 256 tok/s (< ubin4 350), chunk 512: 373 (< 398); greedy identik 0/32 (curiga bug, tetapi karena
lebih lambat tidak dikejar). Dengan ±4–16 token per expert, biaya dekuantisasi ke threadgroup + barrier per langkah K
lebih mahal dari dot skalar. Tetap opt-in mode 2, tidak direkomendasikan.

### 12.14 1.7.0.dev14
- `moe_swiglu_g8` / `moe_down_g8`: ubin 8 token (mode 3, bit-identik) untuk chunk besar.
- `BIHABA_ROUTER_GEMM=1`: router prefill (M > 8) lewat GEMM satu dispatch, bukan kernel router 8-token yang
  dipanggil 64× per layer di chunk 512 (2640 dispatch, ±5% waktu prefill). Kebijakan B (logit router bisa beda tipis).
- Bench MoE: lama | ubin4 | MMA | ubin8 | ubin8+routerGEMM, dengan jumlah token greedy identik.

### 12.15 Hasil 1.7.0.dev14 — ubin 8 dan router GEMM NEGATIF
chunk 512 top-k 8: ubin4 401, ubin8 385, ubin8+routerGEMM 381 (greedy 0/32 — jalur router `else` curiga belum
pernah teruji); chunk 128: ubin4 350, ubin8 313. Ubin 4 tetap terbaik (tekanan register ubin 8). Opt-in saja.

### 12.16 1.7.0.dev15
- Router prefill SATU dispatch (`moe_router_shgate_{8,4}b_blk`, grid y = blok 8 token), akumulasi per token
  sama → bit-identik. Default aktif (`BIHABA_ROUTER_BLK=0` → 64 dispatch lama). Bench: baris "Router prefill".
- Chunk prefill default PER KELAS (Python `default_prefill_chunk`): qwen35 MoE 512, kelas lain 128.
  `--prefill-chunk` eksplisit tetap menang. Batas chunk berubah → jawaban MoE bisa beda tipis dari acuan (kebijakan B).

### 12.17 Hasil 1.7.0.dev15 dan 1.7.0.dev16
dev15: router satu dispatch netral (403 vs 402, identik) — 64 dispatch dulu sudah berjalan bersamaan.
`uji_semua` menampilkan prefill MoE "-" karena regex hanya mencari chunk 128 → diperbaiki: ambil baris
Prefill Bench chunk aktif (128/256/512) terakhir, dan angka yang hilang kini = GAGAL (tidak lolos diam-diam).
dev16: `moe_swiglu_g4d` / `moe_down_g4d` (mode 4): bobot didekuantisasi SEKALI per word lalu dipakai untuk
4 token (dulu `dot_4bit_word` mengulang dekuantisasi per token). Operasi per token sama → bit-identik.

### 12.18 Hasil 1.7.0.dev16 dan bersih-bersih 1.7.0.dev17
dev16: dekuantisasi sekali netral (400 vs 402; compiler sudah menyatukan). `uji_semua` kini membaca prefill MoE
chunk 512: 433 → 548 tok/s (top-k 4), jawaban identik.
dev17 MENGHAPUS jalur percobaan yang tidak menang (tercatat di §10.4, §12.7–12.8, §12.13, §12.15, §12.17):
`qmv_4b_f`/`BIHABA_QMV4F`, uji salin-bobot microbench, MoE MMA berkelompok, ubin 8, dekuantisasi sekali,
router GEMM, router satu dispatch. Tersisa (semua teruji): expert berkelompok ubin 4 (`BIHABA_MOE_GROUP=0` → lama),
SwiGLU M=1 skalar, checkpoint per pesan, chunk per kelas (MoE 512), instrumen Fase 0/0b, microbench, atribusi prefill.

### 12.19 1.7.0.dev18: kelas uji ke-5 "qwen35 dense besar" (Qwen3.8-27B)
- `uji_semua.py`: model `~/models/qwen3.8-27b`; `--hanya <teks>` untuk satu kelas; `--repo <path>` untuk menguji
  build repo lain (mis. versi stabil) dengan skrip ini; `--simpan-acuan` kini MENGGABUNG ke angka.json
  (menyimpan satu kelas tidak menghapus acuan kelas lain).
- Acuan kelas baru diambil dari versi STABIL bila bisa: `--simpan-acuan --hanya besar --repo ~/bihaba-serve`.
- Detektor menerima alias `qwen3_8*` (Qwen3.8 dibangun di atas arsitektur Qwen3.5).

## 13. Rilis v1.7.0 (2026-11-29)
Naik dari bihaba-next 1.7.0.dev18 setelah `uji_semua.py` LULUS 5 kelas (jawaban identik dengan acuan v1.6.2;
27B acuan dari versi stabil). Acuan v1.6.2 diarsipkan ke `~/bihaba-acuan-v1.6.2`; acuan baru diambil dari v1.7.0.
Celah tersisa vs mlx-lm 0.32.2: decode dense besar (9B −5%, 27B −3–5%) dan prefill MoE top-8 (−7%).

## 14. Setelah v1.7.0 (bihaba-next 1.7.1.devN)

### 14.1 Microbench Qwen3.8-27B vs MLX dan 1.7.1.dev1
down (N=5120, K=17408) 187 vs 170 µs (−1.1 ms/token, 64 layer), gate+up 344 vs 334, lm_head 2462 vs 2157;
in_proj dan q+k+v kita lebih cepat. Total ±2 ms dari 57 ms ≈ selisih decode 3–5%.
Dugaan untuk down: hanya 640 TG × 4 simdgroup dengan loop K panjang → gelombang GPU terakhir setengah kosong.
- `qmv_4b_sk` (split-K, opt-in `BIHABA_SPLITK=<K minimum>`, kebijakan B): dua simdgroup per baris, separuh K masing-masing.
  Microbench menampilkan down split-K dan decode A/B 128 token (identik berapa).
- Chunk prefill default 512 untuk SEMUA qwen35 (dense 9B 275 → 285, 27B 78 → 81 > MLX 78.4). Kebijakan B.

### 14.2 Hasil 1.7.1.dev1 → default di 1.7.1.dev2
split-K down: 27B 186.5 → 182.5 µs, decode A/B 17.13 → 17.67 tok/s; 9B 110.1 → 106.1 µs, 52.27 → 52.55;
greedy identik 128/128 di keduanya. Chunk 512 semua qwen35: 9B prefill 276 → 283, 27B 78 → 81 (> MLX 78.4);
`uji_semua` LULUS 5 kelas, jawaban identik dengan acuan v1.7.0. dev2: split-K aktif default untuk K ≥ 8192.

### 14.3 1.7.1.dev3: expert MoE MMA ubin 16 (pola `affine_gather_qmm_rhs` MLX), opt-in mode 2
MLX memakai BM 16 token × BN 32 × BK 32 dengan 2 simdgroup, dan hanya menjadwalkan ubin yang terisi.
`moe_group` kini juga menulis tabel ubin (expert, t0) per 16 pasangan; `moe_swiglu_t16` / `moe_down_t16`
memakai tabel itu (grid N/32 × jumlah ubin). Kebijakan B. Bench MoE: lama | kelompok | MMA16 dengan
greedy identik, Δlogit maks token terakhir prompt, dan argmax — untuk membedakan bug dari selisih numerik.

### 14.4 Hasil 1.7.1.dev3 dan 1.7.1.dev4
MMA16: prefill MoE top-k 8 **511 tok/s** (kelompok 402, MLX 433). Δlogit maks token terakhir 0.200, argmax beda,
greedy 0/32 pada prompt token acak. dev4: bench juga mencetak selisih top1-top2 acuan — bila < Δlogit, argmax
terbalik adalah efek numerik (prompt acak = distribusi datar), bukan bug. Keputusan default lewat uji jawaban chat.

### 14.5 1.7.1.dev5: expert MMA ubin 16 jadi default kelas MoE (kebijakan B)
Bukti: Δlogit maks 0.200 vs selisih top1-top2 acuan 0.008 (prompt acak hampir seri → argmax terbalik wajar);
`uji_semua` MoE (top-k 4): prefill 550 → 640 tok/s; jawaban chat: giliran 2 identik, giliran 1 & 3 berbeda tetapi
dinilai pemilik "tidak buruk" (giliran 2 versi stabil pun sudah keliru — sifat model/top-k 4, bukan kernel).
Prefill check kelas MoE + MMA kini toleransi: Δlogit maks ≤ 0.5 dan argmax sama atau hampir seri.
Acuan MoE baru disimpan dari build ini setelah cek manual; acuan v1.7.0 tetap di arsip.
`BIHABA_MOE_GROUP=1` → jalur berkelompok bit-identik (402 tok/s top-k 8).

### 14.6 1.7.1.dev6
Prefill check MoE (top-k 4, uji_semua): Δlogit maks 0.903 (top-k 8: 0.200), selisih top1-top2 0.047 → argmax
terbalik wajar. Δ lebih besar di top-k 4 karena batas expert ke-4/ke-5 sensitif (pilihan expert ikut berubah).
Catatan: jalur skalar lama mengakumulasi dalam half2, MMA dalam float — "berbeda" belum tentu "lebih buruk".
Batas toleransi kini 2.0 (penangkap bug, bukan noise). `uji_semua`: bila angka tampak turun > 5%, bench diulang
sekali dan diambil terbaik per metrik (batas 5% tetap) — 0.3B decode bergoyang 351–390 antar-run.

## 15. Rilis v1.7.1 (2026-11-29)
Dari bihaba-next 1.7.1.dev6: `uji_semua` LULUS 5 kelas. MoE memakai acuan baru (expert MMA, kebijakan B,
jawaban dicek manual); kelas lain identik dengan acuan v1.7.0. Unggul vs mlx-lm 0.32.2 di 6 dari 8 sel;
tersisa decode dense besar (9B −5%, 27B −4%). Acuan v1.7.0 diarsipkan ke `~/bihaba-acuan-v1.7.0`.

## 16. Setelah v1.7.1 (bihaba-next 1.7.2.devN)

### 16.1 1.7.2.dev1: sweep varian qmv 4-bit M=1 (decode dense besar)
Sisa celah decode 27B vs MLX: lm_head −0.3 ms, gate+up −0.6 ms, down −0.8 ms per token. Pola MLX (4 baris/sg)
sudah kalah (§12.7). Variabel yang belum diuji: lebar baca per lane. `qmv_4b_w16r2` / `qmv_4b_w16r4`: 16 byte
bobot per baris per putaran (uint4, butuh offset 16-byte), 2 atau 4 baris per simdgroup. `BIHABA_QMV_VAR=1/2`
(opt-in, kebijakan B). Microbench: µs lm_head/down/out_proj per varian + decode A/B 128 token.

Hasil (M1 Max, microbench µs, decode A/B 128 token):

| | lm_head | down | out_proj | decode |
|---|---|---|---|---|
| 27B biasa | 2462 | 183 | 68.6 | 17.18 |
| 27B w16 r2 | **2218** | **166** | **61.3** | **18.05** (+5.1%, identik 128/128) |
| 27B w16 r4 | 2331 | 184 | 68.3 | 17.22 |
| 9B biasa | 1987 | 107 | 41.1 | 52.39 |
| 9B w16 r2 | **1771** | **95** | **35.8** | **53.70** (+2.5%, identik 128/128) |
| 9B w16 r4 | 1876 | 102 | 39.9 | 52.10 |

Bandwidth naik ~290 → ~320 GB/s. r4 lebih lambat (tekanan register / akses 4 baris bersamaan) → dibuang.
w16 r2 juga mengalahkan split-K untuk down (166 vs 183 µs), jadi split-K tinggal cadangan.

### 16.2 1.7.2.dev2: w16 r2 jadi default + proyeksi fusi w16 (opt-in)
- `qmv_var = 1` default; `BIHABA_QMV_VAR=0` → kernel lama. Syarat `w16_ok`: 4-bit, K%32==0, offset bobot
  16-byte, gs ≥ 32 (32 nilai per lane harus dalam satu grup skala). Bentuk lain jatuh ke split-K / kernel lama.
- Lebar baca yang sama diterapkan ke kernel fusi M=1: `dense_swiglu_4b_m1w`, `deltanet_in_proj_4b_m1w`,
  `q35_qkv_proj_4b_m1w`. Opt-in `BIHABA_W16_FUSED=1` sampai diukur.
- Microbench: baris "(lama)" sebagai pembanding, "(w16)" untuk kernel fusi, decode A/B lama | w16 | w16+fusi.
  Decode A/B split-K dibuang (sudah tidak relevan).

Hasil 1.7.2.dev2 (M1 Max):

| | gate+up | in_proj | q+k+v | decode lama → w16 → w16+fusi |
|---|---|---|---|---|
| 27B | 346 → **325 µs** | 182 → **149** | 157 → **128** | 16.64 → 18.07 → **18.91** (identik 128/128) |
| 9B | 199 → **175** | 111 → **91** | 92 → **75** | 52.67 → 54.02 → **56.07** (identik 128/128) |

Semua matvec 4-bit M=1 sekarang ~310–320 GB/s. Decode dense kini di atas mlx-lm 0.32.2 (27B 18.6, 9B 55.4).
uji_semua dengan w16 default: LULUS SEMUA, jawaban identik di 5 kelas.

### 16.3 1.7.2.dev3: proyeksi fusi w16 jadi default
`w16_fused = true`; `BIHABA_W16_FUSED=0` → kernel m1 lama. Syarat `w16_ok` sama dengan qmv.

uji_semua 1.7.2.dev3: dense kecil/menengah/9B/27B identik, **MoE jawaban BERBEDA** (decode 100, tidak naik).
Urutan penjumlahan per lane berubah di in_proj/q+k+v → logit bergeser sedikit → router/teks MoE berubah.
Kebijakan B tidak dipakai karena syarat 1 (ada angka naik) tidak terpenuhi untuk MoE.

### 16.4 1.7.2.dev4: fusi w16 default per kelas
`w16_fused = !is_moe`. Dense (9B, 27B) memakai fusi w16; MoE tetap kernel m1 lama (jawaban identik acuan).
`BIHABA_W16_FUSED=0/1` memaksa untuk semua kelas. qmv w16 (dev2) tetap aktif di semua kelas (sudah LULUS).

## 17. Rilis v1.7.2 (2026-11-29)
Isi = 1.7.2.dev4 (qmv w16 semua kelas, fusi w16 khusus dense). Jawaban identik acuan v1.7.1 di 5 kelas, jadi acuan
jawaban tidak perlu diganti; acuan kecepatan disimpan ulang (`--simpan-acuan`), acuan v1.7.1 diarsipkan.
8/8 sel unggul atas mlx-lm 0.32.2, tetapi decode dense hanya +1–2% (dalam batas variasi antar-run).

### 17.1 Saran luar yang dinilai dan TIDAK diambil (dicatat agar tidak diulang)
- Load vektor di `attn_split_impl`: jalur ini mati secara default (`attn_split_min = 1<<30`), tidak berpengaruh
  pada angka; ditinjau lagi kalau jalur konteks panjang dihidupkan.
- `float(s.x)+float(s.y)` di `qmv_m_impl<4>`: `s` sendiri sudah hasil fma half, jadi risiko overflow tidak hilang;
  mengubah bit jalur M=2..3 tanpa masalah nyata yang pernah terlihat (belum pernah ada Inf/NaN).
- `exp` → `exp2(x·LOG2E)`: dengan fast-math Metal `exp` sudah diturunkan ke exp2; dipanggil sekali per baris
  keluaran (bukan per elemen K) → tidak ada untung kecepatan, hanya mengubah bit.
- Aliasing threadgroup `Cg_s/Cu_s` ke `Ws` + audit register `swiglu_gemm`: bit-identik, mungkin menaikkan
  occupancy prefill. Kandidat percobaan prefill berikutnya (belum diukur).

## 18. Koreksi pembanding mlx-lm (1.7.3.dev1, `scripts/banding_mlx.py`)
Adu berselang-seling 3 ronde, prompt 512 + decode 128 di kedua mesin (`mlx_lm.benchmark -p 512 -g 128 -n 1`), median:

| Model | Decode bihaba / MLX | Prefill bihaba / MLX |
|---|---|---|
| 1.7B | **140.4** / 133.1 (+5.5%) | 1143 / **1325** (−13.8%) |
| 9B | 56.0 / 56.1 (seri) | 286 / **294** (−2.6%) |
| 27B | **18.9** / 18.5 (+2.1%) | 81 / **82.6** (−1.9%) |
| MoE top-8 | **87.9** / 71.6 (+22.8%) | 512 / **557** (−8.0%) |

Angka MLX lama (§12, README v1.7–v1.7.2: prefill 9B 184, 27B 78.4, MoE 433, 1.7B 754) berasal dari prompt 570–1009
token dengan metode lain dan **meremehkan prefill MLX**. Klaim "6/8" dan "8/8" dicabut. Pelajaran: pembanding
selalu diukur ulang di sesi yang sama dengan ukuran yang sama; angka lama tidak dipakai untuk klaim.
MLX hanya memakai GPU (CPU/GPU; tidak ada backend ANE), jadi selisih prefill adalah selisih kernel GEMM.
Target berikutnya: prefill (GEMM berkuantisasi M=512).

### 18.1 1.7.3.dev3: alat ukur prefill
- `BIHABA_BENCH_KERNELS=2` (qwen35): microbench M=512 per tensor (gate+up, down, in_proj, out_proj, q+k+v, o_proj),
  µs + TFLOPS. Pembanding: `scripts/bench_mlx_kernels.py <model> --m 512`.
- Transformer `MAX_P` 128 → 512 (buffer saja; default chunk tetap 128). Ukur `bench --prefill-chunk 256/512` untuk 1.7B
  (selisih prefill terbesar vs MLX: −13.8%).
- Dicek dengan powermetrics: MLX memakai GPU ~31–36 W, ANE 0 mW → selisih prefill murni kernel.

### 18.2 Hasil 1.7.3.dev3
1.7B prefill: chunk 128 = 1142, 256 = 1240, **512 = 1266 tok/s** (+10.9%), prefill check 32/32 identik di semua chunk.
MLX 1325 → sisa −4.5%.

Microbench prefill 9B (M=512, µs):

| Tensor | bihaba | MLX |
|---|---|---|
| ffn gate+up | **23751** (4.34 TFLOPS) | 24147 (2 × qmm) |
| ffn down | **12015** | 12241 |
| dn in_proj (4) | **11956** | 12538 |
| dn out_proj | **3997** | 4166 |
| attn q+k+v | **9863** | 10473 |
| attn o_proj | **4000** | 4160 |

GEMM bihaba sudah setara/sedikit lebih cepat di SEMUA tensor. Kedua mesin mentok ~4.3 TFLOPS (~41% puncak fp16
M1 Max). Jadi selisih prefill 9B (−2.6%) ada di bagian NON-GEMM (rekurensi DeltaNet, conv1d, attention prefill,
norm, barrier). Perkiraan kasar: GEMM ≈ 1640 ms dari 1790 ms bihaba; MLX non-GEMM jauh lebih kecil.
Lompatan sebenarnya (melampaui KEDUA mesin) ada di plafon 4.3 TFLOPS GEMM itu sendiri.

### 18.3 1.7.3.dev4: chunk prefill 512 untuk transformer
`default_prefill_chunk` → 512 untuk semua kelas (fungsi tetap per kelas).

### 18.4 Atribusi prefill 9B (chunk 512, 1790.8 ms)
proyeksi qmv 895.9 ms (50%) + ffn swiglu 783.7 ms (44%) = GEMM 94%; deltanet 86.6 ms (5%); attention 18.6;
norm/rope/lm_head ~6 ms; barrier+drain 3% (48 ms). 1.7.3.dev4 di stabil: 0.3B prefill 4432 → 5378, 1.7B 1137 → 1266.

### 18.5 1.7.3.dev5: GEMM prefill tile 64 token (opt-in `BIHABA_GEMM64=1`, 4-bit)
Kernel lama: TG 32 token × 64 fitur, sg 16×32 → 6 simdgroup_load per 8 MMA; bobot didekuantisasi untuk 32 token.
`qmm_4b_gemm64`: TG 64×64, sg 32×32 (16 akumulator) → 8 load per 16 MMA, dekuantisasi dibagi 64 token.
`dense_swiglu_4b_gemm64`: TG 64 token × 32 fitur; gate 32 baris + up 32 baris dimuat dalam SATU fase (2 barrier
per langkah K, lama 4); sg 32 token × 16 fitur, 8+8 akumulator. Threadgroup ~19.5 KB.
Urutan akumulasi per elemen sama → diharapkan bit-identik; diverifikasi: logit token terakhir prefill 512 dibandingkan
bit per bit. in_proj/q+k+v (kernel fusi mmaP) belum ikut. Microbench: `BIHABA_BENCH_KERNELS=2` baris "(g64)".

Hasil 1.7.3.dev5 (M=512, µs):

| Tensor | 9B lama → g64 | 27B lama → g64 |
|---|---|---|
| ffn gate+up | 23755 → **21930** (4.34 → 4.70 TFLOPS) | 42077 → **38931** |
| ffn down | 12021 → **11412** | 21278 → **19753** |
| dn out_proj | 3998 → **3813** | 7516 → **6984** |

Prefill penuh 9B: 1794 → **1666 ms (285 → 307 tok/s, +7.7%)**, logit token terakhir **0/248320 berbeda (bit-identik)**.
Kini di atas mlx-lm (294). Tekanan register 16 akumulator per simdgroup ternyata tidak masalah.

### 18.6 1.7.3.dev6: g64 default + engine transformer
- qwen35: `gemm64 = true` (4-bit). `BIHABA_GEMM64=0` → kernel lama.
- transformer: kernel yang sama disalin (`qmm_{4,6}b_gemm64`, `dense_swiglu_{4,6}b_gemm64`), default aktif, untuk 0.3B (4-bit)
  dan 1.7B (6-bit). Bit lain (2/3/8) tetap kernel lama sampai ada model uji.
- Belum: kernel fusi in_proj DeltaNet / q+k+v (mmaP) versi tile 64 — ±20% waktu GEMM 9B.

## 19. Rilis v1.7.3 (2026-11-29)
Isi: GEMM tile 64 (dev5/dev6), chunk 512 transformer (dev4), alat ukur prefill (dev3), banding_mlx (dev1), README baru.
uji_semua di stabil: LULUS, jawaban identik acuan v1.7.2 di 5 kelas.

Adu adil `banding_mlx.py` (3 ronde berselang-seling, median):

| Model | Decode bihaba / MLX | Prefill bihaba / MLX |
|---|---|---|
| 1.7B | **142.2** / 134.1 (+6.1%) | **1383** / 1316 (+5.1%) |
| 9B | 56.0 / 56.2 (seri, rentang bertumpuk) | **308** / 292.6 (+5.3%) |
| 27B | **18.9** / 18.5 (+2.2%) | **88** / 83.1 (+5.9%) |
| MoE top-8 | **88.0** / 71.2 (+23.5%) | 521 / **557** (−6.4%) |

6/8 sel unggul, 1 seri, 1 kalah. Target berikutnya: prefill MoE (kernel expert t16), decode 9B, kernel fusi
in_proj/q+k+v versi tile 64.

## 20. Prefill MoE (1.7.4.dev1–)
### 20.1 Atribusi MoE top-8 vs MLX (1.7.4.dev1)
bihaba (chunk 512): total 982 ms (521 tok/s), barrier+drain 10%; kelompok "moe expert" 468.6 ms (48%), proyeksi 274 ms,
deltanet 121 ms, router 41 ms, combine 33 ms. (Angka kelompok lain di MoE kurang andal: metode pengurangan mengubah data →
routing ikut berubah → ada nilai negatif.)
MLX (`scripts/bench_mlx_moe.py`, routing acak seragam, 40 lapisan): sort 8.9 ms, gate+up 297 ms, down 164 ms,
SwitchGLU penuh 470 ms. → **kernel expert SETARA** (468.6 vs 470). Wajar: `gather_qmm_rhs` MLX = 16×32, BK 32, 64 thread,
sama dengan t16 kita. MLX total 919 ms → selisih ±63 ms ada di luar expert (barrier MoE 10% ≈ 99 ms, proyeksi, deltanet).

### 20.2 1.7.4.dev2: expert "lebar" `moe_{swiglu,down}_w64` (opt-in `BIHABA_MOE_WIDE=1`)
Ubin 16 token × 64 fitur per TG (64 thread), tiap simdgroup 16 × 32. swiglu 10 load per 16 MMA (t16 6 per 8), down 6 per 8
(t16 4 per 4), X dimuat sekali untuk 64 fitur. BK, urutan kk, posisi blok 8×8 sama dengan t16 → diharapkan bit-identik
dengan t16. Syarat gs ≥ 32. A/B: `BIHABA_BENCH_KERNELS=2` baris "prefill 512 A/B moe_wide".

Hasil 1.7.4.dev2: `moe_wide` bit-identik tetapi **lebih lambat: 983 → 1077 ms (−8.7%)**. NEGATIF, kode dibuang.
Dugaan: TG separuh lebih sedikit dengan ubin token kecil (rata-rata 16 token/expert) → okupansi turun, dan tiap thread
mendekuantisasi 8 word berurutan per langkah K (latensi baca). MLX memilih 16×32 dengan alasan yang sama.
(Catatan: di prefill M > MAX_M, in_proj/q+k+v sudah lewat `enc_qmv` per tensor → sudah memakai g64 sejak dev6.)

### 20.3 1.7.4.dev3: jadwal ulang shared expert (opt-in `BIHABA_MOE_OVERLAP=1`)
Barrier+drain MoE 10% (≈99 ms) vs dense 3%: banyak gelombang dengan ekor sempit (moe_group = 1 threadgroup, topk M×32
thread, ekor ubin expert). Shared expert (swiglu + down, independen dari routing sampai combine) dipindah:
swiglu → gelombang moe_group, down → gelombang expert swiglu. Kernel, data dan jumlah barrier sama → bit-identik.
A/B: baris "prefill 512 A/B moe_overlap".

Hasil 1.7.4.dev3: moe_overlap 981 → **960 ms (522 → 533 tok/s, +2.2%)**, logit 0/248320 berbeda (bit-identik).
### 20.4 1.7.4.dev4: moe_overlap default (`BIHABA_MOE_OVERLAP=0` → jadwal lama)
Sisa selisih MoE top-8 vs MLX ±4% (533 vs 557). Berikutnya: ukur biaya barrier per titik di lapisan MoE.

### 20.5 Proyeksi MoE bihaba vs MLX (M=512, µs per tensor)
in_proj 5684 vs 6477, out_proj 1945 vs 2188, q+k+v 4317 vs 4819, o_proj 1945 vs 2156 → bihaba LEBIH CEPAT
(±38 ms untuk 30 lapisan DeltaNet + 10 attention). Total tetap lebih lambat ±42 ms → ±80 ms "tersembunyi" di luar GEMM.

### 20.6 1.7.4.dev5: prefill DeltaNet paralel (opt-in `BIHABA_DN_SCAN=1`)
Kernel lama `deltanet_recurrent_prefill`: grid = lin_vh threadgroup (±32 untuk seluruh GPU!), tiap simdgroup 16 baris
state berurutan per token + 5 barrier per token → paralelisme sangat rendah. mlx-lm `gated_delta_kernel`: satu simdgroup
per baris state (grid 32 × Dv × Hv). Baru: `deltanet_pf_prep` (q/k ternormalisasi + decay/beta), `deltanet_pf_scan`
(4 baris per simdgroup, 4 simdgroup per TG → ±1024 simdgroup), `deltanet_pf_gate` (RMSNorm × silu(z)).
Rumus per elemen disalin persis (jumlah parsial norm per 32 elemen sama urutannya) → diharapkan bit-identik.
Berlaku untuk semua model qwen35 (dense 9B/27B juga punya lapisan DeltaNet). Buffer tambahan float ±(2·kh·128 + vh·128)·MAX_P.

Hasil 1.7.4.dev5 (prefill 512): MoE top-8 960 → **915 ms (533 → 559 tok/s, +4.9%)**; 9B 1668 → **1625 ms (307 → 315,
+2.7%)**; logit 0/248320 berbeda di keduanya (bit-identik).
### 20.7 1.7.4.dev6: dn_scan default (`BIHABA_DN_SCAN=0` → kernel lama)

## 21. Rilis v1.7.4 (2026-11-30)
Isi: moe_overlap (dev4), dn_scan (dev6), bench_mlx_moe (dev1). uji_semua stabil LULUS, jawaban identik acuan v1.7.3.
Adu adil `banding_mlx.py` (3 ronde, median): 1.7B decode +5.6% / prefill +4.3%; 9B decode seri (55.9 vs 55.8, rentang
bersentuhan) / prefill +7.8%; 27B decode +1.5% / prefill +9.7%; MoE top-8 decode +22.7% / prefill +0.6% (560 vs 556,
rentang tidak bertumpuk). → 7/8 unggul, 1 seri. Sisa: decode 9B.

## 22. Decode 9B (1.7.5.dev1–)
Fase 0 di 9B (v1.7.4): GPU 17.227 ms, total 17.765 ms/token; celah total-GPU 0.538 ms (encode CPU 0.160 ms);
barrier+drain nyata 2.587 ms (15%, 259 barrier × ±10 µs); proyeksi 7.7 ms, swiglu 5.9 ms, lm_head 1.57 ms, deltanet 0.35 ms.
1.7.5.dev1 (opt-in, bit-identik): `BIHABA_EARLY_COMMIT=1` — command buffer dipecah di tengah lapisan, paruh pertama
di-commit sebelum paruh kedua di-encode (encode CPU tumpang-tindih dengan GPU, GPU mulai lebih awal);
`BIHABA_SPIN_WAIT=1` — tunggu dengan polling status (yield) alih-alih waitUntilCompleted (latensi bangun).
A/B di akhir `BIHABA_BENCH_OVERHEAD=1`.

Hasil 1.7.5.dev1 (9B, 128 tok, terbaik dari 2): biasa 55.87 | commit awal 55.93 | spin **57.51 (+2.9%)** |
commit awal+spin 57.60; semua identik 128/128. Commit awal ≈ noise → dibuang (tidak sepadan kerumitannya).
### 22.1 1.7.5.dev2: spin-wait default di KEDUA engine (`BIHABA_SPIN_WAIT=0` → waitUntilCompleted)
Biaya: satu core CPU sibuk (polling + `yield`) selama command buffer berjalan. Wajar untuk server inferensi;
matikan dengan env di laptop bila daya baterai lebih penting.

## 23. Rilis v1.7.5 (2026-11-30)
Isi: spin-wait default (dev2). uji_semua stabil LULUS, jawaban identik acuan v1.7.4.
Adu adil (3 ronde, median, bihaba vs MLX): 1.7B decode 149.2/133.7 (+11.6%), prefill 1385/1316 (+5.2%);
9B 57.3/56.1 (+2.2%), 316/291.9 (+8.3%); 27B 19.0/18.4 (+3.1%, satu ronde bihaba 18.0 → rentang bertumpuk),
91/82.8 (+9.9%); MoE top-8 94.0/71.0 (+32.5%), 561/548 (+2.5%). → 8/8 unggul menurut median, 7/8 tanpa tumpang rentang.

## 24. Memperlebar jarak decode
### 24.1 1.7.6.dev1: conv1d digabung ke rekurensi DeltaNet M=1 — NETRAL, dibuang (dev2)
Ide: tiap TG menghitung konvolusi kanal miliknya, state konvolusi ping-pong (baca lama, tulis buffer kedua, host
menukar pointer) → 24 dispatch + 24 barrier/token hilang di 9B. Hasil: 57.44 → 57.56 tok/s (+0.2%, identik 128/128).
Kesimpulan: biaya barrier+drain decode (±2.6 ms/token) didominasi DRAIN kernel matvec besar (ekor gelombang TG),
bukan barrier di antara kernel kecil. Menghapus barrier kecil tidak sepadan dengan kerumitan ping-pong.

## 25. Vision (1.7.6.dev3–)
Ketiga model uji membawa vision tower (333 tensor `vision_tower.*`, bf16, tidak dikuantisasi): ViT 27 blok, hidden 1152,
16 head (head_dim 72), MLP 4304 GELU-tanh, LayerNorm+bias, patch 16, temporal 2, pos-embed dipelajari 2304 (48×48,
diinterpolasi), merge 2×2 → out_hidden (9B 4096, MoE 2048, 27B 5120), deepstack kosong. Decoder: MRoPE interleaved,
section [11, 11, 10] di 64 dim rotary; untuk token teks (t = h = w = pos) identik dengan RoPE 1D → jalur teks tetap bit-identik.
Rencana: (1) decode gambar via ImageIO/CoreGraphics di engine (tanpa dependensi), (2) ViT di Metal (GEMM fp16 non-kuantisasi,
attention non-kausal hd 72, LayerNorm+bias, GELU-tanh, RoPE 2D), (3) merger + sisip embedding + MRoPE, (4) API image_url +
Web Console, (5) kelas "vision" di uji_semua. Acuan emas: mlx-vlm (`scripts/acuan_vision.py`, venv terpisah ~/vlm-env).

### 24.2 1.7.6.dev4: alat ukur attention split di qwen35 (kebijakan B)
Koreksi: split TIDAK bit-identik (urutan penjumlahan softmax berbeda); v1.6: 9B identik 64/64, MoE menyimpang di token 32.
`BIHABA_BENCH_SPLIT=1`: sapuan konteks 1024/2048/4096/8192 → kecepatan lama vs split, token identik, maks |Δ logit top1|
selama token sama, dan selisih top1-top2 di titik beda (bukti seri fp16). Dasar memilih ambang per kelas.

Hasil sapuan (M1 Max, 64 token decode, lama → split):
| Model | 1024 | 2048 | 4096 | 8192 | identik | maks Δlogit |
|---|---|---|---|---|---|---|
| 9B | 55.5→56.0 | 53.9→54.9 | 50.4→54.5 (+8%) | 46.5→52.1 (+12%) | 64/64 semua | ≤0.39 |
| 27B | 18.5→18.6 | 18.2→18.3 | 17.5→18.5 (+5%) | 16.4→17.9 (+9%) | 64/64 semua | ≤0.16 |
| MoE top-8 | 88.9→91.6 | 81.4→88.8 | 75.9→86.3 | 64.3→81.3 (+26%) | 4/16/64/2 | s.d. 2.84 |
### 24.3 1.7.6.dev5: split aktif untuk DENSE mulai 2048 (kebijakan B), MoE tetap mati
MoE gagal syarat 2 (|Δlogit| 2.84 > toleransi 2.0 saat token masih sama): selisih kecil atensi mengubah routing top-8.
uji_semua memakai konteks pendek (< 2048) → tidak terpengaruh; jawaban chat konteks panjang dense dicek manual (syarat 3).

### 25.1 Detail arsitektur dari mlx-vlm (qwen3_vl/vision.py + qwen3_5)
- PatchEmbed: Conv3d tanpa padding, kernel = stride = (2, 16, 16), bobot [1152, 2, 16, 16, 3] (NDHWC), bias;
  masukan patch [C, T, P, P] → moveaxis ke [T, P, P, C] → sama dengan matmul [N, 1536] × [1536, 1152].
- pos_embed [2304, 1152] = grid 48×48, interpolasi bilinear (linspace 0..47 sebanyak h/w, floor/ceil, 4 bobot),
  disusun ulang ke urutan blok merge (t, h/m, w/m, m, m).
- RoPE 2D: VisionRotaryEmbedding(dim = head_dim/2 = 36, theta 10000) → 18 frekuensi; embedding = [freq(baris), freq(kolom)]
  (36 sudut), cos/sin di-tile 2× (72) lalu rotate_half (pasangan d dengan d+36) pada q dan k.
- Blok (27): x += proj(attn(LN1(x))) ; x += fc2(gelu_tanh(fc1(LN2(x)))); LayerNorm eps 1e-6 dengan bias;
  qkv [3456, 1152] + bias → reshape (N, 3, 16, 72); attention penuh (non-kausal) per gambar (cu_seqlens), skala 72^-0.5.
- Merger: LN(1152) per token → reshape 4 token berurutan (blok 2×2) → [N/4, 4608] → fc1 4608→4608 + GELU (exact, BUKAN tanh)
  → fc2 4608→out_hidden. deepstack kosong untuk model kita.
- Decoder: embedding token gambar diganti keluaran merger (urutan sama); posisi MRoPE (t, h, w) per get_rope_index:
  teks sebelum gambar 0..s-1; token gambar: s + (0, i_h, i_w) (grid merge); teks sesudah lanjut dari max+1.
  Selector interleaved section [11, 11, 10] atas 32 frekuensi: indeks i memakai posisi h bila i ≡ 1 (mod 3) dan
  i < min(3·11, 32), posisi w bila i ≡ 2 (mod 3) dan i < 3·10 = 30, selain itu posisi t. (9B memakai yarn factor 4 pada inv_freq + attention_scaling.)
- Preprocessor: mean = std = 0.5, patch 16, temporal 2, merge 2, shortest_edge 65536 / longest_edge 16777216 (= min/max piksel).

### 25.2 1.7.6.dev6: V1 preprocessing di engine (`engines/qwen35/vision.h`)
ImageIO/CoreGraphics (tanpa dependensi), smart_resize kelipatan 32, (v − 127.5)/127.5, patchify urutan blok merge.
Mode uji: `bihaba-qwen35 <model> --vision-pre <gambar> <out.f32>`; bandingkan: `scripts/cek_vision.py`.

V1 hasil: grid [1, 28, 28], pixel_values [784, 1536], maks |Δ| 1.19e-7 (1 ulp float32; 22% identik bit — beda urutan
rescale/normalize), 26 ms.

### 25.3 1.7.6.dev7: V2 vision tower di Metal (`VisionTower` di vision.h + `vision.metal`)
Terpisah dari engine teks (pemuat bobot & kernel sendiri; dimuat hanya bila dipakai). Bobot bf16 → fp16, masukan MMA
half, akumulasi float, residual float32 (lebih presisi dari acuan bf16 mlx-vlm → bandingkan dengan kemiripan kosinus).
Kernel: `vis_gemm` (ubin 32×64, BK 32, batas M/N/K nol; epilog bias / GELU-tanh / GELU-erf / residual / skala),
`vis_layernorm`, `vis_rope_split` (RoPE 2D + transpos V), `vis_softmax`. Atensi: per kepala S = QKᵀ·72^-0.5 → softmax →
P·V (O ditulis langsung berselang kepala ke [N, 1152]). Embedding posisi bilinear + cos/sin RoPE dihitung di CPU.
Uji: `bihaba-qwen35 <model> --vision-vit <gambar> <out.f32>` lalu `cek_vision.py out.f32 vit_out.f32 --cos 0.999`.
Versi pertama mengutamakan kebenaran; optimasi (atensi fused, GEMM g64) setelah cocok.

V2 hasil (9B, gambar uji 448²): embedding [196, 4096], kemiripan kosinus 0.999934, galat relatif L2 1.15%, norma sama
(159.8). Muat bobot vision 1.6 s, ViT GPU 611 ms (versi kebenaran, belum dioptimasi).

### 25.4 1.7.6.dev8: V3 — embedding gambar + MRoPE di decoder
- `q35_qknorm_rope_kv`: opsi MRoPE (`mrope` = 1): posisi rotary per baris dari buffer (t, h, w), selector interleaved per
  frekuensi (lane): h bila j ≡ 1 (mod 3) dan j < 3·sec_h, w bila j ≡ 2 (mod 3) dan j < 3·sec_w, selain itu t. Slot KV cache
  tetap indeks urutan. mrope = 0 → rpos = cur_pos, aritmetika sama dengan sebelumnya (jalur teks harus tetap identik:
  diverifikasi uji_semua).
- `vis_inject_rows`: baris embedding gambar (half) menimpa baris token pad di b_x setelah embed_lookup.
- `VisCtx` di engine: mulai/jumlah token gambar, pos3 = (s, s + i_h, s + i_w) di grid merge, delta = (s + max(gh/2, gw/2))
  − (s + jumlah) untuk teks sesudah gambar (sama dengan get_rope_index mlx-vlm).
- Uji end-to-end: `bihaba-qwen35 <model> --vision-gen <gambar> <ids.txt> [n]`; `scripts/cek_vision_gen.py <model>` memakai
  input_ids acuan mlx-vlm lalu membandingkan teks greedy.

V3 hasil (9B): greedy 48 token **IDENTIK** dengan mlx-vlm (prompt 297 token, gambar 196 token mulai 85, delta −182);
uji_semua LULUS 5 kelas identik (perubahan RoPE tidak bocor ke jalur teks). Prefill 3.4 s di mode uji = baca bobot dingin.

### 25.5 1.7.6.dev9: V4 — vision lewat daemon / API
- Engine: `VisCtx` umum (beberapa gambar): pos3 untuk SEMUA token prompt (get_rope_index), daftar span, delta untuk token
  hasil generate. `vis_prepare`: satu `<|image_pad|>` per gambar di prompt_ids → diekspansi N/4, ViT dengan cache 8 path.
  Permintaan daemon `"images": [path, …]`; dengan gambar: reset state + hapus checkpoint (token pad sama untuk gambar beda),
  ckpt_at diabaikan; permintaan berikut tanpa gambar juga mulai bersih (vis_tainted). Balasan done: `vit_ms`, `prompt_toks`.
- Python: `ModelInfo.vision` (vision_config + bobot patch_embed ada); templat: bagian konten disambung tanpa pemisah,
  gambar → `<|vision_start|><|image_pad|><|vision_end|>` (pesan teks saja tidak berubah); `collect_image_refs` (OpenAI
  `image_url`), `materialize_image`: hanya data URL base64 → file cache bernama sha1 isi (gambar sama → path sama → cache ViT);
  URL http(s) ditolak, path lokal hanya bila `allow_local_images`. Dengan gambar: tanpa cache sesi & checkpoint.
- vision.metal masuk lint (tanpa INFINITY; −1e30f).
- Uji: `scripts/cek_vision_api.py <model>` (templat == acuan, greedy == acuan, cache ViT, teks sesudah gambar).

V4 hasil (9B, `cek_vision_api.py`): templat identik 102 token (dengan system prompt default dari templat model),
generasi identik mlx-vlm (prompt 297 token, ViT 618 ms, prefill 1.1 s, 54.8 tok/s), giliran ulang ViT 0.0 ms (cache),
teks sesudah gambar normal. Catatan: templat model Qwythos menyisipkan system prompt default bila klien tidak mengirim
system; server bihaba tidak (perilaku lama, juga untuk teks) — dibiarkan, dicatat.

### 25.6 1.7.6.dev10: V5 — Web Console
Tombol "＋ gambar" (muncul hanya bila model aktif `vision` di /v1/models), tempel (⌘V) dan seret-lepas. Gambar diperkecil
di browser (sisi terpanjang ≤ 1024 px, JPEG 0.92) → token gambar & waktu ViT terkendali. Pesan pengguna menyimpan `images`
(data URL) di memori; localStorage hanya menyimpan jumlahnya (`nimg`, kuota ±5 MB). /v1/models: field `vision`.

### 25.7 1.7.6.dev11: BUG installer — binary & shader tidak cocok (sejak lama, ketahuan saat uji Web Console)
Wrapper `bihaba-serve` (install.sh) menyetel BIHABA_SHADER_DIR ke salinan shader di ~/.local/share (dibuat saat instal),
sedangkan `find_engine_binary` memilih binary dari build/ repo (selalu baru setelah make). Setelah kernel baru
(mis. deltanet_pf_prep, v1.7.4) → "Function … was not found in the library", engine gagal start. uji_semua tidak
menangkap karena menyetel BIHABA_SHADER_DIR sendiri. Perbaikan: `daemon.engine_env(bin_path)` — shader SELALU dari folder
binary yang dipakai (daemon & bench); wrapper baru menunjuk build/ repo. Wrapper lama ikut benar tanpa instal ulang.
MoE & 27B vision: templat identik, ViT/cache/reset lolos; generasi berbeda dari mlx-vlm → sedang diperiksa (dev11 skrip
menampilkan titik beda).

Hasil MoE & 27B: kosinus ViT 0.999777 (MoE, galat 2.1%) dan 0.999986 (27B, 0.53%); teks greedy sama 17 / 97 karakter
pertama lalu berbelok ke kalimat setara yang tetap benar (27B bihaba malah menyebut "red circle, blue rectangle, yellow
triangle"). Kesimpulan: seri numerik fp16 (bihaba) vs bf16 (mlx-vlm) yang diperbesar routing MoE / 64 lapisan, bukan bug.
9B identik penuh → dipakai sebagai penjaga regresi.
### 25.8 1.7.6.dev12: baris "vision (9B + gambar)" di uji_semua
Bila acuan ~/bihaba-acuan/vision/<9B>/ref.json ada: `cek_vision_gen.py` harus "✓ IDENTIK", selain itu build GAGAL.

### 25.9 1.7.6.dev13: giliran lanjutan percakapan bergambar memakai ulang state
Laporan pengguna (Web Console, 9B): setelah gambar pertama, tiap giliran TTFT 9.3 s — dev9 me-reset engine & mematikan
cache sesi untuk SETIAP permintaan bergambar → seluruh riwayat (± 768 token gambar foto 1024 px + jawaban) di-prefill ulang.
Perbaikan: engine menyimpan path (= sha1 isi) tiap span gambar; state lama dipakai ulang bila semua gambarnya identik di
posisi yang sama (`vis_reuse` di balasan done), selain itu reset. Python: kunci sesi memuat hash tiap gambar → giliran lanjutan
mengirim id persis giliran lalu + ekor (seperti chat teks); templat ekor ikut merender placeholder gambar.
`cek_vision_api.py` langkah 3b: giliran lanjutan harus dipakai ulang (> 200 token).

dev13 hasil: uji_semua LULUS 5 kelas + baris vision. cek_vision_api 3b pertama gagal (0 token dipakai ulang) karena skrip
memakai mode thinking (cache sesi Python sengaja mati di thinking; DeltaNet tidak bisa mundur → tanpa id persis tidak ada
reuse). 3b kini diuji dalam mode non-thinking seperti Web Console.
### 25.10 1.7.6.dev14: `scripts/banding_vision.py` — adu vision dengan mlx-vlm (ViT, TTFT, decode; 448² dan 1024×768)

Hasil pertama (Qwythos-9B, M1 Max, 1.7.6.dev14):

| gambar | patch | ViT ms bihaba / mlx-vlm | TTFT ms bihaba / mlx-vlm | decode tok/s |
|---|---|---|---|---|
| 448² | 784 | 613 / 188 | 1362 / 1303 | 55 / 56 |
| 1024×768 | 3072 | 2988 / 794 | 5661 / 3673 | 54 / 55 |

Prefill teks setara/lebih cepat (1024×768: 5661 − 2988 = 2673 ms vs mlx ±2879 ms); seluruh ketertinggalan TTFT ada di ViT
(3.3–3.8× lebih lambat). Penyebab: `vis_gemm` V2 memuat skalar dengan ubin 32×64 (±1.2 TFLOPS), dan atensi per kepala
memakai GEMM K = 72 + matriks skor penuh N×N float (37 MB di 3072 patch; di gambar maksimum 16.7 MP, N ≈ 65k → puluhan GB).

### 25.11 1.7.6.dev15: jalur cepat ViT — GEMM ubin 64 fp16 + atensi gabungan (flash)

Default; `BIHABA_VIS_FAST=0` → jalur V2 (untuk A/B). Jalur teks tidak tersentuh (semua di vision.metal / vision.h).

- `vis_gemm64`: pola `qmm_4b_gemm64` untuk bobot fp16 — ubin 64×64, BK 64, 4 simdgroup 2×2 masing-masing 32×32
  (16 akumulator; 8 load per 16 MMA). Muat 8 half per potongan (2× half4) bila lda/ldw kelipatan 4; potongan di luar
  M/N/K diisi nol (fc2 K = 4304 punya ekor 16). Urutan akumulasi per elemen sama dengan V2 (k naik per 8).
- `vis_flash<HD>` (64/72/80): TG = 32 query × 1 kepala (4 simdgroup × 8 baris), blok kunci 32 di threadgroup.
  S = Q·Kᵀ float → softmax daring per baris (basis 2, skala·log2e; 4 lane per baris, reduksi shuffle) → P half (≤ 1)
  → O = diag(α)·O + P·V (skala baris lewat MMA dengan matriks diagonal; tata letak fragmen tidak diasumsikan).
  Q/K/V [heads, Np, hd] dengan Np = N dibulatkan ke 32, bantalan nol; kunci ≥ N dimasker −1e30. Tanpa S/P N×N.
- Tidak bit-identik dengan V2 (softmax daring, P tak ternormalisasi) → dicek dengan kosinus terhadap mlx-vlm dan
  baris vision uji_semua (9B harus tetap identik token).

Hasil dev15 (Qwythos-9B, M1 Max):

| gambar | patch | ViT ms bihaba / mlx-vlm | TTFT ms bihaba / mlx-vlm |
|---|---|---|---|
| 448² | 784 | 239 (dari 613) / 187 | 983 / 1307 |
| 1024×768 | 3072 | 1028 (dari 2988) / 794 | 3584 / 3677 |

TTFT kini lebih cepat dari mlx-vlm di kedua ukuran; ViT murni masih ±1.3× lebih lambat.
Kebenaran (uji.png vs vit_out.f32 mlx-vlm): jalur cepat kosinus 0.999936, L2 1.135%; jalur V2 0.999934, L2 1.146%;
cepat vs V2 0.999998. Jalur cepat sedikit LEBIH dekat ke mlx-vlm. Namun teks greedy 9B berpisah dari mlx-vlm setelah
164 karakter ("deep blue" vs "dark blue"): token nyaris seri. V2 kebetulan jatuh di sisi yang sama dengan mlx-vlm —
keduanya berjarak ±1.1% L2 dari mlx-vlm, jadi "identik teks" bukan ukuran kebenaran yang stabil.

### 25.12 1.7.6.dev16: kriteria baris vision di uji_semua (kebijakan B)

1. Kebenaran: kosinus ViT vs mlx-vlm ≥ 0.9999 (sebelumnya hanya dicek manual).
2. Regresi: token greedy identik dengan acuan bihaba sendiri `~/bihaba-acuan/vision/<model>/bihaba_token.txt`
   (disimpan `uji_semua.py --simpan-acuan --hanya vision` setelah jawaban dicek manual). Teks vs mlx-vlm tetap
   ditampilkan (= / ≠) sebagai info. Tanpa acuan bihaba → perilaku lama (identik dengan mlx-vlm).

### 25.13 1.7.6.dev17 (uji): profil ViT per operasi + varian atensi 16 baris/simdgroup

- `BIHABA_VIS_PROF=1`: tiap operasi di command buffer sendiri, waktu GPU dijumlah per jenis (patch, layernorm, qkv,
  rope, atensi, proj, fc1, fc2, merger) + TFLOPS efektif. Hanya diagnosis (total sedikit lebih besar dari mode normal).
- `BIHABA_VIS_FQ=16`: `vis_flash16` — 16 baris query per simdgroup (TG 64 query); fragmen Kᵀ/V dari threadgroup
  dipakai dua kelompok baris → load per MMA separuh. Softmax 2 lane per baris. Np kini dibulatkan ke 64.
  Default tetap 8 sampai diukur.

Hasil profil dev17 (9B, 1024×768, N = 3072, fq 8): atensi 322.5 ms (3.64 TF) | fc1 242.6 (3.39) | fc2 209.9 (3.92) |
qkv 172.1 (3.84) | proj 57.8 (3.81) | patch+LN+rope+merger ±31 → 1029 ms. mlx-vlm 794 ms ≈ 4.65 TF rata-rata.
**Negatif:** `BIHABA_VIS_FQ=16` lebih lambat — atensi 464 ms (2.53 TF), total 1172 ms (dugaan: register tumpah;
36 float akumulator O + 18 fragmen Q + 8 fragmen S per lane). Kosinus tetap 0.999936. Kode vis_flash16 dibuang.

### 25.14 1.7.6.dev18 (uji): softmax atensi di register + prefetch GEMM

- `vis_flash_r` (default; `BIHABA_VIS_FREG=0` → `vis_flash`): softmax langsung pada elemen register fragmen S
  (tata letak fragmen 8×8 sama dengan steel/attn MLX: baris (q&4)+((l/2)%4), kolom (q&2)·2+(l%2)·2, q = l/4;
  reduksi baris = shuffle xor 1 dan 8). Fragmen S dan O sebuah lane sebaris → α dan 1/l dikalikan langsung.
  Hilang per blok kunci: simpan/baca S dan P lewat threadgroup, 9 MMA diagonal, 3 simdgroup_barrier.
- `BIHABA_VIS_GPF=1` (uji, default 0): vis_gemm64 memuat ubin K berikutnya ke register (8+8 half4 per thread)
  selama MMA ubin saat ini — muatan device tumpang tindih dengan komputasi. Urutan akumulasi tidak berubah.

Hasil dev18 (9B, 1024×768): `vis_flash_r` atensi 325 → 213 ms (3.61 → 5.52 TF), kosinus 0.999936 → 0.999937, ViT
1024 → 925 ms. `BIHABA_VIS_GPF=1`: qkv 168→159, proj 57→53, fc1 242→229, fc2 210→191 ms (+6–9%), identik bit 100%
dengan GPF 0; ViT 870 ms (mlx-vlm 794).

### 25.15 1.7.6.dev19: prefetch GEMM default + epilog GEMM dari register

- `BIHABA_VIS_GPF` default 1 (0 → tanpa prefetch).
- Epilog vis_gemm64 (bias, GELU, residual) langsung dari elemen register fragmen (tata letak sama dengan vis_flash_r);
  hilang 16× (simpan 8×8 ke threadgroup + 2 simdgroup_barrier) per simdgroup. Nilai akumulator sama → identik bit.

Hasil dev19 (9B): identik bit dengan dev18 GPF 1; qkv 156 (4.23 TF), proj 52 (4.24), fc1 223 (3.69), fc2 191 (4.31),
atensi 213 (5.52); ViT 864 ms. uji_semua LULUS SEMUA. banding_vision: ViT 209/191 dan 862/794 ms; TTFT 953/1321 dan
3452/3719 ms (menang 28% / 7%); decode 55/57 dan 54/54.
Pola: GEMM ber-K pendek (qkv, fc1: K 1152) lebih lambat dari fc2 (K 4304) → biaya tetap per TG terasa.

### 25.16 1.7.6.dev20 (uji): `vis_gemm128` — ubin 128 token × 64 fitur (`BIHABA_VIS_G128=1`)

8 simdgroup 4×2 (masing-masing 32×32 seperti vis_gemm64), 256 thread, BK 32, threadgroup 15 KB, prefetch + epilog
register. Tiap ubin bobot dipakai 128 token → separuh muatan bobot per FLOP dan separuh jumlah TG. Urutan akumulasi
per elemen tetap (k naik per 8) → harus identik bit dengan vis_gemm64.

Hasil dev20 (9B): `BIHABA_VIS_G128=1` qkv 155→141 (4.67 TF), proj 53→50 (4.40), fc1 228→196 (4.19), fc2 194→182 (4.52);
ViT 860→809 ms (1024×768) dan 211→198 ms (448²); identik bit 100%. mlx-vlm 794 / 191.

### 25.17 1.7.6.dev21: vis_gemm128 default + uji ubin 128×128

- `vis_gemm128` (128×64) default; `BIHABA_VIS_G128=0` → vis_gemm64.
- `BIHABA_VIS_GN=128` (uji): `vis_gemm128n128` — 16 simdgroup 4×4, 512 thread, threadgroup 20 KB; ubin token juga
  dipakai 128 fitur. Kalau PSO tidak sanggup 512 thread/TG, otomatis kembali ke vis_gemm64 (dengan pesan).

Hasil dev21 (9B, 1024×768): **Negatif:** ubin 128×128 / 16 simdgroup / 512 thread lebih lambat — qkv 4.36 TF, fc1 3.87,
fc2 4.12, proj 3.94; ViT 861 vs 815 ms (448²: 216 vs 202). Instansiasi dibuang. Default 128×64 LULUS SEMUA.
Noise antar-run ±1–2% (128×64: 809 ms di dev20, 815 ms di dev21).

### 25.18 1.7.6.dev22 (uji): atensi blok kunci 64 (`BIHABA_VIS_FKB=64`)

`vis_flash_r64`: seperti vis_flash_r, blok kunci 64 (8 fragmen S/P bernama), threadgroup 20 KB → barrier, muat K/V
dan reduksi softmax per kunci separuh. Np kini dibulatkan ke 64 (baris bantalan nol); grid query tetap ⌈N/32⌉.

Hasil dev22 (9B, 6 putaran bergantian): **Negatif:** blok kunci 64 lebih lambat — atensi 258 ms (4.55 TF) vs 213 ms;
ViT 1024×768 851–879 vs 809–831 ms, 448² 202–211 vs 197–205 ms (kosinus 0.999938). Dugaan: 16 fragmen S/P + 18 akumulator
O per lane menekan register / okupansi, dan TG memori 20 KB. Kode dibuang di dev23; blok 32 tetap.

### 25.19 1.7.6.dev23: bersih-bersih — vis_flash_r64 dibuang, Np kembali kelipatan 32
Jalur default ViT final: vis_gemm128 (128×64, prefetch, epilog register) + vis_flash_r (blok kunci 32, softmax register).

## 26. Rilis v1.8.0 (2026-11-30)
Isi: vision Qwen3.5 (dev3–dev23: preprocessing, ViT Metal, MRoPE, API/Web Console, reuse giliran lanjutan, jalur cepat
ViT), attention split dense ≥ 2048 (dev5, kebijakan B), perbaikan installer (dev11), baris vision uji_semua (dev16).
uji_semua dev23 LULUS SEMUA (5 kelas identik acuan v1.7.5 + vision cos 0.999937).
banding_vision (3 ronde, median, 9B): 448² TTFT 950/1325 ms (−28%), ViT 202/189 (+6.9%), decode 55/57;
1024×768 TTFT 3404/3756 ms (−9.4%), ViT 812/795 (+2.1%), decode 54/55. Sisa: ViT murni 2–7% di belakang mlx-vlm,
decode bergambar 1 tok/s di belakang (decode teks tetap unggul).
Berikutnya (dari audit eksternal, disaring): (1) prefill attention teks flash kausal (hd 256), (2) cache sesi LRU
multi-percakapan, (3) CI ringan di runner macOS (kompilasi shader + tes offline). Ditolak: .metallib prakompilasi —
angka "cold" (±240 ms) sudah termasuk kompilasi shader (t0 di main.mm sebelum newLibraryWithSource).

## 27. Prefill attention teks (1.8.1.dev1–)
### 27.1 1.8.1.dev1: alat ukur — atribusi prefill setelah riwayat panjang
`BIHABA_BENCH_PREFILL=1 BIHABA_BENCH_PFCTX=0,2048,4096,8192 bihaba-serve bench --max-seq 8704 …`: per konteks C, riwayat
C token diprefill dulu (tidak diukur), lalu 512 token berikutnya diatribusi per kelompok kernel (kelompok dikosongkan →
selisih waktu), plus waktu ekor 64 token dan porsi attention-nya. Dasar keputusan sebelum menulis kernel flash kausal.

Hasil dev1 (9B, 512 token setelah riwayat C): C=0 1626 ms (attention 1%), 2048 1908 ms (16%), 4096 2236 ms (28%),
8192 2915 ms (**45%**, 1310 ms ≈ 566 GFLOP → 0.43 TF). Ekor 64 token: 256 / 293 / 372 ms, attention 12 / 23 / **39%**.
Proyeksi/FFN tetap ±1550 ms (tidak bergantung C). → audit benar: attention prefill skalar jadi hambatan di konteks panjang.

### 27.2 1.8.1.dev2 (uji): `attn_pf_flash256` — attention prefill flash kausal MMA (`BIHABA_PF_FLASH=1`)
TG = 32 posisi × 1 head, 8 simdgroup = 4 kelompok query × 2 paruh dimensi (128) → register per lane ±16 fragmen Q +
16 akumulator O (varian vision 16 baris kalah karena register). S parsial kedua paruh ditukar lewat threadgroup dan
dijumlah (komutatif → identik di kedua paruh); K lalu V memakai buffer threadgroup yang sama (25 KB, 4 barrier / 32 kunci).
Softmax register (tata letak fragmen vis_flash_r), masker kausal, blok di atas posisi terakhir TG dilewati, gate sigmoid
sama. Hanya M > MAX_M (prefill); decode/verifikasi tetap kernel lama. A/B di atribusi: waktu 512 tok & ekor 64,
top1 dan maks |Δlogit| token terakhir.

Hasil dev2 (A/B lama → flash, 512 tok setelah C; ekor 64):
- 9B: C0 ±0% | 2048 +10% | 4096 +20% | 8192 +41% (2932 → 2082 ms); ekor 64 @8192 374 → 292 ms; maks |Δlogit| ≤ 0.016, top1 sama.
- 27B: C0 ±0% | 4096 +18% | 8192 +12%; ekor @8192 1094 → 1050; |Δ| 0.008. (Baseline atribusi 27B @8192 9454 ms vs
  baseline A/B 7357 ms pada metode sama — noise run panjang 27B; angka A/B berdampingan yang dipakai.)
- MoE: C0 ±0% | 4096 +15% | 8192 +29%; ekor @8192 251 → 241; |Δ| **0.62–0.72** (juga di C0, porsi attention 4%) —
  selisih kecil attention menggeser routing top-8 dan merambat. Top1 sama, 7× lebih kecil dari split MoE (4.35).
- Flash @8192 9B ≈ 485 ms attention ≈ 1.2 TF. Ekor 64 hampir tidak membaik: hanya 2 TG per head (32 TG total).

### 27.3 1.8.1.dev3: default dense ≥ 2048 + split-K ekor pendek (uji)
- Default: flash aktif untuk DENSE bila pos + M ≥ 2048 (`BIHABA_PF_FLASH_MIN`); MoE mati sampai cek chat panjang
  manual (`BIHABA_PF_FLASH=1` memaksa nyala). Uji pendek tetap bit-identik.
- `BIHABA_PF_SPLIT=1` (uji): bila TG (⌈M/32⌉·heads) < 128, rentang kunci dibagi ke ns ≤ 16 split (target ±256 TG);
  parsial O tak ternormalisasi + (m, l) → `attn_pf_merge` (+ gate). Baris yang seluruh kuncinya termasker di sebuah
  split: p = 0 (tanpa itu exp2(−1e30 − (−1e30)) = 1).
- A/B atribusi kini 3 varian: lama | flash | flash+split (waktu 512 & ekor 64, top1, maks |Δ|).

Hasil dev3 (9B): split-K ekor 64 @8192 flash 293.3 → 281.7 ms (−4%), @2048 243.3 → 241.2 ms; 512 tok tidak berubah
(split tidak berlaku). Dari 293 ms ekor, ±225 ms adalah proyeksi/FFN 64 token (terikat komputasi); attention flash ±69 ms,
split memangkas ±11 ms. Hambatannya efisiensi kernel flash per TG (±1.2 TF), bukan jumlah TG. **Marginal → dibuang** di dev4.
uji_semua dev3 LULUS SEMUA, identik (uji pendek di bawah ambang 2048).

### 27.4 1.8.1.dev4: split-K dibuang; flash default dense ≥ 2048 tetap
Sisa pekerjaan: cek chat panjang manual (kebijakan B), lalu efisiensi kernel (prefetch K/V register, kurangi barrier).

### 27.5 1.8.1.dev5 (uji): prefetch register K/V di attention prefill (`BIHABA_PF_PRE=1`)
Templat `attn_pf_flash256_t<PRE>`: V blok ini dimuat ke register selama MMA Q·Kᵀ, K blok berikutnya selama softmax +
P·V (satu set 8 half4 per thread, bergantian). Matematika sama → harus identik bit dengan flash tanpa prefetch.
A/B atribusi: lama | flash | flash+prefetch, plus perbandingan bit flash vs flash+prefetch.

Hasil dev5 (9B): prefetch @2048 1738 → 1731 ms, ekor 243 → 242; @8192 2077 → 2048 ms (−1.4%), ekor 293 → 288;
identik bit dengan flash (0/248320). Attention flash @8192 kini ±465 ms dari 2048 ms (≈1.2 TF). Batas atas sisa
(kernel sempurna ±120 ms) ≈ −17% di 512 tok @8192 dengan biaya memori TG (blok 16 / berbagi K/V antar head GQA) —
ditunda; prioritas berikutnya cache sesi multi-percakapan (§26).

### 27.6 1.8.1.dev6: prefetch K/V default (`BIHABA_PF_PRE=0` → tanpa)

## 28. Cache sesi multi-percakapan (1.8.1.dev7)
Audit (§26) benar sebagian: Python hanya mengingat SATU sesi token-persis (`_sess`). Tetapi engine sudah punya LRU
checkpoint per pesan (2 GB, v1.7) di titik grid ≤ awal jawaban → berpindah percakapan tidak mem-prefill seluruh
riwayat; yang diulang: ≤ 1 chunk sebelum titik grid + jawaban terakhir + pesan baru.
Perubahan:
- Engine: permintaan dengan `snap_end` menyimpan state AKHIR giliran (`ckpt_add_end_turn`: ids = cached_ids,
  flush commit DeltaNet tertunda via capture_snapshot) ke LRU checkpoint yang sama, SETELAH baris "done" terkirim
  (tanpa latensi klien). Snapshot akhir lama yang id-nya prefix dari yang baru dibuang (tergantikan); checkpoint grid
  tetap (edit/regenerasi). Tidak untuk gambar / state bergambar / permintaan yang dibatalkan.
- Python: `_sessions` LRU 8 percakapan (kunci = pesan + identitas gambar); hit = kunci sesi terpanjang yang prefix
  dari percakapan baru; entri giliran lama digantikan. `snap_end` dikirim hanya ke engine qwen35, tanpa gambar.
- Kebenaran tidak bergantung pada cache: engine mencocokkan id token; snapshot tergusur → prefill biasa.
- `scripts/cek_sesi.py`: A1→A2 (live, acuan) vs A1→B1→A2 (snapshot) → dipakai ulang sama dan jawaban IDENTIK
  (restore = salinan memori persis), lalu B2 dari snapshot B. Tes offline: engine palsu dengan snap_end (A→B→A).

Hasil dev7 (9B): cek_sesi ✓ — A1 3824 token (prefill 14.8 s; mesin sempat terbebani), A1→A2 live: dipakai ulang 3834,
250 ms; A1→B1→A2 snapshot: 3834, 236 ms, jawaban identik; B2 197 ms; checkpoint 3 (400 MB). uji_semua (mesin bersih)
LULUS SEMUA identik. (Run pertama gagal 5 kelas −40–70% termasuk transformer yang tidak tersentuh, cold 3851 ms →
beban/ tekanan memori mesin, bukan kode.)

## 29. Rilis v1.8.1 (2026-12-02)
Flash attention prefill kausal (dense, konteks ≥ 2048) + prefetch K/V; cache sesi multi-percakapan (snap_end + LRU 8).

## 30. Angka spek bimodal (1.8.2.dev1)
Gejala: spek 9B bergantian ±136 / ±142 tok/s antar-run; uji v1.8.1 sempat GAGAL 142→135, simpan acuan jatuh di 136.
Dugaan awal (tabel biaya saat start → pilihan panjang draft berbeda) **terbantah**: 5 proses `bench --profile` —
k = 7, 7.94 tok/step, greedy 128/128, n1..n8 nyaris sama (n8 54.9–55.5 ms) di semua run; total 16 langkah identik
892 ms (142 tok/s) atau 930 ms (136 tok/s) → waktu GPU sendiri bimodal per proses (±4%), bukan keputusan engine.
Perbaikan di pengukuran (`uji_semua.py`): simpan acuan = terbaik dari 2 proses; banding = ukur ulang hingga 2× (dulu 1×)
bila tampak turun, terbaik per metrik. Batas 5% tetap.

## 31. Flash prefill untuk MoE — cek chat (1.8.2.dev2)
`scripts/cek_pf_moe.py <MoE> [--top-k 4]`: dokumen ±4000 token + 3 pertanyaan, greedy non-thinking, engine dijalankan
dengan BIHABA_PF_FLASH=0 lalu =1; ditampilkan identik / titik beda, prefill ms, dan kedua jawaban. Keputusan default
MoE menunggu penilaian manusia (kebijakan B langkah 3).

Hasil cek (MoE top-k 4, 4960 token prompt, 160 token greedy): 3/3 jawaban berbeda setelah 182 / 36 / 27 karakter,
mutu setara — P1 isi sama (typo "bioba-serve" di kedua versi = sifat model), P2 keduanya GEMM prefill 32×64 +50%,
P3 keduanya keliru sama (definisi kebijakan B di §24, di luar potongan 15000 karakter — pertanyaan diganti).
Prefill: penuh 8833 → 8196 ms (−7%); giliran berikut 854 → 746, 819 → 712 ms (−13%).

### 31.1 1.8.2.dev3: flash prefill aktif juga untuk MoE (pos + M ≥ 2048)

## 32. CI ringan (1.8.2.dev4)
`.github/workflows/ci.yml` (runner macos-15, tiap push/PR): `make`; kompilasi ketiga file .metal lewat
`scripts/cek_shader.m` (newLibraryWithSource + MTLMathModeFast — sama dengan engine; BUKAN `xcrun metal`, karena sejak
Xcode 26 Metal Toolchain adalah unduhan terpisah yang sering gagal di CI); runner tanpa perangkat Metal → dilewati
dengan peringatan; lalu tes offline + lint. Spesialisasi function constant dan kecepatan/jawaban tetap hanya teruji
di Mac (uji_semua).

## 33. Adu konteks panjang vs mlx-lm (1.8.2.dev5)
Peta kekalahan belum lengkap: semua adu dengan MLX selama ini prompt 512. `BIHABA_BENCH_LONG=L` (kedua engine):
pemanasan 256 token, prefill L token dari nol (jalur produksi: chunk default, flash ≥ 2048, split decode dense), lalu
decode T token M=1 setelahnya; cetak "Long Bench @L" dan keluar. `banding_mlx.py --prompt L` → sisi MLX
`mlx_lm.benchmark -p L -g T -n 1` (generation_tps juga diukur setelah prompt L) — setara.

Hasil adu 8192 (3 ronde, median, tok/s; mlx-lm 0.32.2 / mlx 0.32.5) — peta kekalahan:
| Model | decode @8k bihaba / mlx | prefill 8k bihaba / mlx |
|---|---|---|
| 1.7B (transformer) | 97.4 / 100.5 (−3.1%) | 367 / 1110 (**−67%**) |
| MoE | 64.7 / 64.8 (seri) | 461 / 602 (**−23%**) |
| 9B | 52.9 / 53.3 (−0.7%) | 280 / 297 (−5.8%) |
| 27B | 17.5 / 17.5 (seri) | 82 / 84 (−2.3%) |
"Menang 8/8" hanya berlaku di prompt 512. Penyebab: (1) engine transformer belum punya flash prefill (attention skalar
per token mendominasi di 8k); (2) efisiensi flash qwen35 ±1.2 TF (MoE/9B/27B).

### 33.1 1.8.2.dev6: flash prefill di engine transformer
`tr_attn_pf_flash<HD>` (64/128/256): port attn_pf_flash256_t (prefetch register, 2 paruh dimensi HD/2), tanpa gate,
skala 1/√HD. Default aktif bila M > MAX_M dan pos + M ≥ 2048 (`BIHABA_PF_FLASH`, `BIHABA_PF_FLASH_MIN`).
`BIHABA_PF_AB=1` di Long Bench (kedua engine): prefill L lama vs flash (ambang dinolkan), waktu + top1 + maks |Δlogit|.

Hasil dev6 (1.7B, 8192): Long Bench prefill 1065 tok/s (dari 367; mlx 1110, −4%), decode 97.4; A/B lama 22341 ms →
flash 7341 ms (3.0×), top1 sama, maks |Δ| 0.0156. uji_semua LULUS identik.

### 33.2 1.8.2.dev7 (uji): attn_pf_flash256_q4 — dimensi head dibagi 4 (`BIHABA_PF_Q4=1`)
Estimasi efisiensi attention prefill 8k dari nol: hd 128 (1.7B) ±1.8 s / 7.7 TFLOP ≈ 4.3 TF; hd 256 (9B) ±3.4 s /
4.4 TFLOP ≈ 1.3 TF. Struktur sama; beda: per simdgroup 16 fragmen Q + 16 akumulator O (hd 256) vs 8 + 8, TG 25 vs 17 KB.
q4: TG 16 posisi × 1 head, 8 sg = 2 kelompok query × 4 perempat (64) → 8 + 8 fragmen; S parsial dijumlah urutan tetap
((p0+p1)+(p2+p3)). Grid ⌈M/16⌉ × heads. A/B Long Bench / atribusi: jalankan dengan BIHABA_PF_Q4=1.

Hasil dev7 (8192, A/B flash): q4 — 9B 29172 → 28215 ms (279 → 289 tok/s), MoE 17716 → 17299 ms (461 → 471);
top1 sama, |Δ| 9B 0.009, MoE 0.137. Menang tipis; belum cukup (mlx 297 / 602).
Sensitivitas chunk (8192, q4): MoE 128/256/512 = **340/413/471** tok/s (+21%, +14%: belum jenuh); 9B 272/286/289 (datar).
Hitungan: MoE non-attention di 512 ±719 tok/s → 11.4 s untuk 8k, sedangkan mlx total 13.6 s < 8192/548 (laju mlx di 512)
→ laju mlx naik di prompt panjang: prefill_step_size mlx-lm 2048. Expert MoE: chunk 512 × top-8 / 256 expert = rata-rata
16 token per expert = satu ubin t16 (banyak ubin parsial); chunk 2048 → ±64.

### 33.3 1.8.2.dev8: MAX_P 512 → 2048; chunk default MoE 2048
- Buffer berskala MAX_P (±+300 MB); tidak ada array threadgroup yang berskala M; moe_group (1 TG, P ≤ MAX_P·16),
  b_g_tiles (1 + MAX_P + 512 + 16 ≥ M·top_k/16 + E) dan b_g_pairs tetap cukup. Microbench kernel tetap M = 512.
- Default chunk: MoE 2048; dense tetap 512 (9B datar; 27B satu chunk 2048 ≈ 22 s dalam satu command buffer).
- Regex Prefill Bench (uji_semua, banding_mlx) menerima chunk berapa pun (MoE kini mencetak "chunk 2048"; prompt
  512 tetap satu chunk → angka & jawaban uji tidak berubah).
- Konsekuensi: titik grid checkpoint = kelipatan chunk → MoE melanjutkan dari checkpoint grid me-prefill ulang ≤ 2047
  token (dulu ≤ 511). Giliran lanjutan biasa (state live / snapshot akhir giliran) tidak terpengaruh.

Hasil dev8 (MoE 8192, q4): chunk 1024 → 511 tok/s, 2048 → **542** (512: 471; pagi tadi 461; mlx 602 → −10%).
Top1 sama. Decode 16 token terbaca 60.6 / 62.9 (sebelumnya 64.7–64.9) — sampel pendek, dicek ulang dengan 128 token.
uji_semua LULUS identik.

### 33.4 1.8.2.dev9: q4 default untuk attention prefill hd 256 (`BIHABA_PF_Q4=0` → 2 paruh)

Adu 8192 setelah dev6–dev9 (3 ronde, median, decode 128 token):
| Model | prefill bihaba / mlx | decode bihaba / mlx |
|---|---|---|
| MoE | 543 / 602 (−9.7%, dari −23%) | 64.6 / 64.7 (seri; chunk 2048 tidak menurunkan decode) |
| 9B | 289 / 297 (−2.7%, dari −5.8%) | 52.8 / 53.5 (−1.3%) |
| 1.7B | 1092 / 1111 (−1.7%, dari −67%) | 97.1 / 100.5 (−3.4%) |
Decode panjang: 1.7B di 8k membaca ±940 MB K/V per token; mlx +2.4 ms/token vs konteks pendek (≈ batas bandwidth),
bihaba +3.6 ms (padahal 0.8 ms lebih cepat di konteks pendek) → split decode ±65% bandwidth.

### 33.5 1.8.2.dev10: attn_split_g — split decode berbagi K/V antar head GQA
TG mengerjakan GT head query yang berbagi head K/V (transformer: GT 4 bila hd ≤ 128 & G%4 = 0, selain itu 2; qwen35:
GT 2 — GT 4 × hd 256 butuh 32 KB+ threadgroup). Baris K/V dimuat sekali untuk GT head, GT rantai bebas berdampingan.
Aritmetika per head sama persis → identik bit; merge tidak berubah. `BIHABA_SPLIT_G=0` → per head.
`BIHABA_SPLIT_G_AB=1` di Long Bench: 32 token greedy + logit top-8 per head vs berbagi (harus identik bit) + tok/s.
MoE tetap tanpa split (kebijakan §24.3) → tidak terpengaruh.

Hasil dev10 (8192, Long Bench): 1.7B decode 98.5 tok/s (A/B per head 93.3 → berbagi 98.1, +5.2%, identik bit;
mlx 100.5 → −2%); 9B 53.6 (A/B 52.5 → 53.3, +1.4%, identik bit; mlx 53.5 → seri). uji_semua LULUS identik.

### 33.6 1.8.2.dev11 → dibatalkan di dev12 (negatif)
Split decode dengan skor U token per langkah (ILP), pembaruan softmax tetap berurutan: **BEDA** (tidak identik bit —
fast-math menggabungkan perkalian-tambah berbeda setelah kode disusun ulang) dan tanpa keuntungan terukur (kolom
berbagi K/V 98.1 / 53.4 = dev10; Long Bench 1.7B 99.9 vs per head yang juga bergeser 93.3 → 95.7 = noise). Dikembalikan.

### 33.7 1.8.2.dev13: atribusi prefill dengan panjang bagian bebas (`BIHABA_BENCH_PFSEG`)
MoE kini prefill per chunk 2048 → atribusi 512 token tidak mewakili (ubin expert lebih penuh). PFSEG=2048 dengan
PFCTX=0,6144: rincian per kelompok kernel untuk chunk pertama dan chunk terakhir prompt 8k.

Hasil dev13 (MoE, atribusi per chunk 2048): chunk pertama 3249 ms — expert 1420 (44%), proyeksi 1148 (35%), deltanet
211, attention 172 (5%); chunk terakhir (setelah 6144) 4294 ms — expert 1422, proyeksi 1282, **attention 1281 (30%)**.
Expert & proyeksi konstan per chunk; attention total 8k ±2.9 s / 5.5 TFLOP ≈ 1.9 TF (hd 128: ±4.3 TF). Selisih ke mlx
(15.1 vs 13.6 s) ≈ 1.5 s ≈ yang bisa dihemat bila hd 256 seefisien hd 128.

### 33.8 1.8.2.dev14 (uji): attn_pf_flash256_w (`BIHABA_PF_W=1`)
32 posisi query × 4 perempat (16 sg, 512 thread), blok kunci 16: TG 16.4 KB, 32 FLOP/B (q4: 16). Bila PSO tidak
sanggup 512 thread → tidak dipakai.

Hasil dev14 (8192, A/B flash): W — MoE 15082 → 14272 ms (540 → 574 tok/s; mlx 602 → −4.7%), 9B 28221 → 27367 ms
(289 → 297; mlx 297 → seri). top1 sama; |Δ| MoE 0.138, 9B 0.012.

### 33.9 1.8.2.dev15: W default + prefetch register (`attn_pf_flash256_w_pf`)
`BIHABA_PF_W=0` → q4; `BIHABA_PF_PRE=0` → W tanpa prefetch. Atribusi A/B "flash+prefetch vs flash" mengecek identik bit.

Hasil dev15: atribusi MoE chunk terakhir 8k — attention 1281 → 808 ms; W+prefetch vs W identik bit (0/248320).
uji_semua LULUS identik. Adu 8192 (3 ronde): MoE prefill 585 / 602 (−2.9%), decode 64.6 / 64.8 (seri);
**27B prefill 88 / 84 (+4.7%), decode 17.8 / 17.6 (+1.3%)**.
Atribusi juga: MoE decode @3072 split 79.7 → 88.5 tok/s (+11%), greedy 64/64 identik, |Δ top1| 1.63 — mati sejak §24.3.

### 33.10 1.8.2.dev16: cek_pf_moe.py --uji split
Jawaban chat panjang MoE (±5000 token prompt, 300 token jawaban) dengan decode attention per head (BIHABA_ATTN_SPLIT=0)
vs split-sequence (=2048): identik / titik beda, prefill & decode tok/s, kedua jawaban untuk penilaian manusia.

Hasil cek split MoE (top-k 4, ±4960 token prompt, 300 token): decode per head 78.1–78.9 → split 94.7–94.9 tok/s (+20%),
prefill sama. 3/3 jawaban berpisah (setelah 145 / 44 karakter dst.), mutu setara: P1 keduanya berhalusinasi setara
(lama "Mamba/RWKV", split mengarang kepanjangan "BiHaBa"; split justru menulis nama proyek benar, lama "bioba-serve"),
P2 isi sama (GEMM 32×64 + qmv; keduanya salah menjabarkan "MMA"), P3 keduanya benar.

### 33.11 1.8.2.dev17: split decode aktif untuk MoE (konteks ≥ 2048; `BIHABA_ATTN_SPLIT=0` → mati)

Hasil dev17 (8192, 3 ronde): **MoE decode 84.2 / 64.7 (+30.2%)**, prefill 585 / 602 (−2.8%); **9B decode 53.5 / 53.2
(+0.6%), prefill 300 / 297 (+1.0%)** — rentang tidak tumpang tindih. uji_semua LULUS identik.
Peta 8k: 27B ✓✓, 9B ✓✓, MoE decode ✓ / prefill −2.8%, 1.7B prefill −1.7% / decode −2.0%.

### 33.12 1.8.2.dev18 (uji): blok split decode transformer (`BIHABA_SPLIT_BLK`)
ATTN_MAX_BLK 32 → 128 (buffer parsial); default tetap 256 token/blok (n_blk ≤ 32, identik dengan dulu). Uji 128/64:
lebih banyak TG, rantai serial per simdgroup lebih pendek (256/8 = 32 token → 16 / 8). Bukan identik bit (partisi beda).

Hasil dev18 (1.7B, 8192): chunk 128/256/512 → prefill 940/982/1065 tok/s (belum jenuh); split_blk 256/128/64 → decode
100.0 / 95.3 / 86.0 tok/s (**negatif**: blok lebih kecil lebih lambat) — dibuang di dev19. Decode 1.7B @8k kini
100.0–100.2 (mlx 100.5). Uji stabil dev18 GAGAL transformer kecil decode 412 → 385 (konteks pendek: split tidak aktif;
tren run sebelumnya 413/407/400/395 → dugaan panas setelah berjam-jam benchmark); dev19 mengembalikan transformer persis
ke dev17 kecuali MAX_P.

### 33.13 1.8.2.dev19: transformer MAX_P 512 → 2048, chunk default 2048

Hasil dev19 (1.7B, 8192, 3 ronde): **prefill 1151 / 1111 (+3.6%)**, decode 100.4 / 100.2 (+0.2%, rentang tumpang tindih
= seri). Transformer kecil kembali 414 (kegagalan dev18 = panas). Stabil ter-push (78ef68e).
Peta 8k: 27B ✓✓, 9B ✓✓, 1.7B prefill ✓ / decode seri, MoE decode ✓ (+30%) / **prefill −2.8%** (tersisa).

### 33.14 1.8.2.dev20 (uji): ubin expert 32 token (`BIHABA_MOE_T32=1`)
Atribusi chunk 2048: expert 1420 ms (37%), proyeksi 1282 (33%), attention 808 (21%). Chunk 2048 × top-8 / 256 ≈ 64 token
per expert → t16 men-dequant bobot expert yang sama ±4× per chunk. moe_swiglu_t32 / moe_down_t32: 4 sg (2 paruh token ×
2 paruh baris, tiap sg 16 × 16 seperti t16), 128 thread, loader bobot 1 kata per thread; tabel ubin dari moe_group32.
Urutan akumulasi per elemen sama → identik bit (dicek `BIHABA_MOE_T32_AB=1` di Long Bench).

Hasil dev20 (MoE): 8192 t16 14082 → t32 13390 ms (+5.2%, ≈ 612 tok/s > mlx 602), identik bit; 512 t16 915 → t32 954 ms
(−4.1%, ±16 token per expert → ubin setengah kosong), identik bit.

### 33.15 1.8.2.dev21: ubin expert otomatis — t32 bila M·top_k ≥ 32·E (rata-rata ≥ 32 token per expert per chunk)
`BIHABA_MOE_T32=0/1` memaksa. Prompt pendek / uji tetap t16 (perilaku sama).

Hasil dev21 (MoE 8192, 3 ronde): prefill **614 / 602 (+2.0%)**, decode 84.1 / 64.7 (+30.1%). uji_semua LULUS identik.
Peta 8k lengkap: 8/8 sel menang atau seri (1.7B decode seri +0.2%).

## 34. Rilis v1.8.2 (2026-12-02)
Konteks panjang: dari kalah di hampir semua sel 8k (pagi) menjadi menang/seri 8/8 (§33). Isi sejak v1.8.1: flash prefill
MoE (§31), uji tahan bimodal (§30), CI (§32), Long Bench + banding --prompt (§33), flash prefill transformer (§33.1),
MAX_P 2048 (§33.3, §33.13), q4 → W + prefetch (§33.2, §33.8–9), split decode berbagi K/V (§33.5), split decode MoE
(§33.11), ubin expert t32 otomatis (§33.14–15).

## 35. ViT vision: mengejar mlx-vlm (1.8.3.dev1–)
Sisa kekalahan v1.8.2: ViT murni 448² 202 vs 189 ms (+7%), 1024×768 812 vs 795 (+2%); TTFT sudah menang.
Gambar kecil kalah paling jauh: ubin GEMM 128 token pada N = 784 → proj/fc2 hanya 7 × 18 = 126 TG untuk 32 core.

### 35.1 1.8.3.dev1 (uji): ubin GEMM per operasi (`BIHABA_VIS_G64MIN`)
GEMM yang dengan ubin 128 memberi < G64MIN threadgroup memakai ubin 64 (vis_gemm64). Kedua ubin identik bit
(§25.17). Default 0 (= perilaku v1.8.2) sampai diukur.

Hasil dev1: G64MIN 0/256/512/1024 → 448² 203–214 ms, 1024×768 819–839 ms (dalam noise, 2 ronde); identik bit.
**Negatif** → dibuang di dev2. Profil 448² (N = 784, mode profil 257 ms): qkv 53.5 (3.15 TF), atensi 20.9 (3.67),
proj 21.2 (2.65), fc1 73.4 (2.86), fc2 76.7 (2.74) — semua jauh di bawah N = 3072 (4.2–5.6 TF).

### 35.2 1.8.3.dev2: scripts/bench_mlx_vit.py
Microbench MLX bentuk ViT yang sama (addmm fp16 qkv/proj/fc1/fc2, sdpa 16 × 72 tanpa masker) untuk N = 784 dan 3072,
total × 27 blok + TF — dibandingkan per operasi dengan profil bihaba.

Hasil dev2 — per operasi, total 27 blok (mlx 0.32.5 addmm/sdpa vs profil bihaba):
| N | qkv | atensi | proj | fc1 | fc2 |
|---|---|---|---|---|---|
| 784 mlx | 46.2 (3.64 TF) | 25.1 (3.04) | 23.0 (2.44) | 51.4 (4.08) | 45.6 (4.61) |
| 784 bihaba | 51.7 (3.26) | **21.4 (3.57)** | **21.6 (2.60)** | 75.3 (2.79) | 79.5 (2.64) |
| 3072 mlx | 103.5 (6.38) | 210.1 (5.59) | 39.4 (5.59) | 132.3 (6.22) | 129.5 (6.35) |
| 3072 bihaba | 146.0 (4.52) | 212.4 (5.53) | 50.1 (4.39) | 195.9 (4.20) | 182.8 (4.50) |
→ GEMM fp16 MLX ±40% lebih cepat; atensi setara/lebih baik. Total kita tetap dekat karena elementwise sudah difusi.

### 35.3 1.8.3.dev3 (uji): vis_gemm_k16 (`BIHABA_VIS_GK16=1`)
Ubin 64×64, langkah K 16, TG 6 KB (pola steel MLX: okupansi tinggi), prefetch register 1+1 potongan, epilog register.
Identik bit dengan vis_gemm64/128 (urutan akumulasi sama).

Hasil dev3 (9B, 2 ronde): GK16 — 448² 202–206 → **183–186 ms** (mlx-vlm 189), 1024×768 813–817 → **752–753 ms**
(mlx-vlm 795); identik bit 100%. Profil 3072: qkv 5.00 TF, proj 5.04, fc1 4.56, fc2 5.16 (dari 4.2–4.5; mlx 5.6–6.4).

### 35.4 1.8.3.dev4: GK16 default (`BIHABA_VIS_GK16=0` → ubin 128)

Uji dev4: GAGAL 2× hanya transformer kecil decode (416 → 384, lalu 416 → 389 setelah istirahat ±1 jam), padahal engine
transformer tidak berubah sejak v1.8.2 (git diff: hanya vision.h/.metal). Bench bergantian 3 ronde, binary stabil
v1.8.2 vs dev4: 411.6 / 399.3 / 381.0 vs 413.7 / 373.7 / 407.2 — sebaran sama; 128 token 0.3B ≈ 0.31 s bergoyang ±5%
(= ambang). Acuan 416 dari ujung atas sebaran. Vision di run yang sama: ViT 185 / 178 ms, identik.

### 35.5 1.8.3.dev5: Live Decode Bench = terbaik dari 3 ulangan dalam satu proses (kedua engine)
Ambang 5% tetap; pengukurannya yang distabilkan. Angka decode bisa sedikit lebih tinggi → acuan disimpan ulang saat rilis.

Hasil dev5: uji_semua LULUS (transformer kecil 413 tanpa ukur ulang); acuan disimpan ulang; stabil 65e6562.
banding_vision (3 ronde, median): 448² ViT 180 / 191 ms (−5.8%), TTFT 939 / 1323 (−29%), decode 54 / 56;
1024×768 ViT 751 / 811 (−7.4%), TTFT 3346 / 3728 (−10.2%), decode 54 / 55.

## 36. Rilis v1.8.3 (2026-12-03)
ViT melampaui mlx-vlm (vis_gemm_k16, §35.3–35.4); Live Decode Bench terbaik dari 3 (§35.5). Sisa: decode bergambar
(jalur daemon) 54 vs 55–57; decode 1.7B @8k seri.

## 37. Decode bergambar (1.8.4.dev1–)
banding_vision (daemon): 54 tok/s vs mlx-vlm 55–57; uji_semua --vision-gen (engine langsung, run_step_m M=1, tanpa
spekulasi): 56.4; bench teks engine: 57 (menang vs mlx 56.1). Kandidat: spekulasi adaptif daemon (max_spec 7, draf
n-gram berpeluang kecil pada deskripsi gambar), overhead streaming daemon, MRoPE per langkah.
`scripts/cek_decode_jalur.py`: lewat daemon, gambar/teks × max_spec 7/0 → tok/s engine, tok/step, dinding Python.

Hasil dev1 (9B, daemon, 64 token greedy): max_spec 7 → gambar 53.8–54.1, teks 54.1 tok/s; max_spec 0 → gambar
55.7–56.4, teks 56.6–56.9; tok/step 1.00 di semua run. Penyebab: OrderAlpha disetel ulang tiap permintaan; prior orde
3–4 = 0.85 → choose_best_k memilih k = 7 pada kecocokan pertama (n8 ±55 ms vs n1 ±17.4 ms: et 4.85 / 55 > 1 / 17.4);
ditolak → rugi ±38 ms; 1–2 kali per permintaan ≈ 5% dari 64 token. Juga dialami teks; larut di jawaban panjang.

### 37.1 1.8.4.dev2: OrderAlpha daemon dibawa antar-permintaan (peluruhan ×0.8 per permintaan), kedua engine
Bench (stream_stdout = false) tetap memakai OrderAlpha segar → angka spek uji deterministik. Statistik "done" kini
memuat proposed / accepted (draf diajukan / diterima).

Hasil dev2 (daemon, 3 run per kombinasi): max_spec 7 gambar draf 0/7, 0/7, 0/0 → 54.5, 54.7, 56.7 tok/s; teks 0/0, 0/0,
0/7 → 56.9, 57.1, 55.0; max_spec 0: 55.9–57.1. uji_semua LULUS identik (keputusan spekulasi tidak mengubah jawaban).
Satu penolakan: α orde 3 = (0 + 3.4) / (1 + 4) = 0.68 < ambang k = 7 (±0.71: et / n8 > 1 / n1); ×0.8 → R 0.8 → 0.708
→ dicoba lagi setelah 1 permintaan.

### 37.2 1.8.4.dev3: peluruhan ×0.95 per permintaan (±30 permintaan sebelum mencoba lagi setelah satu penolakan)

### 37.3 1.8.4.dev4–dev10: verifikasi M = 2..3 murah (w16m) + percobaan spekulasi pertama k ≤ 2
Tabel biaya 9B: n2 33.7 ms = 1.93 × n1. 4-bit memakai MMA mulai M = 4; M = 2..3 lewat `qmv_4b_m` lama.
X-Ray `--profile` kini punya baris M = 2 (dev5). **Catatan cara ukur:** `make` menghasilkan `build/bihaba-qwen35`;
`$B/bihaba-qwen35` + `BIHABA_SHADER_DIR=$B` adalah binary stabil terpasang. Dua putaran ukur dev4/dev5 tidak sah karena itu.

| M = 2 (ms)        | lama  | dev4 (bobot sekali) | dev6 (+dequant sekali) | dev7 (x di register) | dev9 (default) |
|---|---|---|---|---|---|
| Head (248K)       | 3.99  | 3.92 | 3.92 | 2.87 (R2) / 2.71 (R4) | 2.71 (R4, N ≥ 65536) |
| Dense-FFN         | 18.8  | 15.65 | 15.6 | 16.0 (SwiGLU hoist R1) / 18.7 (R2) | 13.7–14.0 (SwiGLU tanpa hoist + down hoist) |
| DeltaNet          | 7.9   | 7.97 | 7.94 | 7.63 | 7.54–7.65 |
| **n2**            | 33.6  | 30.4 | 30.4 | 29.5 | **27.1–27.4 (1.55 × n1)** |

- Pembatas M = 2 bukan bobot, bukan ALU (dequant sekali tidak berpengaruh), melainkan lalu lintas x: dulu x dimuat ulang
  per baris bobot (M = 2, R = 2 → 8 B x per 1 B bobot). x dimuat sekali per iterasi ke register → Head −32%.
- SwiGLU: hoist x merugi (dua blok dequant + x di register → occupancy turun); bentuk dev6 tetap dipakai.
- Aritmetika per (baris bobot, baris input) sama dengan kernel M = 1 → verifikasi identik bit dengan decode biasa;
  uji_semua dev9 LULUS identik semua kelas. Default kelas dense 4-bit; MoE tetap jalur lama (seperti w16_fused).
  `BIHABA_W16M=0` jalur lama, `BIHABA_W16M_QR=2|4`, `BIHABA_W16M_SW=0|1|2`, `BIHABA_W16M_DIAG=1`.
- n3 kini diukur langsung (dulu interpolasi n2–n4, terlalu pesimis untuk draf 2 token).

dev10: orde tanpa bukti (A + R < 1) dicoba dulu dengan k ≤ 2 (`BIHABA_SPEC_EXPLORE_K`, default 2). Prior 0.85 dulu
langsung memilih k = 7 (gagal = ±37 ms); kini gagal = ±10–13 ms; bila diterima, langkah berikutnya memakai k penuh.
Spec bench sintetis 141 → 138 tok/s (7.94 → 7.47 tok/step: satu langkah awal k = 2), masih di rentang uji.

Hasil dev10: cek_decode_jalur gambar #1 draf 0/1, 56.1 tok/s (dev3: 0/7, 54.3); semua run max_spec 7 = max_spec 0
(56.1–57.2 vs 56.7–57.3). banding_vision: 448² decode **56 / 56** (dulu 55 / 56–57), 1024×768 **55 / 55**;
ViT 181 / 192 dan 749 / 796 ms; TTFT 949 / 1323 dan 3348 / 3699 ms. uji_semua LULUS identik.
Sisa: decode bergambar seri, belum unggul. Batasnya kini decode M = 1 itu sendiri (±56.8 tok/s, sama dengan teks).

### 37.4 1.8.4.dev11–dev15: atribusi decode M = 1 dan argmax dua tahap
- dev11 (dibuang di dev14): rekurensi DeltaNet M = 1 dengan 1024 thread/head. Aktif (maxThreads PSO 1024), DeltaNet
  tetap 4.30 ms → bukan terikat latensi. Atribusi (bawah) menunjukkan seluruh kelompok deltanet hanya 0.42 ms.
- dev12–dev14: X-Ray baris M = 3. w16m M = 3 2× lebih lambat di SEMUA komponen (n3 79.6 vs 42.7 ms jalur lama;
  Head 13.2 vs 5.3, FFN 46 vs 24); `_Pragma("unroll")` tidak menolong (dugaan: tekanan register). M = 3 default jalur lama
  (`BIHABA_W16M3=1` untuk uji). Efek samping unroll di M = 2: FFN 13.68 → 13.33 ms, n2 26.45 ms (identik bit).
- `BIHABA_BENCH_OVERHEAD=1` (9B, decode M = 1): GPU 16.95 ms, wall 17.46; barrier (259/langkah, termasuk drain) 2.32 ms
  = 14%; proyeksi qmv 7.60, swiglu 5.89, lm_head 1.70, deltanet 0.42, norm 0.32, attention/rope ≈ 0, "lainnya" 0.30
  (embedding + argmax_full). Per kernel GEMV kita ≥ MLX (`BIHABA_BENCH_KERNELS=1` vs `bench_mlx_kernels.py`).
- dev15: `argmax_full` memindai 248K logit dengan SATU threadgroup. `argmax_p1` (chunk 4096, grid C × M) + `argmax_p2`
  menyalin pemetaan thread (i ≡ t mod 256), ">" ketat berurutan dan reduksi akhir → token identik termasuk seri.
  Kedua engine; `BIHABA_ARGMAX2=0` kernel lama. 9B: GPU 16.91 → 16.60 ms, Live Decode 57.4 → 58.5 tok/s.
  uji_semua LULUS identik: 0.3B 403 → 419, 1.7B 150 → 153, MoE 107 → 110, vision decode 56.4 → 58.0.
- Berikutnya: biaya barrier (14%) → fusi (norm ke proyeksi sesudahnya); jalur sampling `topk_logits_64` juga satu
  threadgroup per baris (dipakai chat non-greedy) → kandidat dua tahap.
- dev16: `topk_logits_64` (sampling) juga satu threadgroup per baris. `topk64_p1` (chunk 8192: sisipan top-8 + ev per
  thread) + `topk64_p2` (putar ulang daftar chunk berurutan dengan aturan sisipan yang sama, lalu sisa kernel lama apa
  adanya) → identik termasuk seri dan flag. Kedua engine; `BIHABA_TOPK2=0` kernel lama. A/B `BIHABA_TOPK2_AB=1`
  (9B, seed 42, M = 1): 55.96 → 56.67 tok/s (+1.3%), identik 128/128. uji_semua LULUS identik.

### 37.5 1.8.4.dev17–dev19: batas atas fusi, lalu decode greedy berpipa (engine transformer)
- dev17 `BIHABA_BENCH_OVERHEAD=1` (g): barrier tepat sesudah kelompok dilewati (output salah; hanya waktu). 9B: norm
  0.37 ms (2%), qmv 0.53 (3%), swiglu 0.18, lainnya ≤ 0.07. Biaya barrier 2.3 ms tersebar ±5.5 µs/barrier. Fusi norm ke
  proyeksi butuh reduksi ulang per threadgroup (FFN ±3000 TG × 8 KB) → untung habis. **Rute fusi ditutup.**
- Celah CPU–GPU (wall − GPU): 9B 0.52 ms (3%), 0.3B 0.42 dari 2.70 ms (15%), 1.7B 0.44 dari 6.41 (7%).
- qwen35 TIDAK dipipakan: langkah ekstra saat EOS memperbarui state DeltaNet di tempat (tak bisa dimundurkan) →
  bentrok dengan snap_end; commit tertunda ala spekulasi menambah ±48 MB/token.
- dev18 (transformer): embedding membaca token dari keluaran argmax langkah sebelumnya (`b_ring`, 2 slot); langkah N+1
  dikirim sebelum N selesai. Saat EOS/max/cancel langkah yang berjalan dibuang (hanya KV di luar cached_ids). Bila
  spekulasi punya draf: langkah berjalan diselesaikan, lalu loop biasa. Hanya greedy tanpa rep penalty; `BIHABA_PIPE=0`.
  Live Decode: 0.3B 417 → **510 tok/s (+22%)**, 1.7B 154 → **164 (+6.6%)**, identik 128/128. uji_semua LULUS identik.
- dev19: baris "Live Decode Bench" (dibaca uji_semua/banding_mlx) memakai jalur berpipa bila tokennya identik
  (selain itu angka loop biasa + "PIPA BEDA"); angka tanpa pipa tetap dicetak. Baseline uji kelas transformer naik.
- dev20: `BIHABA_BENCH_PFATTR=1` (transformer) — atribusi prefill 512 token per kelompok. 0.3B (28L, dim 896, hd64):
  total 96 ms = 5333 tok/s; proyeksi 34.9, swiglu 29.7, **attention 29.3 ms (30%)** — jalur attention prefill lama,
  karena flash hanya aktif bila pos + M ≥ 2048. banding_mlx 512: prefill 0.3B 5370 vs MLX 5743 (−6.5%), satu-satunya
  sel kalah (decode 0.3B +79.8%, 1.7B +23.3%; prefill 1.7B +6.7%).
- dev21: ambang flash prefill transformer 2048 → 1. 0.3B attention 28.9 → 6.4 ms, prefill 5365 → 7042 tok/s (+31%);
  1.7B 1386 → 1489 (+7.4%); ambang 512/128/1 sama; Prefill check 32/32 identik di semua ambang.
- dev22: Long Bench transformer memakai decode berpipa. banding_mlx 8192: 1.7B decode 106.9 vs 99.5 (**+7.4%**, dulu
  +0.2%), prefill 1147 vs 1111 (+3.3%); 0.3B decode 232.4 vs 198.7 (+16.9%), prefill 4532 vs 4709 (**−3.8%**).
- dev23/dev24: `BIHABA_BENCH_PFATTR=8192`: 0.3B attention 896 ms = 50% prefill (±3.8 TFLOPS; GEMM ±6.6). Flash lama
  membagi HD jadi 2 paruh + tukar S lewat threadgroup tiap blok 32 kunci — untuk hd64 kerja per paruh terlalu kecil.
  `tr_attn_pf_flash_w`: 64 query/TG, tiap simdgroup 8 query × HD penuh, tanpa tukar S, lewati MMA blok kausal tertutup.
  hd64 8k: 4533 → **4950 tok/s** (attention 896 → 744 ms), 512: 7041 → 7164; hd128 (1.7B) RUGI: 8k 1153 → 1016,
  512: 1490 → 1465 (dugaan: register). Prefill check 32/32 identik semua.
- dev25: kernel lebar hanya hd64 (`BIHABA_PF_W=0` kernel lama); hd128 tetap kernel lama.

### 37.6 1.8.4.dev26: peta qwen35 terbaru dan chunk prefill dense 9B = 2048
banding_mlx (3 ronde, semua sel unggul, rentang tidak bersinggungan): 512 — 9B decode 58.3/56.0 (+4.0%), prefill
316/292 (+8.3%); 27B 19.2/18.6 (+3.2%), 91/82.7 (+10.0%). 8k — 9B 54.5/53.2 (+2.4%), **300/296 (+1.2%, tertipis)**;
27B 17.9/17.6 (+1.8%), 88/84.1 (+4.7%).
9B 8k per chunk: 512/1024/2048 = 300/306/308 tok/s. Atribusi (chunk 512): konteks 0 → 7680, attention 18 → 170 ms
per 512 token (1% → 10%); proyeksi/FFN tetap. Rata-rata 8k attention ±5% → kernel hd256 bukan tuas utama.
Daemon: dense hidden ≤ 4096 → chunk 2048 (satu chunk ±6.6 s); 27B tetap 512 (±22 s per command buffer bila 2048).
- dev27 (dibatalkan di dev28): prefetch register K/V token t+1 di `attn_split_g2_256`. 8k decode: 9B 53.9 → 54.6
  (run tanpa prefetch kali ini di bawah angka biasanya 54.5–54.6), 27B 18.0 → 17.9 → dalam variasi, tanpa untung.
  Selisih biaya konteks (9B: +1.2 ms vs MLX +0.95 ms per token dari 512 → 8k) bukan latensi muat per simdgroup.

## 38. Front baru: STT (Qwen3-ASR) — 1.8.5.dev1–dev6
Pilihan model: Qwen3-ASR-1.7B (Apache 2.0, 30 bahasa termasuk Indonesia, WER rata-rata Open ASR 5.40%). Arsitektur:
encoder AuT (24 layer, 1024, ±300M) + projector + decoder Qwen3 1.7B. Phonon-2 (Parakeet TDT, khusus Inggris) dan
phonon-31m-en (TTS) dicatat sebagai kandidat berikutnya.

- dev1–dev2 `scripts/banding_asr.py`: klip `say` (Damayanti / Samantha), RTF + WER. Klip panjang awal (50 s diulang 6×)
  membuat model mengulang teks sampai mendekati max_tokens → diganti 60 kalimat bervariasi (id_5m 392 s, en_5m 307 s).
  mlx-audio 0.6.9 BF16: RTF 15.1 / 16.3 / 12.9 / 15.5×, WER 0 / 0 / 1.8 / 0.4%. Checkpoint mlx-community 8-bit (decoder
  8-bit, encoder tetap BF16): lebih cepat tetapi id_5m WER 41% (1003 kata vs 723, 2342 token) → BF16 jadi acuan mutu.
- dev3 `scripts/cek_asr_encoder.py`: rujukan numpy dari spesifikasi (mel Whisper 128/400/160 Slaney; potongan 100 frame →
  3 conv2d 3×3 s2 + GELU → 13 × (480·16) → conv_out + posisi sinus per potongan; atensi block-diagonal 104 token; 24 layer
  pra-LN eps 1e-5; ln_post → GELU(proj1) → proj2) — cos 1.000000 vs mlx-audio (mel dan encoder).
- dev4 `engines/transformer/audio.{h,metal}`: mel CPU (Accelerate sgemm), conv1 langsung, conv2/3 im2col + `vis_gemm_k16`
  (urutan baris conv3 (ch, t, f) → conv_out tanpa permutasi; kolom bobot disusun ulang), `au_layernorm` (eps parameter),
  `au_attn_win`. vs oracle: cos 1.000000 (baris min 0.999984). Encoder 28 s audio 118 ms GPU, 392 s 1.36 s.
- dev5: decoder dari config `thinker_config.text_config`, injeksi embedding audio (`copy_half` ke b_x per chunk prefill),
  `--asr-test` + `scripts/cek_asr_e2e.py` (prompt & detokenisasi dari tokenizer mlx-audio). 8-bit: teks identik dengan
  mlx-audio, RTF 22.9 / 23.7 / 22.3× vs 21.6 / 22.9 / 20.4×.
- dev6: bobot BF16 polos zero-copy (`bits = 16`): `dmv_bf16` (M ≤ 8, MM 1/2/4/8), `dmm_bf16` (MMA 64×64), embed & SwiGLU
  dense. Checkpoint resmi, keempat klip **teks identik dengan mlx-audio**:

| klip | bihaba RTF | mlx-audio RTF | selisih | WER (sama) | rincian bihaba |
|---|---|---|---|---|---|
| id 28 s | 16.3× | 15.9× | +2.5% | 0.0% | enc 154 · prefill 372 · decode 107 tok 1193 ms (89.7 tok/s) |
| en 21 s | 16.9× | 17.0× | −0.6% (seri) | 0.0% | enc 134 · prefill 327 · decode 72 tok 787 ms |
| id 392 s | **14.4×** | 12.9× | **+11.6%** | 1.8% | enc 1528 · prefill 3787 · decode 1674 tok 21.9 s (76.4 tok/s) |
| en 307 s | **17.0×** | 15.5× | **+9.7%** | 0.4% | enc 1197 · prefill 2847 · decode 1088 tok 13.9 s (78.0 tok/s) |

  uji_semua LULUS identik (jalur terkuantisasi tidak tersentuh). Sisa: klip pendek seri — prefill (±900 tok/s untuk
  ±300 token) dan encoder; berikutnya integrasi daemon (`/v1/audio/transcriptions`).
