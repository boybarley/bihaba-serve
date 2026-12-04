#!/usr/bin/env python3
"""Acuan STT: Qwen3-ASR di mlx-audio (dan nanti bihaba) pada klip uji yang sama.

  python3 scripts/banding_asr.py ~/models/Qwen3-ASR-1.7B [--audio-python ~/audio-env/bin/python] [--ronde 3]

Klip uji dibuat sekali di ~/bihaba-acuan/asr/ dengan `say` macOS (suara Damayanti untuk Indonesia, Samantha untuk
Inggris), lalu diubah ke WAV 16 kHz mono 16-bit dengan `afconvert`. Klip sintetis: deterministik dan teks acuannya
pasti, jadi WER di sini terutama memeriksa kebenaran implementasi (bukan ketahanan terhadap derau). Klip panjang
(±5 menit) = sambungan klip Indonesia + Inggris, untuk mengukur throughput.

Diukur per klip: waktu dinding terbaik dari N ronde (setelah 1 pemanasan), RTF = durasi audio / waktu (×, lebih besar
lebih cepat), WER terhadap teks acuan, dan teks hasil.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import wave
from pathlib import Path

HOME = Path.home()
OUT = HOME / "bihaba-acuan" / "asr"

TEKS = {
    "id_30s": ("Damayanti", "Indonesian",
               "Selamat pagi semuanya. Hari ini kita akan membahas cara kerja mesin inferensi lokal di komputer Apple. "
               "Model bahasa besar dapat berjalan sepenuhnya di perangkat sendiri tanpa mengirim data ke internet. "
               "Keuntungannya adalah privasi yang lebih baik, biaya yang lebih rendah, dan respons yang cepat. "
               "Namun kita perlu memperhatikan memori, kecepatan membaca bobot, dan efisiensi setiap kernel."),
    "en_30s": ("Samantha", "English",
               "Good morning everyone. Today we will look at how a local inference engine works on an Apple computer. "
               "Large language models can run entirely on your own device without sending any data to the internet. "
               "The benefits are better privacy, lower cost, and fast responses. "
               "However, we need to watch memory use, weight bandwidth, and the efficiency of every kernel."),
}


# 1.8.5.dev2: klip panjang dari kalimat BERVARIASI (dulu klip 50 s diulang 6× → model mengulang teks sampai mendekati
# max_tokens 8192: 133 s untuk 295 s audio — artefak data uji, bukan ukuran kecepatan). Kalimat dibangkitkan
# deterministik dari daftar kata, jadi teks acuannya tetap pasti untuk WER.
def kalimat_panjang(bahasa: str, n: int) -> str:
    if bahasa == "id":
        siapa = ["Tim riset", "Para pengembang", "Guru kami", "Petani di desa", "Mahasiswa baru", "Pengusaha kecil",
                 "Dokter muda", "Nelayan Aceh", "Penulis buku", "Kepala sekolah", "Pemain musik", "Arsitek kota"]
        kerja = ["menguji", "memperbaiki", "mempelajari", "membandingkan", "mengukur", "merancang", "mencatat", "membagikan"]
        apa = ["mesin cetak lama", "jaringan listrik", "sistem irigasi", "aplikasi sekolah", "peta wilayah",
               "resep tradisional", "laporan keuangan", "jembatan bambu", "kebun kopi", "perpustakaan digital"]
        kapan = ["pada pagi hari", "setelah hujan reda", "menjelang malam", "selama dua minggu", "di akhir bulan",
                 "sebelum musim panen", "sejak tahun lalu", "di tengah liburan"]
        hasil = ["hasilnya cukup memuaskan", "banyak warga merasa terbantu", "biayanya turun hampir separuh",
                 "masalah utamanya akhirnya ditemukan", "semua catatan disimpan dengan rapi", "prosesnya menjadi lebih cepat"]
    else:
        siapa = ["The research team", "Our developers", "The teacher", "Local farmers", "New students", "A small business",
                 "The young doctor", "Coastal fishermen", "The author", "The principal", "The band", "City architects"]
        kerja = ["tested", "repaired", "studied", "compared", "measured", "designed", "recorded", "shared"]
        apa = ["an old printing press", "the power grid", "the irrigation system", "a school app", "the regional map",
               "a traditional recipe", "the annual report", "a bamboo bridge", "the coffee garden", "a digital library"]
        kapan = ["in the morning", "after the rain stopped", "late in the evening", "for two weeks", "at the end of the month",
                 "before the harvest", "since last year", "during the holiday"]
        hasil = ["and the results were good", "and many people found it helpful", "and the cost fell by almost half",
                 "and the main problem was finally found", "and every note was kept in order", "and the work became faster"]
    out = []
    for i in range(n):   # langkah relatif prima → kombinasi tidak berulang dalam n kalimat
        out.append(f"{siapa[i % len(siapa)]} {kerja[(i * 3) % len(kerja)]} {apa[(i * 7) % len(apa)]} "
                   f"{kapan[(i * 5) % len(kapan)]}, {hasil[(i * 11) % len(hasil)]}.")
    return " ".join(out)


def run(cmd: list[str], **kw) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        sys.exit(f"gagal: {' '.join(cmd[:3])} …\n{r.stderr[-2000:]}")
    return r.stdout


def wav_secs(p: Path) -> float:
    with wave.open(str(p)) as w:
        return w.getnframes() / w.getframerate()


def siapkan_klip() -> dict[str, tuple[Path, str, str]]:
    OUT.mkdir(parents=True, exist_ok=True)
    klip: dict[str, tuple[Path, str, str]] = {}
    for nama, (suara, bahasa, teks) in TEKS.items():
        wav = OUT / f"{nama}.wav"
        if not wav.exists():
            aiff = OUT / f"{nama}.aiff"
            run(["say", "-v", suara, "-o", str(aiff), teks])
            run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(wav)])
            aiff.unlink(missing_ok=True)
        klip[nama] = (wav, bahasa, teks)
    (OUT / "campur_5m.wav").unlink(missing_ok=True)   # klip berulang lama (dev1) tidak dipakai lagi
    for nama, suara, bahasa, kode, n in (("id_5m", "Damayanti", "Indonesian", "id", 60),
                                         ("en_5m", "Samantha", "English", "en", 60)):
        teks = kalimat_panjang(kode, n)
        wav = OUT / f"{nama}.wav"
        if not wav.exists():
            aiff = OUT / f"{nama}.aiff"
            run(["say", "-v", suara, "-o", str(aiff), teks])
            run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(wav)])
            aiff.unlink(missing_ok=True)
        klip[nama] = (wav, bahasa, teks)
    return klip


def norm(s: str) -> list[str]:
    return re.sub(r"[^\w\s]", " ", s.lower()).split()


def wer(ref: str, hyp: str) -> float:
    r, h = norm(ref), norm(hyp)
    if not r:
        return float("nan")
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return 100.0 * d[len(h)] / len(r)


MLX_KODE = r'''
import json, sys, time
from mlx_audio.stt import load
model_path, ronde, klip = sys.argv[1], int(sys.argv[2]), json.loads(sys.argv[3])
t0 = time.perf_counter(); model = load(model_path); t_load = time.perf_counter() - t0
hasil = {"load_s": t_load, "klip": {}}
for nama, (wav, bahasa) in klip.items():
    kw = {"language": bahasa} if bahasa else {}
    model.generate(wav, **kw)                      # pemanasan
    best, teks, ntok = 1e30, "", None
    for _ in range(ronde):
        t = time.perf_counter(); r = model.generate(wav, **kw); dt = time.perf_counter() - t
        if dt < best: best, teks, ntok = dt, r.text, getattr(r, "generation_tokens", None)
    hasil["klip"][nama] = {"s": best, "teks": teks, "tok": ntok}
print("JSON:" + json.dumps(hasil))
'''


def main() -> None:
    args = sys.argv[1:]
    py = str(HOME / "audio-env/bin/python")
    ronde = 3
    if "--audio-python" in args:
        i = args.index("--audio-python"); py = args[i + 1]; del args[i:i + 2]
    if "--ronde" in args:
        i = args.index("--ronde"); ronde = int(args[i + 1]); del args[i:i + 2]
    if not args:
        sys.exit(__doc__)
    model = str(Path(args[0]).expanduser())
    klip = siapkan_klip()
    print(f"model: {model}\nklip: {OUT}  |  ronde {ronde} (+1 pemanasan)\n▸ mlx-audio …", flush=True)
    out = run([py, "-c", MLX_KODE, model, str(ronde), json.dumps({k: [str(v[0]), v[1]] for k, v in klip.items()})])
    js = json.loads(out.split("JSON:", 1)[1])
    print(f"   muat model {js['load_s']:.1f} s\n")
    print(f"{'klip':10s} {'audio s':>8s} {'mlx-audio s':>12s} {'RTF':>7s} {'WER %':>7s} {'kata ref/hasil':>15s} {'token':>6s}  teks (awal)")
    for nama, (wav, _, ref) in klip.items():
        r = js["klip"][nama]; dur = wav_secs(wav)
        w = wer(ref, r["teks"]) if ref else float("nan")
        kata = f"{len(norm(ref))}/{len(norm(r['teks']))}"
        tok = "-" if r.get("tok") is None else str(r["tok"])
        print(f"{nama:10s} {dur:8.1f} {r['s']:12.2f} {dur / r['s']:6.1f}× {w:7.1f} {kata:>15s} {tok:>6s}  {r['teks'][:60]!r}")
    print("\nRTF = durasi audio / waktu transkripsi (lebih besar = lebih cepat). Sisi bihaba ditambahkan setelah engine siap.")


if __name__ == "__main__":
    main()
