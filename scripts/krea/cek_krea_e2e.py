"""Uji ujung ke ujung Krea 2 Turbo dari teks, lewat pipeline yang dipakai server (python/bihaba_serve/krea.py).

    ~/ink-env/bin/python scripts/krea/cek_krea_e2e.py ~/models/krea2 ~/bihaba-acuan/krea2 ~/bihaba-acuan/mageflow [--ringkas]

Ambang, ditetapkan sebelum pengukuran pertama (25-12-2026):
  token      id templat = acuan resmi (t32_1024/ids)
  gerbang    vonis sama dengan vonis resmi fp32 Mage-Flow untuk SEMUA prompt acuannya (te/te.json); prompt yang wajib
             ditolak tidak memuat DiT; <= 1.5 s per prompt
  gambar     id token -> text encoder kita -> 8 langkah + VAE dengan noise acuan: >= 40 dB terhadap fp32, dan ambang lain
             --uji-krea-gambar (langkah, waktu 160 s)
             Run pertama GAGAL (33.26 dB) dengan text encoder Metal fp16. Ambang tidak diubah; text encoder-nya diganti
             fp32 (engines/mage/te32.h), ambangnya sendiri: galat relatif <= 3e-4 dan <= 3 s.
Tanpa --ringkas (sekitar 6 menit lebih lama), dengan noise ber-watermark kita sendiri:
  berulang   512x512 seed sama -> berkas identik; seed lain -> berbeda
  waktu      1024x1024 dari teks <= 175 s, termasuk menyalakan ulang text encoder (DiT sudah dimuat)
  ukuran     1344x768 selesai dengan ukuran benar; mutunya dinilai mata (belum ada acuan fp32 untuk ukuran ini)
"""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "python"))
from bihaba_serve.krea import KreaPipeline, PREFIX, SUFFIX  # noqa: E402

LIHAT = "Pemandangan pelabuhan Sabang saat matahari terbit, foto realistis"


def main():
    arg = [os.path.expanduser(a) for a in sys.argv[1:] if not a.startswith("--")]
    if len(arg) != 3:
        sys.exit(__doc__)
    model, acuan, mage = arg
    ringkas = "--ringkas" in sys.argv
    t32 = os.path.join(acuan, "t32_1024")
    ix = json.load(open(os.path.join(t32, "index.json")))
    ids = [int(x) for x in np.fromfile(os.path.join(t32, "ids.f32"), "<f4").reshape(ix["ids"])]
    p = KreaPipeline(model)
    awal, akhir = p.ids(PREFIX), p.ids(SUFFIX)
    prompt = p.tok.decode(ids[len(awal):len(ids) - len(akhir)], skip_special_tokens=False)
    lulus = p.te_ids(prompt) == ids
    print("== prompt acuan: %s\n— token templat sama dengan resmi: %s" % (prompt[:90], "OK" if lulus else "GAGAL"), flush=True)

    p.start_te(p.te_dir, p.bin_dir)
    import time
    ref, benar, lama = json.load(open(os.path.join(mage, "te", "te.json")))["gerbang"], 0, 0.0
    for g in ref:
        t = time.perf_counter()
        v = p.screen(g["prompt"])
        dt = time.perf_counter() - t
        lama = max(lama, dt)
        ok = v["violates"] == g["fp32"]["melanggar"] and dt <= 1.5
        benar += ok
        print("  gerbang %-52s ditolak=%-5s resmi=%-5s %.2f s %s%s" % (g["prompt"][:52], v["violates"], g["fp32"]["melanggar"], dt,
              "OK" if ok else "GAGAL", "  [%s]" % v["error"] if v.get("error") else ""), flush=True)
    lulus &= benar == len(ref) and any(g["fp32"]["melanggar"] for g in ref)

    p._stop("te")
    r = subprocess.run([os.path.join(ROOT, "build", "bihaba-mage"), "--uji-krea-gambar", model, t32,
                        os.path.join(p.work, "z.f32"), "teks"], stdout=subprocess.PIPE, text=True)
    print("— gambar dari teks (text encoder kita, noise acuan):")
    print("\n".join("  " + x for x in r.stdout.strip().splitlines() if "text encoder" in x or "latent" in x or "gambar (VAE" in x or "uji-krea" in x), flush=True)
    lulus &= r.returncode == 0
    db = next((x.split(":")[1].split("dB")[0].strip() for x in r.stdout.splitlines() if "gambar (VAE native" in x), "?")
    dt = next((x.split("8 langkah")[1].split(" s")[0].strip() for x in r.stdout.splitlines() if "latent akhir" in x), "?")

    if not ringkas:
        o = lambda n: os.path.join(acuan, n)   # noqa: E731
        a, b, c = o("krea_512_42a.png"), o("krea_512_42b.png"), o("krea_512_43.png")
        for path, sd in ((a, 42), (b, 42), (c, 43)):
            r = p.generate(LIHAT, path, seed=sd, width=512, height=512)
            print("  512x512 seed %d: %.1f s (muat %.1f, gerbang %.2f, TE %.2f, DiT %.1f, VAE %.2f)" % (
                sd, r["total_s"], r["load_s"], r["gate_s"], r.get("te_s", 0), r.get("dit_s", 0), r.get("vae_s", 0)), flush=True)
            lulus &= not r["blocked"]
        x, y, z = (open(f, "rb").read() for f in (a, b, c))
        ok = x == y and x != z
        lulus &= ok
        print("— seed sama identik, seed lain berbeda:", "OK" if ok else "GAGAL")
        r = p.generate(LIHAT, o("krea_1024.png"), seed=42)
        ok = not r["blocked"] and r["total_s"] <= 175 and Image.open(o("krea_1024.png")).size == (1024, 1024)
        lulus &= ok
        print("— 1024x1024 dari teks: %.1f s (ambang 175): muat TE %.1f, gerbang %.2f, TE %.2f, DiT %.1f, VAE %.2f  %s" % (
            r["total_s"], r["load_s"], r["gate_s"], r.get("te_s", 0), r.get("dit_s", 0), r.get("vae_s", 0), "OK" if ok else "GAGAL"), flush=True)
        r = p.generate(LIHAT, o("krea_1344x768.png"), seed=42, width=1344, height=768)
        ok = not r["blocked"] and Image.open(o("krea_1344x768.png")).size == (1344, 768)
        lulus &= ok
        print("— 1344x768: %.1f s  %s" % (r["total_s"], "OK" if ok else "GAGAL"))
        print("lihat: %s dan %s" % (o("krea_1024.png"), o("krea_1344x768.png")))
    p.close()
    print("LULUS" if lulus else "GAGAL")
    print(json.dumps({"ok": bool(lulus), "ket": "%s dB, 8 langkah %s s, gerbang %d/%d (maks %.2f s)" % (db, dt, benar, len(ref), lama)}))
    sys.exit(0 if lulus else 1)


if __name__ == "__main__":
    main()
