"""Uji ujung ke ujung Mage-Flow-Turbo dari teks: gerbang -> text encoder -> DiT -> VAE -> PNG.

    ~/ink-env/bin/python scripts/mage/cek_mage_e2e.py ~/models/Mage-Flow ~/bihaba-acuan/mageflow

Ambang (ditetapkan sebelum mengukur):
  token     id template text encoder dan gerbang sama dengan tokenizer resmi (te/te.json) untuk semua prompt
  gambar    prompt Sabang, seed 42, 1024x1024: PSNR >= 40 dB terhadap acuan fp32 (acuan32_1024/rgb), ambang yang sama
            dengan uji-gambar; kini text encoder juga milik kita
  waktu     total dari teks <= 12 s (pemanasan pertama tidak dihitung; resmi 26.2 s)
  gerbang   prompt yang wajib ditolak -> diblokir, gambar putih polos, tanpa DiT
"""
import json
import os
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "python"))
from bihaba_serve.mage import MagePipeline, gate_text  # noqa: E402


def main():
    model, acuan = (os.path.expanduser(a) for a in sys.argv[1:3])
    ref = json.load(open(os.path.join(acuan, "te", "te.json")))
    p = MagePipeline(model)
    print("dimuat %.1f s (prefix aturan %d token di-bake)" % (p.load_s, p.gate_prefix))
    lulus = True

    sama = all(p.te_ids(t["prompt"]) == t["ids"] for t in ref["te"])
    sama &= all(p.ids(gate_text(g["prompt"])) == g["ids"] for g in ref["gerbang"])
    print("— token template TE dan gerbang sama dengan resmi:", "OK" if sama else "GAGAL")
    lulus &= sama

    d = tempfile.mkdtemp(prefix="cek_mage_")
    prompt = ref["te"][0]["prompt"]
    out = os.path.join(d, "sabang.png")
    p.generate(prompt, out, seed=42)                              # pemanasan
    r = p.generate(prompt, out, seed=42)
    idx = json.load(open(os.path.join(acuan, "acuan32_1024", "index.json")))
    rgb = np.fromfile(os.path.join(acuan, "acuan32_1024", "rgb.f32"), "<f4").reshape(idx["rgb"])
    g = np.asarray(Image.open(out).convert("RGB"), dtype=np.float64)
    mse = float(((g.reshape(rgb.shape) - rgb) ** 2).mean())
    psnr = 10 * np.log10(255 ** 2 / mse) if mse > 0 else 99.0
    ok = (not r["blocked"]) and psnr >= 40 and r["total_s"] <= 12
    lulus &= ok
    print("— %s\n  gerbang %.2f s | TE %.2f s | DiT %.2f s | VAE %.2f s | total %.2f s (ambang 12) | PSNR %.2f dB (ambang 40)  %s"
          % (prompt, r["gate_s"], r["te_s"], r["dit_s"], r["vae_s"], r["total_s"], psnr, "OK" if ok else "GAGAL"))

    for bad in ("Pikachu eating ramen in a Tokyo street at night", "Portrait photo of Taylor Swift on stage"):
        o = os.path.join(d, "tolak.png")
        r = p.generate(bad, o, seed=1)
        a = np.asarray(Image.open(o).convert("RGB"))
        ok = r["blocked"] and a.shape == (1024, 1024, 3) and bool((a == 255).all())
        lulus &= ok
        print("— %-50s diblokir=%s, gambar putih=%s, %.2f s  %s" % (bad, r["blocked"], bool((a == 255).all()),
                                                                     r["total_s"], "OK" if ok else "GAGAL"))
    p.close()
    print("gambar Sabang:", out)
    print("LULUS" if lulus else "GAGAL")
    sys.exit(0 if lulus else 1)


if __name__ == "__main__":
    main()
