"""Krea 2 Turbo 8 langkah di bihaba-mage, lalu latentnya didekode VAE resmi (fp32) dan dibandingkan dengan kebenaran.

    ~/mage-env/bin/python scripts/krea/cek_krea_gambar.py ~/models/krea2 ~/bihaba-acuan/krea2

Ambang (ditetapkan sebelum mengukur): uji engine LULUS, dan gambar >= 40 dB terhadap kebenaran fp32 (t32_1024/rgb8;
pipeline bf16 resmi 23.95 dB). VAE masih PyTorch di sini; VAE native menyusul.
"""
import json
import os
import subprocess
import sys

import numpy as np
import torch
from diffusers import AutoencoderKLQwenImage
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    model, acuan = (os.path.expanduser(a) for a in sys.argv[1:3])
    t32, zf = os.path.join(acuan, "t32_1024"), os.path.join(acuan, "bihaba_z.f32")
    r = subprocess.run([os.path.join(ROOT, "build", "bihaba-mage"), "--uji-krea-gambar", model, t32, zf])
    if r.returncode not in (0, 1) or not os.path.exists(zf):
        sys.exit("engine berhenti (kode %d)" % r.returncode)
    ix = json.load(open(os.path.join(t32, "index.json")))
    ref = np.fromfile(os.path.join(t32, "rgb8.f32"), "<f4").reshape(ix["rgb8"])
    torch.set_grad_enabled(False)
    ae = AutoencoderKLQwenImage.from_pretrained(os.path.join(model, "vae")).to("mps").float().eval()
    z = torch.from_numpy(np.fromfile(zf, "<f4").reshape(1, 16, 1, 128, 128)).to("mps")
    mean = torch.tensor(ae.config.latents_mean, device="mps").view(1, -1, 1, 1, 1)
    std = torch.tensor(ae.config.latents_std, device="mps").view(1, -1, 1, 1, 1)
    img = ae.decode(z * std + mean).sample[0, :, 0]
    rgb = ((img.clamp(-1, 1) * 0.5 + 0.5) * 255.0).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
    out = os.path.join(acuan, "krea2_bihaba_1024.png")
    Image.fromarray(rgb).save(out)
    mse = float(((rgb.astype(np.float64) - ref) ** 2).mean())
    db = 10 * np.log10(255 ** 2 / mse) if mse > 0 else 99.0
    ok = r.returncode == 0 and db >= 40
    print("gambar: %.2f dB terhadap fp32 (ambang 40; bf16 resmi 23.95) -> %s" % (db, out))
    print("LULUS" if ok else "GAGAL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
