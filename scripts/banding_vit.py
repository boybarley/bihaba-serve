#!/usr/bin/env python3
"""ViT Inkling: engine bihaba-inkling vs mlx-vlm pada satu gambar (kecepatan hangat dan ketepatan fitur).

  ~/ink-env/bin/python scripts/banding_vit.py ~/models/Inkling-2-Mini-MLX-4bit [GAMBAR]

Tanpa GAMBAR dibuat gambar uji besar 1280x960 (768 token gambar, N = 3073 baris ViT). mlx-vlm: median 3 jalan
hangat. Engine: --hanya-vision --panas (jalan kedua). Ketepatan: fitur kosinus minimum per token (ambang 0.999).
"""
from __future__ import annotations

import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image, ImageDraw
from mlx_vlm import load

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    model_dir = Path(sys.argv[1]).expanduser()
    if len(sys.argv) > 2:
        gambar = Path(sys.argv[2]).expanduser()
    else:
        gambar = Path.home() / "bihaba-acuan" / "inkling" / model_dir.name / "gambar_besar.png"
        rng = np.random.default_rng(7)
        img = Image.new("RGB", (1280, 960), (230, 235, 240))
        d = ImageDraw.Draw(img)
        for _ in range(60):
            x, y = int(rng.integers(0, 1200)), int(rng.integers(0, 900))
            w, h = int(rng.integers(20, 200)), int(rng.integers(20, 200))
            col = tuple(int(c) for c in rng.integers(0, 255, 3))
            (d.ellipse if rng.random() < 0.5 else d.rectangle)([x, y, x + w, y + h], fill=col)
        img.save(gambar)
    model, processor = load(str(model_dir))
    inp = processor.image_processor([Image.open(gambar)])
    pv, grid = inp["pixel_values"], inp["image_grid_thw"]
    _, rows, cols = np.array(grid).tolist()[0]
    vt = model.vision_tower
    t = []
    for _ in range(4):
        t0 = time.perf_counter()
        f = vt(pv, image_grid_thw=grid)
        mx.eval(f)
        t.append((time.perf_counter() - t0) * 1000)
    ref = np.array(f.astype(mx.float32))
    mlx_ms = statistics.median(t[1:])
    dump = Path("/tmp/inkling_vit_banding.bin")
    r = subprocess.run([str(REPO / "build" / "bihaba-inkling"), str(model_dir), "--gambar", str(gambar),
                        "--hanya-vision", "--panas", "--dump-vision", str(dump)], capture_output=True, text=True,
                       env={"BIHABA_SHADER_DIR": str(REPO / "build"), "PATH": "/usr/bin:/bin",
                            "BIHABA_INK_LAMA": os.environ.get("BIHABA_INK_LAMA", "")})
    lines = re.findall(r"▸ ViT:.*", r.stderr)
    if r.returncode != 0 or not lines:
        print(r.stderr)
        return 1
    print(f"▸ gambar {gambar.name}: grid {rows}x{cols} = {rows * cols} token gambar")
    print(f"  mlx-vlm  ViT {mlx_ms:.0f} ms (median hangat)")
    print(f"  engine   {lines[-1][2:]}")
    count, D = ref.shape
    raw = np.fromfile(dump, np.float32)
    e = raw[raw.size - count * D:].reshape(count, D).astype(np.float64)
    c = (e * ref).sum(-1) / (np.linalg.norm(e, axis=-1) * np.linalg.norm(ref, axis=-1) + 1e-30)
    print(f"▸ fitur: kos min {c.min():.6f} (token {int(c.argmin())}), rata-rata {c.mean():.6f}"
          f" -> {'lulus' if c.min() >= 0.999 else 'DI BAWAH 0.999'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
