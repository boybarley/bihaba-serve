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
    # tahap-tahap ViT (salinan VisionModel.__call__) untuk melacak di mana penyimpangan dimulai
    cfg = vt.config
    merge, patch = cfg.adapter_merge_size, cfg.native_patch_size
    px = pv.astype(vt.pre_layernorm.weight.dtype)
    M = rows * cols * merge * merge
    x = vt.embeddings.patch_embedding(px.reshape(rows * cols, merge, patch, merge, patch, 3)
                                      .transpose(0, 1, 3, 2, 4, 5).reshape(M, -1))
    pos = vt.embeddings.position_embedding.reshape(1, cfg.posemb_grid_size, cfg.posemb_grid_size, cfg.hidden_size)
    from mlx_vlm.models.interpolate import resize_bilinear_nhwc
    pos = resize_bilinear_nhwc(pos.astype(mx.float32), (rows * merge, cols * merge), align_corners=False)
    pos = pos.reshape(rows, merge, cols, merge, cfg.hidden_size).transpose(0, 2, 1, 3, 4).reshape(x.shape)
    x = x + pos.astype(x.dtype)
    cls = (vt.embeddings.class_embedding + vt.embeddings.cls_position_embedding).astype(x.dtype)
    x = vt.pre_layernorm(mx.concatenate([cls[None], x], axis=0))
    yy, xx = np.meshgrid(np.arange(rows * merge), np.arange(cols * merge), indexing="ij")
    positions = (np.stack([xx, yy], axis=-1).reshape(rows, merge, cols, merge, 2).transpose(0, 2, 1, 3, 4)
                 .reshape(-1, 2) + 1)
    positions_np = np.concatenate([np.zeros((1, 2)), positions])
    positions = mx.array(positions_np, mx.float32)
    sd = cfg.hidden_size // cfg.num_attention_heads // 2
    inv = cfg.rope_theta ** (-mx.arange(0, sd, 2) / sd)
    angles = mx.repeat((positions[..., None] * inv).reshape(x.shape[0], -1), 2, axis=-1)
    cos, sin = mx.cos(angles), mx.sin(angles)
    ang64 = np.array(angles.astype(mx.float32)).astype(np.float64)
    print(f"▸ RoPE: sudut maks {ang64.max():.1f} rad; mx.cos vs cos float64 selisih maks "
          f"{np.abs(np.array(cos) - np.cos(ang64)).max():.3g}, mx.sin {np.abs(np.array(sin) - np.sin(ang64)).max():.3g}")
    emb = x
    l0 = None
    for i, layer in enumerate(vt.layers):
        x = layer(x, cos, sin)
        if i == 0:
            l0 = x
    mx.eval(emb, l0, x)
    N = emb.shape[0]
    o = 0
    for nama, r_ in (("emb", emb), ("lapis0", l0), ("akhir", x)):
        rr = np.array(r_.astype(mx.float32)).astype(np.float64)
        ee = raw[o:o + N * cfg.hidden_size].reshape(N, -1).astype(np.float64)
        o += N * cfg.hidden_size
        cc = (ee * rr).sum(-1) / (np.linalg.norm(ee, axis=-1) * np.linalg.norm(rr, axis=-1) + 1e-30)
        w = np.argsort(cc)[:3]
        print(f"  {nama:6s} kos min {cc.min():.6f}, rata-rata {cc.mean():.6f}; terburuk baris {w.tolist()} "
              f"(posisi x,y {[positions_np[i].astype(int).tolist() for i in w]})")
    # derau mlx sendiri: attention yang sama secara matematis (float32 manual) di tempat mx.fast sdpa
    import mlx_vlm.models.inkling2.vision as V

    asli_sdpa = mx.fast.scaled_dot_product_attention

    def sdpa_manual(q, k, v, scale=1.0, mask=None):
        s_ = (q.astype(mx.float32) * scale) @ k.astype(mx.float32).swapaxes(-1, -2)
        return (mx.softmax(s_, axis=-1) @ v.astype(mx.float32)).astype(q.dtype)

    V.mx.fast.scaled_dot_product_attention = sdpa_manual
    try:
        f2 = vt(pv, image_grid_thw=grid)
        mx.eval(f2)
    finally:
        V.mx.fast.scaled_dot_product_attention = asli_sdpa
    m2 = np.array(f2.astype(mx.float32)).astype(np.float64)
    c2 = (m2 * ref).sum(-1) / (np.linalg.norm(m2, axis=-1) * np.linalg.norm(ref, axis=-1) + 1e-30)
    print(f"▸ derau mlx sendiri (sdpa cepat vs attention float32 manual): fitur kos min {c2.min():.6f} "
          f"(token {int(c2.argmin())}), rata-rata {c2.mean():.6f}")
    print(f"  engine vs mlx:                                           fitur kos min {c.min():.6f}, rata-rata {c.mean():.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
