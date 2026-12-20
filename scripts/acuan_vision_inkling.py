#!/usr/bin/env python3
"""Acuan vision Inkling 2 Mini dari mlx-vlm, sebelum engine vision ditulis.

  ~/ink-env/bin/python scripts/acuan_vision_inkling.py ~/models/Inkling-2-Mini-MLX-4bit [--n 64] [--gambar G --nama X]

--gambar G --nama X: gambar lain; keluaran vision_X.json / vision_X.npz (gambar uji bawaan tidak dibuat ulang).

Gambar uji dibuat sendiri (deterministik, 300x220: ukuran yang tidak habis dibagi 40, jadi tepi berisi padding),
disimpan sebagai ~/bihaba-acuan/inkling/<model>/gambar_uji.png. Dicatat:
  vision.json  input_ids (dengan token gambar), grid, 64 token greedy, waktu ViT, prefill/decode mlx-vlm
  vision.npz   pixel_values [count, 40, 40, 3]; pos [4*count, 1024] (posisi setelah resize, urutan token);
               emb [N, 1024] (setelah pre_layernorm, N = 1 + 4*count); lapis0 [N, 1024]; akhir [N, 1024]
               (setelah 23 lapis); fitur [count, 2304] (keluaran proj_out = yang disisipkan ke model teks)
Lulus engine (ditetapkan sebelum engine ditulis): fitur kosinus >= 0.999 per token, dan greedy 64 token identik.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image, ImageDraw
from mlx_vlm import load, stream_generate
from mlx_vlm.models.interpolate import resize_bilinear_nhwc
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config

TEKS = "Describe this image in one sentence."


def buat_gambar(path: Path) -> None:
    img = Image.new("RGB", (300, 220), (245, 240, 230))
    d = ImageDraw.Draw(img)
    d.rectangle([20, 30, 130, 120], fill=(200, 40, 40))
    d.ellipse([150, 40, 270, 160], fill=(40, 80, 200))
    d.polygon([(60, 200), (110, 140), (160, 200)], fill=(40, 160, 70))
    d.line([(0, 215), (300, 175)], fill=(20, 20, 20), width=4)
    d.text((180, 180), "BIHABA", fill=(0, 0, 0))
    img.save(path)


def f32(a) -> np.ndarray:
    return np.array(a.astype(mx.float32))


def main() -> int:
    args = sys.argv[1:]
    model_dir = Path(args[0]).expanduser()
    n = int(args[args.index("--n") + 1]) if "--n" in args else 64
    keluar = Path.home() / "bihaba-acuan" / "inkling" / model_dir.name
    keluar.mkdir(parents=True, exist_ok=True)
    nama = args[args.index("--nama") + 1] if "--nama" in args else ""
    if "--gambar" in args:
        gambar = Path(args[args.index("--gambar") + 1]).expanduser()
    else:
        gambar = keluar / "gambar_uji.png"
        buat_gambar(gambar)
    akhiran = f"_{nama}" if nama else ""
    model, processor = load(str(model_dir))
    config = load_config(str(model_dir))
    fmt = apply_chat_template(processor, config, TEKS, num_images=1)
    inputs = processor(images=[Image.open(gambar)], text=[fmt])
    ids = np.array(inputs["input_ids"])[0].tolist()
    pv, grid = inputs["pixel_values"], inputs["image_grid_thw"]
    _, rows, cols = np.array(grid).tolist()[0]
    count = rows * cols
    print(f"▸ gambar {gambar.name}: grid {rows}x{cols} = {count} token gambar; prompt {len(ids)} token")

    # ViT selangkah demi selangkah dengan modul mlx-vlm sendiri (salinan VisionModel.__call__), lalu dicek sama
    vt = model.vision_tower
    cfg = vt.config
    merge, patch = cfg.adapter_merge_size, cfg.native_patch_size
    px = pv.astype(vt.pre_layernorm.weight.dtype)
    patches = px.reshape(count, merge, patch, merge, patch, cfg.num_channels).transpose(0, 1, 3, 2, 4, 5)
    x = vt.embeddings.patch_embedding(patches.reshape(count * merge**2, -1))
    pos = vt.embeddings.position_embedding.reshape(1, cfg.posemb_grid_size, cfg.posemb_grid_size, cfg.hidden_size)
    pos = resize_bilinear_nhwc(pos.astype(mx.float32), (rows * merge, cols * merge), align_corners=False)
    pos = pos.reshape(rows, merge, cols, merge, cfg.hidden_size).transpose(0, 2, 1, 3, 4).reshape(x.shape)
    x = x + pos.astype(x.dtype)
    cls = (vt.embeddings.class_embedding + vt.embeddings.cls_position_embedding).astype(x.dtype)
    x = vt.pre_layernorm(mx.concatenate([cls[None], x], axis=0))
    emb = x
    yy, xx = np.meshgrid(np.arange(rows * merge), np.arange(cols * merge), indexing="ij")
    positions = (np.stack([xx, yy], axis=-1).reshape(rows, merge, cols, merge, 2).transpose(0, 2, 1, 3, 4)
                 .reshape(-1, 2) + 1)
    positions = mx.array(np.concatenate([np.zeros((1, 2)), positions]), mx.float32)
    spatial_dim = cfg.hidden_size // cfg.num_attention_heads // 2
    inv = cfg.rope_theta ** (-mx.arange(0, spatial_dim, 2) / spatial_dim)
    angles = mx.repeat((positions[..., None] * inv).reshape(x.shape[0], -1), 2, axis=-1)
    cos, sin = mx.cos(angles), mx.sin(angles)
    lapis0 = None
    for i, layer in enumerate(vt.layers):
        x = layer(x, cos, sin)
        if i == 0:
            lapis0 = x
    akhir = x
    fitur = vt.proj_out(nn.gelu(vt.proj_in(x[1:].reshape(count, merge**2 * cfg.hidden_size))))
    mx.eval(emb, lapis0, akhir, fitur)
    t0 = time.perf_counter()
    asli = vt(pv, image_grid_thw=grid)
    mx.eval(asli)
    vit_ms = (time.perf_counter() - t0) * 1000
    beda = float(mx.abs(asli.astype(mx.float32) - fitur.astype(mx.float32)).max())
    print(f"▸ ViT {vit_ms:.0f} ms; salinan langkah vs VisionModel: selisih maks {beda:.3g}")

    toks, last = [], None
    for _ in range(2):   # yang dicatat run kedua (hangat)
        toks, last = [], None
        for r in stream_generate(model, processor, fmt, image=[str(gambar)], max_tokens=n, temperature=0.0):
            if r.token is not None:
                toks.append(int(r.token))
            last = r
    teks = processor.tokenizer.decode(toks)
    print(f"▸ {len(toks)} token; prefill {last.prompt_tps:.0f} tok/s, decode {last.generation_tps:.1f} tok/s")
    print(f"  {teks[:160]!r}")
    np.savez(keluar / f"vision{akhiran}.npz", pixel_values=f32(pv), pos=f32(pos), emb=f32(emb), lapis0=f32(lapis0),
             akhir=f32(akhir), fitur=f32(fitur))
    (keluar / f"vision{akhiran}.json").write_text(json.dumps({
        "gambar": str(gambar), "teks": TEKS, "input_ids": ids, "grid": [1, rows, cols],
        "image_token_id": int(model.config.image_token_id), "token": toks, "keluaran": teks,
        "vit_ms": round(vit_ms, 1), "prefill_tps": round(last.prompt_tps, 1),
        "decode_tps": round(last.generation_tps, 1)}, indent=1))
    print(f"▸ disimpan di {keluar}/vision{akhiran}.json dan vision{akhiran}.npz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
