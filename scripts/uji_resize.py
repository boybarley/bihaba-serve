#!/usr/bin/env python3
"""Resize tabel posisi ViT Inkling: rumus engine (main.mm vision_encode) vs mlx-vlm resize_bilinear_nhwc.

  ~/ink-env/bin/python scripts/uji_resize.py ~/models/Inkling-2-Mini-MLX-4bit

Ringan (tanpa model). Membandingkan nilai bf16 hasil resize untuk grid kecil (12x16, mengecil) dan besar
(48x64, membesar).
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_vlm.models.interpolate import resize_bilinear_nhwc


def rbf(x) -> np.ndarray:
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)


def tensor_bf16(model: Path, name: str) -> np.ndarray:
    idx = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    with open(model / idx[name], "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))
        a, b = h[name]["data_offsets"]
        fh.seek(8 + n + a)
        raw = np.frombuffer(fh.read(b - a), np.uint16)
    return (raw.astype(np.uint32) << 16).view(np.float32).reshape(h[name]["shape"])


def taps(n_in: int, n_out: int):
    scale = np.float32(n_in / n_out)
    src = (np.arange(n_out, dtype=np.float32) + np.float32(0.5)) * scale - np.float32(0.5)
    src = np.maximum(src, np.float32(0))
    base = np.floor(src)
    f = (src - base).astype(np.float32)
    i0 = np.minimum(base.astype(int), n_in - 1)
    i1 = np.minimum(base.astype(int) + 1, n_in - 1)
    return i0, i1, f


def main() -> int:
    model = Path(sys.argv[1]).expanduser()
    pe = tensor_bf16(model, "vision_tower.embeddings.position_embedding")   # [1024, D]
    G = int(round(pe.shape[0] ** 0.5))
    P = pe.reshape(G, G, -1)
    for H2, W2 in ((12, 16), (48, 64)):
        ref = np.array(resize_bilinear_nhwc(mx.array(P[None]), (H2, W2), align_corners=False)[0])
        y0, y1, fy = taps(G, H2)
        x0, x1, fx = taps(G, W2)
        fxb = fx[None, :, None]
        top = (np.float32(1) - fxb) * P[y0][:, x0] + fxb * P[y0][:, x1]
        bot = (np.float32(1) - fxb) * P[y1][:, x0] + fxb * P[y1][:, x1]
        fyb = fy[:, None, None]
        eng = ((np.float32(1) - fyb) * top + fyb * bot).astype(np.float32)
        a, b = rbf(eng), rbf(ref)
        print(f"▸ {G}x{G} -> {H2}x{W2}: bf16 persis sama {100 * np.mean(a == b):.2f}%, selisih maks f32 "
              f"{np.abs(eng - ref).max():.3g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
