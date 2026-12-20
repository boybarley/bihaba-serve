#!/usr/bin/env python3
"""Varian pembulatan LayerNorm mana yang persis sama dengan MLX (ln1 lapis 0 ViT Inkling). Ringan: tanpa model.

  ~/ink-env/bin/python scripts/uji_layernorm.py ~/models/Inkling-2-Mini-MLX-4bit

Masukan emb dan keluaran ln1 dari vision.npz / vision_l0.npz; bobot dan bias dibaca dari safetensors (header saja).
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np


def rbf(x) -> np.ndarray:
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)


def tensor_bf16(model: Path, name: str) -> np.ndarray:
    idx = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    f = model / idx[name]
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))
        a, b = h[name]["data_offsets"]
        fh.seek(8 + n + a)
        raw = np.frombuffer(fh.read(b - a), np.uint16)
    return (raw.astype(np.uint32) << 16).view(np.float32)


def main() -> int:
    model = Path(sys.argv[1]).expanduser()
    d = Path.home() / "bihaba-acuan" / "inkling" / model.name
    x = np.load(d / "vision.npz")["emb"].astype(np.float32)
    ref = np.load(d / "vision_l0.npz")["ln1"]
    w = tensor_bf16(model, "vision_tower.layers.0.layernorm_before.weight")
    b = tensor_bf16(model, "vision_tower.layers.0.layernorm_before.bias")
    eps = np.float32(1e-5)
    D = x.shape[1]

    def stats(kind):
        if kind == "2lintas":
            m = x.sum(-1, keepdims=True, dtype=np.float32) / np.float32(D)
            v = ((x - m) ** 2).sum(-1, keepdims=True, dtype=np.float32) / np.float32(D)
        elif kind == "1lintas":
            m = x.sum(-1, keepdims=True, dtype=np.float32) / np.float32(D)
            v = (x * x).sum(-1, keepdims=True, dtype=np.float32) / np.float32(D) - m * m
        else:   # float64 tepat
            m64 = x.astype(np.float64).mean(-1, keepdims=True)
            v64 = ((x - m64) ** 2).mean(-1, keepdims=True)
            m, v = m64.astype(np.float32), v64.astype(np.float32)
        return m, v

    hasil = []
    for st in ("2lintas", "1lintas", "f64"):
        m, v = stats(st)
        for nk in ("kali_rsqrt", "bagi_sqrt"):
            if nk == "kali_rsqrt":
                n = (x - m) * (np.float32(1) / np.sqrt(v + eps)).astype(np.float32)
            else:
                n = (x - m) / np.sqrt(v + eps)
            n = n.astype(np.float32)
            vars_ = {
                "A bf16(bf16(w*bf16(n))+b)": rbf(rbf(w * rbf(n)) + b),
                "D bf16(w*bf16(n)+b) fma": rbf((w.astype(np.float64) * rbf(n) + b).astype(np.float32)),
                "B bf16(n*w+b)": rbf(n * w + b),
                "E bf16(bf16(n)*w+b) f32": rbf(rbf(n) * w + b),
            }
            for nama, out in vars_.items():
                hasil.append((np.mean(out == ref), f"{st:8s} {nk:11s} {nama}", np.abs(out - ref).max()))
    for frac, nama, mx in sorted(hasil, reverse=True)[:8]:
        print(f"  {100 * frac:6.2f}% persis sama, selisih maks {mx:.3g}   {nama}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
