#!/usr/bin/env python3
"""Bagian dalam lapis 0 ViT Inkling dari mlx-vlm, langkah demi langkah, untuk melacak engine vision.

  ~/ink-env/bin/python scripts/acuan_vision_dalam.py ~/models/Inkling-2-Mini-MLX-4bit

Butuh vision.json/vision.npz dari acuan_vision_inkling.py (masukan lapis 0 = emb). Menyimpan vision_l0.npz:
ln1, q, k, v (sebelum RoPE), qr, kr (setelah RoPE), att (keluaran attention sebelum out_proj), o, x1, ln2, f1
(fc1), g (gelu), f2 (fc2), x2. Juga menguji varian pembulatan LayerNorm dan GELU mana yang persis sama dengan MLX.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_vlm import load
from mlx_vlm.models.inkling2.vision import rotate_pairs


def rbf(x: np.ndarray) -> np.ndarray:
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)


def f32(a) -> np.ndarray:
    return np.array(a.astype(mx.float32))


def sama(a: np.ndarray, b: np.ndarray) -> str:
    return f"{100 * np.mean(a == b):.2f}% persis sama, selisih maks {np.abs(a - b).max():.3g}"


def main() -> int:
    model_dir = Path(sys.argv[1]).expanduser()
    d = Path.home() / "bihaba-acuan" / "inkling" / model_dir.name
    j = json.loads((d / "vision.json").read_text())
    z = np.load(d / "vision.npz")
    _, rows, cols = j["grid"]
    model, _ = load(str(model_dir))
    vt = model.vision_tower
    cfg = vt.config
    L, A = vt.layers[0], vt.layers[0].self_attn
    x = mx.array(z["emb"]).astype(mx.bfloat16)
    merge = cfg.adapter_merge_size
    yy, xx = np.meshgrid(np.arange(rows * merge), np.arange(cols * merge), indexing="ij")
    positions = (np.stack([xx, yy], axis=-1).reshape(rows, merge, cols, merge, 2).transpose(0, 2, 1, 3, 4)
                 .reshape(-1, 2) + 1)
    positions = mx.array(np.concatenate([np.zeros((1, 2)), positions]), mx.float32)
    sd = cfg.hidden_size // cfg.num_attention_heads // 2
    inv = cfg.rope_theta ** (-mx.arange(0, sd, 2) / sd)
    angles = mx.repeat((positions[..., None] * inv).reshape(x.shape[0], -1), 2, axis=-1)
    cos, sin = mx.cos(angles), mx.sin(angles)
    N = x.shape[0]
    H, hd = A.n_heads, A.head_dim

    ln1 = L.layernorm_before(x)
    q, k, v = [p(ln1) for p in (A.q_proj, A.k_proj, A.v_proj)]

    def rope(a):
        a4 = a.reshape(1, N, H, hd)
        af = a4.astype(mx.float32)
        return (af * cos[None, :, None] + rotate_pairs(af) * sin[None, :, None]).astype(a.dtype)

    qr, kr = rope(q), rope(k)
    qt, kt, vt4 = (t.reshape(1, N, H, hd).transpose(0, 2, 1, 3) for t in (qr, kr, v))
    att = mx.fast.scaled_dot_product_attention(qt, kt, vt4, scale=hd ** -0.5).transpose(0, 2, 1, 3).reshape(N, -1)
    o = A.out_proj(att)
    x1 = x + L.lambda_1 * o
    ln2 = L.layernorm_after(x1)
    f1 = L.mlp.fc1(ln2)
    g = nn.gelu(f1)
    f2 = L.mlp.fc2(g)
    x2 = x1 + L.lambda_2 * f2
    ref_l0 = L(x, cos, sin)
    mx.eval(ln1, q, k, v, qr, kr, att, o, x1, ln2, f1, g, f2, x2, ref_l0)
    print(f"▸ langkah manual vs VisionEncoderLayer: selisih maks {float(mx.abs(x2 - ref_l0).max()):.3g}; "
          f"vs acuan lapis0: {np.abs(f32(x2) - z['lapis0']).max():.3g}")

    # LayerNorm: varian pembulatan
    xf, w, b = f32(x), f32(L.layernorm_before.weight), f32(L.layernorm_before.bias)
    mean = xf.mean(-1, keepdims=True, dtype=np.float32)
    var = ((xf - mean) ** 2).mean(-1, keepdims=True, dtype=np.float32)
    nrm = (xf - mean) / np.sqrt(var + np.float32(cfg.layer_norm_eps))
    print("▸ LayerNorm (ln1 MLX):")
    print(f"  A  bf16(bf16(w * bf16(n)) + b)   {sama(rbf(rbf(w * rbf(nrm)) + b), f32(ln1))}")
    print(f"  B  bf16(n * w + b) float32       {sama(rbf(nrm * w + b), f32(ln1))}")
    print(f"  C  bf16(bf16(n * w) + b)         {sama(rbf(rbf(nrm * w) + b), f32(ln1))}")
    # GELU: varian pembulatan
    a = f32(f1)
    erf = np.vectorize(math.erf, otypes=[np.float64])
    t = rbf(a / np.float32(1.4140625))
    per_op = rbf(rbf(a * rbf(1 + rbf(erf(t).astype(np.float32)))) * np.float32(0.5))
    full = rbf((a.astype(np.float64) * (1 + erf(a.astype(np.float64) / math.sqrt(2))) / 2).astype(np.float32))
    t2 = rbf(a / np.float32(math.sqrt(2)))
    per_op2 = rbf(rbf(a * rbf(1 + rbf(erf(t2).astype(np.float32)))) * np.float32(0.5))
    print("▸ GELU (MLX nn.gelu):")
    print(f"  per-op, sqrt2 = bf16 1.4140625   {sama(per_op, f32(g))}")
    print(f"  per-op, sqrt2 float32            {sama(per_op2, f32(g))}")
    print(f"  float32 penuh, sekali bulat      {sama(full, f32(g))}")
    np.savez(d / "vision_l0.npz", ln1=f32(ln1), q=f32(q), k=f32(k), v=f32(v), qr=f32(qr).reshape(N, -1),
             kr=f32(kr).reshape(N, -1), att=f32(att), o=f32(o), x1=f32(x1), ln2=f32(ln2), f1=f32(f1), g=f32(g),
             f2=f32(f2), x2=f32(x2))
    print(f"▸ disimpan di {d / 'vision_l0.npz'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
