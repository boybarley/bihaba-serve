#!/usr/bin/env python3
"""Cek pemahaman format NVFP4 MLX sebelum kernel Metal ditulis: dekuantisasi numpy vs mx.dequantize.

  ~/ink-env/bin/python scripts/cek_nvfp4.py ~/models/Inkling-2-Mini-MLX-4bit

Format yang diuji (expert Inkling 2 Mini lapis 0-19, mode "nvfp4", grup 16):
  weight U32 [E, N, K/8]   8 nilai FP4 E2M1 per uint32, nilai ke-j di bit 4j..4j+3 (j = 0 paling rendah)
  scales U8  [E, N, K/16]  satu skala FP8 E4M3 (bias eksponen 7) per 16 nilai
  weight_scale_2 F32 [E]   skala global per expert, dikalikan (mlx-vlm ScaledQuantizedSwitchLinear)
  E2M1: bit 3 tanda, bit 2-1 eksponen, bit 0 mantisa -> {0, 0.5, 1, 1.5, 2, 3, 4, 6}
Lulus bila dekuantisasi numpy sama bit demi bit (f32) dengan mx.dequantize untuk beberapa expert dan baris,
lalu satu matvec numpy (f64) cocok dengan mx.gather_qmm + skala global (selisih relatif kecil).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], np.float32)


def e4m3(b: np.ndarray) -> np.ndarray:
    b = b.astype(np.int32)
    s = np.where(b & 0x80, -1.0, 1.0)
    e = (b >> 3) & 0xF
    m = b & 0x7
    norm = (1.0 + m / 8.0) * np.exp2(e - 7.0)
    sub = (m / 8.0) * np.exp2(-6.0)
    v = np.where(e == 0, sub, norm)
    v = np.where((e == 15) & (m == 7), np.nan, v)
    return (s * v).astype(np.float32)


def dequant(w: np.ndarray, sc: np.ndarray) -> np.ndarray:
    """w uint32 [N, K/8], sc uint8 [N, K/16] -> f32 [N, K] (tanpa skala global)."""
    n = w.shape[0]
    nib = np.stack([(w >> (4 * j)) & 0xF for j in range(8)], axis=-1).reshape(n, -1)
    val = E2M1[nib & 7] * np.where(nib & 8, -1.0, 1.0).astype(np.float32)
    return (val.reshape(n, -1, 16) * e4m3(sc)[..., None]).reshape(n, -1).astype(np.float32)


def main() -> int:
    d = Path(sys.argv[1]).expanduser()
    idx = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
    pfx = "language_model.model.layers.0.mlp.switch_mlp.gate_proj"
    berkas = mx.load(str(d / idx[pfx + ".weight"]))
    W, S, G = berkas[pfx + ".weight"], berkas[pfx + ".scales"], berkas[pfx + ".weight_scale_2"]
    print(f"▸ {pfx}: weight {W.dtype} {W.shape}, scales {S.dtype} {S.shape}, weight_scale_2 {G.dtype} {G.shape}")
    ok = True
    for e in (0, 37, 127):
        ref = mx.dequantize(W[e], S[e], None, group_size=16, bits=4, mode="nvfp4").astype(mx.float32)
        mine = dequant(np.array(W[e]), np.array(S[e]))
        a = np.array(ref)
        same = np.array_equal(a.view(np.uint32), mine.view(np.uint32))
        print(f"  expert {e:3d}: dekuantisasi {'IDENTIK' if same else 'BEDA'} "
              f"(maks |selisih| {np.max(np.abs(a - mine)):.3g}); skala global {float(G[e]):.6g}")
        ok &= same
    x = mx.random.normal((1, 1, W.shape[-1] * 8), key=mx.random.key(0)).astype(mx.bfloat16)
    e = 37
    factor = mx.array([2688.0 * float(G[i]) for i in range(W.shape[0])], mx.float32)
    out = mx.gather_qmm(x, W, S, rhs_indices=mx.array([[e]]), transpose=True, group_size=16, bits=4,
                        mode="nvfp4", global_scale=factor)
    ref = np.array(out.astype(mx.float32)).reshape(-1)
    mine = dequant(np.array(W[e]), np.array(S[e])).astype(np.float64) @ np.array(x.astype(mx.float32)).reshape(-1)
    mine *= float(G[e])
    rel = np.max(np.abs(ref - mine)) / (np.max(np.abs(mine)) + 1e-30)
    print(f"  matvec expert {e} vs gather_qmm (+ skala global): selisih relatif maks {rel:.2e}")
    ok &= rel < 1e-2
    print("LULUS — format NVFP4 dipahami" if ok else "GAGAL — format NVFP4 berbeda dari dugaan")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
