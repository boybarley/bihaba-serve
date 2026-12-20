#!/usr/bin/env python3
"""Varian pembulatan matmul terkuantisasi dan attention mana yang persis sama dengan MLX (lapis 0 ViT Inkling).

  ~/ink-env/bin/python scripts/uji_vision_ops.py ~/models/Inkling-2-Mini-MLX-4bit

Ringan: tanpa model. Masukan/keluaran dari vision_l0.npz (acuan_vision_dalam.py), bobot dari safetensors.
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


class Bobot:
    def __init__(self, model: Path):
        self.model = model
        self.idx = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]

    def raw(self, name):
        f = self.model / self.idx[name]
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
            a, b = h[name]["data_offsets"]
            fh.seek(8 + n + a)
            return np.frombuffer(fh.read(b - a), np.uint8), h[name]["shape"], h[name]["dtype"]

    def bf16(self, name):
        r, shape, _ = self.raw(name)
        return (r.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)

    def q8(self, name):   # affine 8-bit gs64 -> (q uint8 [N, K], scales [N, K/64], biases [N, K/64])
        r, shape, _ = self.raw(name + ".weight")
        q = r.reshape(shape[0], shape[1] * 4)
        return q, self.bf16(name + ".scales"), self.bf16(name + ".biases")


def lapor(nama, out, ref):
    print(f"  {100 * np.mean(out == ref):6.2f}% persis sama, selisih maks {np.abs(out - ref).max():.3g}   {nama}")


def main() -> int:
    model = Path(sys.argv[1]).expanduser()
    d = Path.home() / "bihaba-acuan" / "inkling" / model.name
    z = np.load(d / "vision_l0.npz")
    B = Bobot(model)
    p = "vision_tower.layers.0."
    for proj, inp, ref in (("self_attn.q_proj", "ln1", "q"), ("mlp.fc1", "ln2", "f1")):
        q, s, b = B.q8(p + proj)
        bias = B.bf16(p + proj + ".bias")
        g = np.repeat(np.arange(q.shape[1] // 64), 64)
        w = s[:, g] * q.astype(np.float32) + b[:, g]          # float32 dequant
        x = z[inp].astype(np.float64)
        print(f"▸ {proj} ({inp} -> {ref}):")
        for wn, W in (("bobot float32", w), ("bobot bf16 (dibulatkan)", rbf(w))):
            acc = (x @ W.astype(np.float64).T).astype(np.float32)
            lapor(f"{wn:24s} bf16(bf16(acc) + bias)", rbf(rbf(acc) + bias), z[ref])
            lapor(f"{wn:24s} bf16(acc + bias)", rbf(acc + bias), z[ref])
    # attention: qr, kr, v [N, 16*64] -> att
    N = z["qr"].shape[0]
    H, hd = 16, 64
    qh = z["qr"].reshape(N, H, hd).transpose(1, 0, 2).astype(np.float64)
    kh = z["kr"].reshape(N, H, hd).transpose(1, 0, 2).astype(np.float64)
    vh = z["v"].reshape(N, H, hd).transpose(1, 0, 2).astype(np.float64)
    sc = hd ** -0.5
    print("▸ attention (qr, kr, v -> att):")
    for qn, Q in (("q*scale float", qh * sc), ("q*scale bf16", rbf((qh * sc).astype(np.float32)).astype(np.float64))):
        S = Q @ kh.transpose(0, 2, 1)
        S = S - S.max(-1, keepdims=True)
        E = np.exp(S)
        Z = E.sum(-1, keepdims=True)
        for pn, Pm in (("P float", E / Z), ("P bf16", rbf((E / Z).astype(np.float32)).astype(np.float64)),
                       ("exp bf16, bagi Z di akhir", None)):
            if Pm is None:
                o = (rbf(E.astype(np.float32)).astype(np.float64) @ vh) / Z
            else:
                o = Pm @ vh
            out = rbf(o.transpose(1, 0, 2).reshape(N, -1).astype(np.float32))
            lapor(f"{qn:14s} {pn}", out, z["att"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
