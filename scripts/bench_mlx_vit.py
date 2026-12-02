#!/usr/bin/env python3
"""Microbench operasi ViT Qwen3-VL di MLX dengan bentuk yang sama persis dengan profil bihaba (BIHABA_VIS_PROF=1).

  ~/vlm-env/bin/python scripts/bench_mlx_vit.py            # (python mana pun yang punya mlx)

Per ukuran gambar (N patch): waktu × 27 blok (dibandingkan langsung dengan kolom profil bihaba yang juga total 27 blok)
dan TFLOPS efektif. GEMM fp16 x[N,K] · Wᵀ[N_out,K] (+ bias), atensi mx.fast.scaled_dot_product_attention tanpa masker
(16 kepala × 72). Bentuk: hidden 1152, qkv 3456, MLP 4304.
"""
import time

import mlx.core as mx

H, QKV, I, HEADS, HD, DEPTH = 1152, 3456, 4304, 16, 72, 27


def waktu(fn, it=20):
    for _ in range(3):
        mx.eval(fn())
    t = time.perf_counter()
    for _ in range(it):
        mx.eval(fn())
    return (time.perf_counter() - t) / it * 1000.0


def main():
    dt = mx.float16
    print(f"mlx {mx.__version__}  (ms = total 27 blok, seperti profil bihaba)")
    for N in (784, 3072):
        x = mx.random.normal((N, H)).astype(dt)
        h = mx.random.normal((N, I)).astype(dt)
        w_qkv, b_qkv = mx.random.normal((QKV, H)).astype(dt), mx.zeros((QKV,), dt)
        w_o, b_o = mx.random.normal((H, H)).astype(dt), mx.zeros((H,), dt)
        w_1, b_1 = mx.random.normal((I, H)).astype(dt), mx.zeros((I,), dt)
        w_2, b_2 = mx.random.normal((H, I)).astype(dt), mx.zeros((H,), dt)
        q = mx.random.normal((1, HEADS, N, HD)).astype(dt)
        k = mx.random.normal((1, HEADS, N, HD)).astype(dt)
        v = mx.random.normal((1, HEADS, N, HD)).astype(dt)
        ops = {
            "qkv":    (lambda: mx.addmm(b_qkv, x, w_qkv.T), 2.0 * N * QKV * H),
            "atensi": (lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=HD ** -0.5), 4.0 * N * N * HD * HEADS),
            "proj":   (lambda: mx.addmm(b_o, x, w_o.T), 2.0 * N * H * H),
            "fc1":    (lambda: mx.addmm(b_1, x, w_1.T), 2.0 * N * I * H),
            "fc2":    (lambda: mx.addmm(b_2, h, w_2.T), 2.0 * N * H * I),
        }
        total = 0.0
        parts = []
        for nm, (fn, fl) in ops.items():
            ms = waktu(fn) * DEPTH
            total += ms
            parts.append(f"{nm} {ms:.1f} ({fl * DEPTH / (ms * 1e9):.2f} TF)")
        print(f"N={N}: jumlah {total:.1f} ms | " + " | ".join(parts))


if __name__ == "__main__":
    main()
