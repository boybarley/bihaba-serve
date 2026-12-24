"""Kernel kuantisasi MLX pada bentuk yang sama dengan bihaba-dbagah-bench (pembanding).

    ~/draf-env/bin/python scripts/dbagah/ukur_mlx_qmm.py
"""
import time

import mlx.core as mx
import numpy as np

R = 6
rng = np.random.default_rng(0)
print("mlx", mx.__version__)
tot = {1: 0.0, 2: 0.0, 4: 0.0, 8: 0.0}
for N, K in ((17408, 5120), (5120, 17408)):
    ms = []
    for r in range(R):
        w = mx.array(rng.integers(0, 2 ** 32, (N, K // 8), dtype=np.uint32))
        s = mx.random.uniform(0.004, 0.012, (N, K // 64)).astype(mx.bfloat16)
        ms.append((w, s, (-7.5 * s).astype(mx.bfloat16)))
    mx.eval(ms)
    print("-- N %d x K %d" % (N, K))
    for M in tot:
        x = mx.random.uniform(-2, 2, (M, K)).astype(mx.bfloat16)
        mx.eval(x)
        ts = []
        for it in range(9):
            t = time.perf_counter()
            mx.eval([mx.quantized_matmul(x, w, s, b, transpose=True, group_size=64, bits=4)
                     for _ in range(4) for w, s, b in ms])
            ts.append((time.perf_counter() - t) * 1e3 / (4 * R))
        m = sorted(ts[2:])[3]
        tot[M] += m
        print("  %d baris %.3f ms" % (M, m))
print("== MLX: " + ", ".join("%d baris %.2fx" % (M, tot[M] / tot[1]) for M in tot), "| 8 baris total %.3f ms" % tot[8])
