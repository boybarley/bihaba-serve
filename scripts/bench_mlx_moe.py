#!/usr/bin/env python3
"""Microbench PREFILL MoE di MLX: jalur SwitchGLU mlx-lm (sort + gather_qmm) pada tensor expert asli.

  ~/mlx-env/bin/python scripts/bench_mlx_moe.py ~/models/Bihaba-bagus-pakai            # top-k dari config
  ~/mlx-env/bin/python scripts/bench_mlx_moe.py ~/models/Bihaba-bagus-pakai --top-k 4

Pembanding: BIHABA_BENCH_PREFILL=1 bihaba-serve bench ... (kelompok "expert" = jumlah semua lapisan).
Routing acak seragam (MLX dan bihaba sama-sama tidak tahu routing asli di microbench ini); M = 512 token.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import mlx.core as mx

R = 10


def find(index: dict, pattern: str):
    rx = re.compile(pattern)
    for k in sorted(index, key=lambda s: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]):
        if rx.search(k):
            return k
    return None


def bench(fn) -> float:
    for _ in range(2):
        mx.eval(fn())
    best = 1e30
    for _ in range(3):
        t0 = time.perf_counter()
        outs = [fn() for _ in range(R)]
        mx.eval(outs)
        best = min(best, (time.perf_counter() - t0) * 1e6 / R)
    return best


def main() -> int:
    args = sys.argv[1:]
    top_k = None
    if "--top-k" in args:
        i = args.index("--top-k"); top_k = int(args[i + 1]); del args[i:i + 2]
    M = 512
    mdir = Path(args[0]).expanduser()
    cfg = json.loads((mdir / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    q = cfg.get("quantization") or cfg.get("quantization_config") or {}
    E = int(tc.get("num_experts", 0))
    top_k = top_k or int(tc.get("num_experts_per_tok", 8))
    n_layers = int(tc.get("num_hidden_layers", 0))
    idx_path = mdir / "model.safetensors.index.json"
    index = json.loads(idx_path.read_text())["weight_map"]
    cache: dict = {}

    def tensor(name):
        f = index[name]
        if f not in cache:
            cache[f] = mx.load(str(mdir / f))
        return cache[f][name]

    def qp(base):
        o = q.get(base.rsplit(".weight", 1)[0], q) if isinstance(q, dict) else {}
        o = o if isinstance(o, dict) else {}
        return int(o.get("group_size", q.get("group_size", 64))), int(o.get("bits", q.get("bits", 4)))

    names = {p: find(index, rf"layers\.\d+\.mlp\.switch_mlp\.{p}_proj\.weight$") for p in ("gate", "up", "down")}
    if None in names.values():
        print("tensor switch_mlp tidak ditemukan; contoh nama:", [k for k in index if "mlp" in k][:8])
        return 1
    W = {}
    for p, n in names.items():
        b = n.rsplit(".weight", 1)[0]
        gs, bits = qp(n)
        W[p] = (tensor(n), tensor(b + ".scales"), tensor(b + ".biases"), gs, bits)
    D = W["gate"][1].shape[-1] * W["gate"][3]           # K = jumlah grup × gs
    dt = W["gate"][1].dtype
    print(f"▸ Microbench PREFILL MoE MLX {mx.__version__}: M={M}, E={E}, top-k={top_k}, D={D}, "
          f"inter={W['gate'][0].shape[-2]}, bits={W['gate'][4]}, gs={W['gate'][3]} (R={R}, per lapisan)")

    mx.random.seed(0)
    x = mx.random.normal((M, D)).astype(dt)
    inds = mx.argpartition(mx.random.uniform(shape=(M, E)), kth=E - top_k, axis=-1)[:, -top_k:].astype(mx.uint32)
    mx.eval(x, inds)

    def gq(xx, p, idx):
        w, s, b, gs, bits = W[p]
        return mx.gather_qmm(xx, w, s, b, rhs_indices=idx, transpose=True, group_size=gs, bits=bits, sorted_indices=True)

    # pola mlx-lm SwitchGLU + _gather_sort
    def sort_only():
        fi = inds.flatten()
        order = mx.argsort(fi)
        inv = mx.argsort(order)
        return x[order // top_k], fi[order], inv

    xs, idx_s, inv = sort_only()
    xs = xs[:, None, :]
    mx.eval(xs, idx_s, inv)

    def gate_up():
        return gq(xs, "gate", idx_s), gq(xs, "up", idx_s)

    g, u = gate_up()
    h = (g * mx.sigmoid(g)) * u
    mx.eval(h)

    def down():
        return gq(h, "down", idx_s)

    def full():
        a, b2, c = sort_only()
        a = a[:, None, :]
        gg = gq(a, "gate", b2); uu = gq(a, "up", b2)
        dd = gq((gg * mx.sigmoid(gg)) * uu, "down", b2)
        return dd.squeeze(-2)[c].reshape(M, top_k, D)

    t_sort = bench(sort_only)
    t_gu = bench(gate_up)
    t_dn = bench(down)
    t_full = bench(full)
    for nm, t in (("sort (argsort ×2 + gather x)", t_sort), ("gate+up gather_qmm", t_gu),
                  ("down gather_qmm", t_dn), ("SwitchGLU penuh", t_full)):
        print(f"   {nm:30s}: {t:9.1f} us/lapisan   × {n_layers} lapisan = {t * n_layers / 1000:7.1f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
