#!/usr/bin/env python3
"""Lokalisasi beda Qwen4: hidden state per layer bihaba vs MLX bf16 vs MLX float32 (rujukan presisi tinggi).

  ~/q4-env/bin/python scripts/cek_qwen4_lapis.py ~/models/Qwen4-35B-A3B-4bit --oracle /tmp/q4_oracle.json [--bin ./build/bihaba-qwen35]

1. Engine dijalankan dengan id prompt oracle, BIHABA_Q4_DUMP aktif: aliran h baris terakhir di titik A_l (masukan HC
   attention, sesudah PLE) dan B_l (masukan HC MoE) untuk 40 layer, plus 64 token greedy.
2. MLX (mlx-lm PR #2141) dijalankan manual layer demi layer di bf16 lalu di float32 (skala/bias & aktivasi f32).
3. Per layer: galat relatif ‖x − f32‖/‖f32‖ untuk bihaba dan untuk MLX bf16. Lonjakan galat bihaba di satu layer
   (sementara MLX bf16 tidak) = lokasi bug; galat yang tumbuh mulus setara bf16 = presisi biasa.
4. Greedy 64 token di float32: mana yang lebih dekat ke rujukan presisi tinggi, bihaba atau mlx-lm bf16.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def main() -> None:
    args = sys.argv[1:]
    opt = {"--oracle": "/tmp/q4_oracle.json", "--bin": "./build/bihaba-qwen35"}
    for k in list(opt):
        if k in args:
            i = args.index(k); opt[k] = args[i + 1]; del args[i:i + 2]
    if not args:
        sys.exit(__doc__)
    model_dir = str(Path(args[0]).expanduser())
    ref = json.load(open(opt["--oracle"]))
    ids, n_gen = ref["prompt_ids"], len(ref["out"])

    # ── 1. engine ──
    td = tempfile.mkdtemp()
    ids_f, dump_f = f"{td}/ids.txt", f"{td}/dump.bin"
    open(ids_f, "w").write(" ".join(map(str, ids)))
    r = subprocess.run([opt["--bin"], model_dir, "--ids-gen", ids_f, str(n_gen)], capture_output=True, text=True,
                       env=dict(os.environ, BIHABA_Q4_DUMP=dump_f))
    if r.returncode != 0:
        sys.exit(f"engine gagal ({r.returncode}):\n{r.stderr[-3000:]}")
    b_ids = []
    for ln in r.stdout.splitlines():
        if ln.startswith("▸ ids-gen ids:"):
            b_ids = [int(x) for x in ln.split(":", 1)[1].split()]
    eng = np.fromfile(dump_f, dtype=np.float32)

    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.layers.attention import create_attention_mask
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.models.qwen4_exp.layers import _inject

    model, _ = load(model_dir)
    inner = model.model
    L = len(inner.layers)
    hcd = eng.size // (2 * L)
    eng = eng.reshape(2 * L, hcd)

    def forward_rec():
        x_ids = mx.array(ids)[None]
        h = inner.embed_tokens(x_ids)
        mask = create_attention_mask(h, cache=None)
        h = mx.tile(h, (1, 1, inner.hc))
        rec = []
        for layer in inner.layers:
            if layer.ple is not None:
                h = h + layer.ple(h, x_ids, None, mask=None)
            rec.append(h[0, -1].astype(mx.float32))
            x, inj = layer.attn_hyper_connection(h)
            x = layer.linear_attn(x, None, None) if layer.layer_type == "linear_attention" else layer.self_attn(x, mask, None, None)
            h = _inject(h, x, inj)
            rec.append(h[0, -1].astype(mx.float32))
            x, inj = layer.mlp_hyper_connection(h)
            h = _inject(h, layer.mlp(x), inj)
            mx.eval(h, *rec[-2:])
        logits = model.lm_head(inner.hyper_connection_mixer(h))[0, -1].astype(mx.float32)
        mx.eval(logits)
        return np.stack([np.array(t) for t in rec]), np.array(logits)

    def greedy(n):
        cache = make_prompt_cache(model)
        lg = model(mx.array(ids)[None], cache=cache)[:, -1, :]
        out = []
        for _ in range(n):
            t = int(mx.argmax(lg.astype(mx.float32), axis=-1).item())
            out.append(t)
            if t in (248046, 248044):
                break
            lg = model(mx.array([[t]]), cache=cache)[:, -1, :]
        return out

    bf, lg_bf = forward_rec()
    print("MLX bf16: selesai; konversi ke float32 …", flush=True)
    model.set_dtype(mx.float32)
    f32, lg_f32 = forward_rec()

    def rel(a, b):
        return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))

    print(f"\n{'layer':>5} {'jenis':>6} | {'A: bihaba':>10} {'A: mlx16':>9} | {'B: bihaba':>10} {'B: mlx16':>9}   (galat relatif vs MLX float32)")
    for l in range(L):
        t = "attn" if inner.layers[l].layer_type == "full_attention" else "dn"
        if inner.layers[l].ple is not None:
            t += "+ple"
        a, b = 2 * l, 2 * l + 1
        flag = "  ←" if rel(eng[a], f32[a]) > 3 * max(rel(bf[a], f32[a]), 1e-3) or rel(eng[b], f32[b]) > 3 * max(rel(bf[b], f32[b]), 1e-3) else ""
        print(f"{l:>5} {t:>6} | {rel(eng[a], f32[a]):>10.5f} {rel(bf[a], f32[a]):>9.5f} | "
              f"{rel(eng[b], f32[b]):>10.5f} {rel(bf[b], f32[b]):>9.5f}{flag}")

    top = np.argsort(-lg_f32)[:5]
    print("\nlogit prompt terakhir (f32 top-5):", [(int(i), round(float(lg_f32[i]), 3)) for i in top])
    print("  mlx bf16 di id yang sama        :", [round(float(lg_bf[i]), 3) for i in top])

    g32 = greedy(n_gen)

    def same(a, b):
        k = 0
        while k < min(len(a), len(b)) and a[k] == b[k]:
            k += 1
        return k

    print(f"\ngreedy {len(g32)} token, rujukan MLX float32:")
    print(f"  bihaba        identik {same(g32, b_ids)}/{len(g32)}")
    print(f"  mlx-lm bf16   identik {same(g32, ref['out'])}/{len(g32)}")


if __name__ == "__main__":
    main()
