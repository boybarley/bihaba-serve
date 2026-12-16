#!/usr/bin/env python3
"""
Speed: Bihaba engine on KISI 4.1 (.kisi4) vs mlx_lm on the same model (Qwen3.5-0.8B), same prompt ids.

Both sides do the same thing, the way mlx_lm itself reports speed:
  - prefill = the prompt ids (emas/<model>/ids.i32) up to and including the first token (warm: best of 3);
  - decode  = N greedy tokens after the prompt, EOS ignored (best of 3), tok/s over tokens 2..N.
Bihaba: build/bihaba-kisi FILE --ids-gen (BIHABA_IGNORE_EOS=1), one process per run.
MLX:    mlx_lm.load(HF folder) + generate_step (argmax), in one process. Quantised rows use nn.quantize on the same
        matrices the KISI converter quantises (everything except the small DeltaNet a/b projections):
        Q8_0 file ↔ 8-bit group 32 (the layout Q8_0 is repacked into); QPACK b-bit group g ↔ b-bit group g, which is
        byte-identical to the QPACK weights (konverter 0.2 = mx.quantize).
Greedy tokens of both sides are compared too (informative: FP16 vs MLX BF16 rounding may split near-ties).

  python3 scripts/banding_kisi_mlx.py [--kisi ~/models/Qwen3.5-0.8B-KISI] [--hf ~/model/Qwen3.5-0.8B] [-n 128]
Run with no other server or test running.
"""
from __future__ import annotations

import argparse
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINE = re.compile(r"prefill ([\d.]+) ms \(\d+ tok/s; cold ([\d.]+) ms\) \| decode (\d+) token ([\d.]+) tok/s")


def read_ids(p: Path) -> list[int]:
    b = p.read_bytes()
    return list(struct.unpack(f"<{len(b) // 4}i", b))


def bihaba(kisi_file: Path, ids: list[int], n: int, reps: int):
    with tempfile.TemporaryDirectory() as td:
        tp, t5 = Path(td) / "ids.txt", Path(td) / "top5.txt"
        tp.write_text(" ".join(map(str, ids)))
        best_p, best_d, cold, toks = 1e30, 0.0, 0.0, []
        for r in range(reps):
            cmd = [str(ROOT / "build" / "bihaba-kisi"), str(kisi_file), "--ids-gen", str(tp), str(n)]
            if r == 0:
                cmd.append(str(t5))
            out = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "BIHABA_IGNORE_EOS": "1"})
            m = LINE.search(out.stdout + out.stderr)
            if not m:
                raise SystemExit(f"bihaba-kisi output not recognised:\n{(out.stdout + out.stderr)[-800:]}")
            p, c, k, d = float(m[1]), float(m[2]), int(m[3]), float(m[4])
            if k != n:
                raise SystemExit(f"bihaba-kisi produced {k} tokens, expected {n}")
            best_p, best_d = min(best_p, p), max(best_d, d)
            if r == 0:
                cold = c
                toks = [int(line.split()[0]) for line in t5.read_text().splitlines() if line.strip()]
    return best_p, best_d, cold, toks


def mlx(hf: Path, ids: list[int], n: int, reps: int, quant):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import load
    from mlx_lm.generate import generate_step

    model, _ = load(str(hf))
    if quant:
        bits, group = quant
        nn.quantize(model, group_size=group, bits=bits,
                    class_predicate=lambda p, m: hasattr(m, "to_quantized") and m.weight.shape[-1] % group == 0
                    and not p.endswith(("in_proj_a", "in_proj_b")))
    mx.eval(model.parameters())
    sampler = lambda lp: mx.argmax(lp, axis=-1)
    prompt = mx.array(ids)
    best_p, best_d, toks = 1e30, 0.0, []
    for r in range(reps + 1):                      # run 0 = warm-up (compilation, first-use), not counted
        t0 = time.perf_counter()
        got, t1 = [], 0.0
        for i, (tok, _) in zip(range(n), generate_step(prompt, model, max_tokens=n, sampler=sampler)):
            got.append(int(tok))
            if i == 0:
                t1 = time.perf_counter()
        t2 = time.perf_counter()
        if r == 0:
            toks = got
            continue
        best_p = min(best_p, (t1 - t0) * 1000)
        best_d = max(best_d, (len(got) - 1) / max(t2 - t1, 1e-9))
    return best_p, best_d, toks


def same_prefix(a: list[int], b: list[int]) -> int:
    return next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kisi", default="~/models/Qwen3.5-0.8B-KISI")
    ap.add_argument("--hf", default="~/model/Qwen3.5-0.8B")
    ap.add_argument("--emas", default="qwen35_08b")
    ap.add_argument("-n", type=int, default=128)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    kd, hf = Path(a.kisi).expanduser(), Path(a.hf).expanduser()
    ids = read_ids(kd / "emas" / a.emas / "ids.i32")
    pairs = [("BF16", kd / "qwen35-08b.kisi4", None), ("Q8_0", kd / "qwen35-08b_q8.kisi4", (8, 32)),
             ("QPACK4", kd / "qwen35-08b_qpack4.kisi4", (4, 64)), ("QPACK8", kd / "qwen35-08b_qpack8.kisi4", (8, 64))]
    print(f"▸ {a.emas}: prompt {len(ids)} token, decode {a.n} token greedy (EOS ignored), best of {a.reps}")
    print(f"  {'':6} {'engine':12} {'prefill ms':>10} {'prefill tok/s':>13} {'decode tok/s':>12}   greedy same as MLX")
    rows = []
    for label, kf, q8 in pairs:
        if not kf.exists():
            print(f"  {label:6} skip: {kf} not found")
            continue
        bp, bd, bc, bt = bihaba(kf, ids, a.n, a.reps)
        try:
            mp, md, mt = mlx(hf, ids, a.n, a.reps, q8)
        except Exception as e:      # noqa: BLE001 — MLX missing or the HF folder not found: report Bihaba only
            print(f"  {label:6} {'bihaba-kisi':12} {bp:10.1f} {len(ids) * 1000 / bp:13.0f} {bd:12.1f}   (MLX: {e})")
            continue
        k = same_prefix(bt, mt)
        print(f"  {label:6} {'bihaba-kisi':12} {bp:10.1f} {len(ids) * 1000 / bp:13.0f} {bd:12.1f}   "
              f"first {k}/{a.n} identical (cold prefill {bc:.0f} ms)")
        print(f"  {'':6} {'mlx_lm':12} {mp:10.1f} {len(ids) * 1000 / mp:13.0f} {md:12.1f}")
        rows.append((label, mp / bp, bd / md))
    for label, rp, rd in rows:
        print(f"  {label}: Bihaba vs MLX — prefill {rp:.2f}×, decode {rd:.2f}× (>1 = Bihaba faster)")


if __name__ == "__main__":
    sys.exit(main())
