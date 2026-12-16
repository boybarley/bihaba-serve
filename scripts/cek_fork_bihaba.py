#!/usr/bin/env python3
"""
Proves the Bihaba engine (build/bihaba-kisi, a fork of qwen35) is IDENTICAL to qwen35 on a safetensors model,
before anything KISI-specific is added (and again after every port with scripts/sinkron_bihaba.sh).

The same model runs through both binaries, alternating, with the same prompts: greedy (speculation on and off)
and seeded sampling.
Pass criteria (set before measuring):
  - every token identical on every prompt and mode;
  - decode tok/s median of bihaba-kisi within ±3% of qwen35 (same kernels; difference = measurement noise).

  python3 scripts/cek_fork_bihaba.py [--model ~/models/Qwythos-9B-Claude] [--tokens 64]
Run with no other server or test running.
"""
from __future__ import annotations

import argparse
import copy
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from bihaba_serve.daemon import EngineDaemon     # noqa: E402
from bihaba_serve.detector import detect_model   # noqa: E402

PROMPTS = [
    [{"role": "user", "content": "Write a Python function that checks whether a string is a palindrome."}],
    [{"role": "user", "content": "Jelaskan singkat apa itu fotosintesis."}],
    [{"role": "system", "content": "You are concise."}, {"role": "user", "content": "Name three planets."}],
]
MODES = [("greedy, spec 7", dict(temperature=0.0, seed=0), 7),
         ("greedy, spec 0", dict(temperature=0.0, seed=0), 0),
         ("sampling seed 7", dict(temperature=0.7, top_p=0.9, seed=7), 0)]


def run(info, spec, kw, ids, n):
    d = EngineDaemon(info, ROOT, max_spec=spec, session_cache=False)
    try:
        out = []
        for p in ids:
            toks, st = [], {}
            for ev in d.stream_prompt_ids(list(p), max_tokens=n, **kw):
                if ev.get("done"):
                    toks, st = ev.get("raw_ids") or [], ev.get("stats") or {}
            out.append((toks, float(st.get("tps") or 0.0)))
        return out
    finally:
        d.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="~/models/Qwythos-9B-Claude")
    ap.add_argument("--tokens", type=int, default=64)
    a = ap.parse_args()
    q = detect_model(Path(a.model).expanduser())
    if q.engine != "qwen35":
        raise SystemExit(f"{q.name}: engine {q.engine}, this check is for qwen35 models")
    k = copy.copy(q)
    k.engine = "kisi"
    d0 = EngineDaemon(q, ROOT, max_spec=0, session_cache=False)
    ids = [d0.tok.format_chat_with_prefix(m)[0] for m in PROMPTS]
    d0.close()
    print(f"▸ {q.name}: qwen35 vs bihaba-kisi, {len(PROMPTS)} prompts × {len(MODES)} modes, {a.tokens} tokens")
    ok, sp = True, {"qwen35": [], "kisi": []}
    for label, kw, spec in MODES:
        r0 = run(q, spec, kw, ids, a.tokens)
        r1 = run(k, spec, kw, ids, a.tokens)
        for i, ((t0, s0), (t1, s1)) in enumerate(zip(r0, r1)):
            same = t0 == t1 and len(t0) > 0
            ok &= same
            sp["qwen35"].append(s0)
            sp["kisi"].append(s1)
            j = next((x for x in range(min(len(t0), len(t1))) if t0[x] != t1[x]), min(len(t0), len(t1)))
            print(f"  {'✓' if same else '✗'} {label:16} prompt {i}: {len(t0)}/{len(t1)} tokens"
                  + ("" if same else f", first difference at {j}") + f"; {s0:.1f} vs {s1:.1f} tok/s")
    m0, m1 = statistics.median(sp["qwen35"]), statistics.median(sp["kisi"])
    dev = (m1 - m0) / m0 * 100 if m0 else 0.0
    fast = abs(dev) <= 3.0
    print(f"▸ decode median: qwen35 {m0:.1f}, bihaba-kisi {m1:.1f} tok/s ({dev:+.1f}%, threshold ±3%)")
    print("LULUS — the Bihaba engine is identical to qwen35" if ok and fast else "GAGAL")
    sys.exit(0 if ok and fast else 1)


if __name__ == "__main__":
    main()
