#!/usr/bin/env python3
"""
.kisi4 through the server path (EngineDaemon → build/bihaba-kisi), the way /v1/chat/completions runs it, against the
same model as MLX safetensors through the qwen35 engine.

  python3 scripts/cek_kisi_server.py [--kisi ~/models/Qwen3.5-0.8B-KISI/qwen35-08b_qpack4.kisi4]
                                     [--ref ~/models/Qwen3.5-0.8B-mlx4] [--tokens 96]

Per prompt and mode (greedy with speculation 7, greedy without, sampling seed 7) it prints the answer of the KISI
model, its decode tok/s, and how many tokens match the reference. Pass criteria (set before measuring):
  - every KISI answer is non-empty and the engine starts and stops cleanly in every mode;
  - greedy without speculation and greedy with speculation give the same KISI tokens (speculation must not change
    greedy output);
  - token agreement with the reference is reported, not required: the KISI converter keeps DeltaNet a/b in BF16
    while MLX quantises them, so the weights are not byte-identical and a near-tie may split the text.
Read the answers yourself as well (policy: a new path is accepted only after a manual chat check).
Run with no other server or test running.
"""
from __future__ import annotations

import argparse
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
            out.append((toks, float(st.get("tps") or 0.0), d.tok.decode(toks)))
        return out
    finally:
        d.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kisi", default="~/models/Qwen3.5-0.8B-KISI/qwen35-08b_qpack4.kisi4")
    ap.add_argument("--ref", default="~/models/Qwen3.5-0.8B-mlx4")
    ap.add_argument("--tokens", type=int, default=96)
    a = ap.parse_args()
    k = detect_model(Path(a.kisi).expanduser())
    if k.engine != "kisi":
        raise SystemExit(f"{a.kisi}: not a .kisi4 file")
    refp = Path(a.ref).expanduser()
    r = detect_model(refp) if refp.exists() else None
    d0 = EngineDaemon(k, ROOT, max_spec=0, session_cache=False)
    ids = [d0.tok.format_chat_with_prefix(m)[0] for m in PROMPTS]
    d0.close()
    print(f"▸ {k.name} (engine {k.engine}) vs {r.name + ' (engine ' + r.engine + ')' if r else 'no reference'}, "
          f"{len(PROMPTS)} prompts × {len(MODES)} modes, {a.tokens} tokens")
    ok, greedy = True, {}
    for label, kw, spec in MODES:
        rk = run(k, spec, kw, ids, a.tokens)
        rr = run(r, spec, kw, ids, a.tokens) if r else [None] * len(ids)
        for i, ((tk, sk, text), ref) in enumerate(zip(rk, rr)):
            ok &= len(tk) > 0
            if kw["temperature"] == 0.0:
                greedy.setdefault(i, []).append(tk)
            agree = ""
            if ref:
                j = next((x for x in range(min(len(tk), len(ref[0]))) if tk[x] != ref[0][x]), min(len(tk), len(ref[0])))
                agree = f" | same as reference: first {j}/{len(tk)} ({ref[1]:.1f} tok/s)"
            print(f"  {label:16} prompt {i}: {len(tk)} tokens, {sk:.1f} tok/s{agree}")
            print("      " + text.strip().replace("\n", " ⏎ ")[:220])
    spec_same = all(len(v) == 2 and v[0] == v[1] for v in greedy.values())
    print(f"  greedy spec 7 == spec 0: {'yes' if spec_same else 'NO'}")
    ok &= spec_same
    print("LULUS — .kisi4 runs through the server path" if ok else "GAGAL — see the lines above")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
