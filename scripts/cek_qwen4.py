#!/usr/bin/env python3
"""Oracle Qwen4-35B-A3B dari mlx-lm PR #2141: token greedy + top-5 logit per langkah + kecepatan.

  ~/q4-env/bin/python scripts/cek_qwen4.py ~/models/Qwen4-35B-A3B-4bit [--n 64] [--prompt "…"] [--out FILE.json]
  ~/q4-env/bin/python scripts/cek_qwen4.py MODEL --bandingkan FILE.json --ids-bihaba "id id id …"

Prompt dibentuk dengan templat obrolan tokenizer (enable_thinking False bila didukung). Keluaran JSON: id prompt,
id keluaran greedy, top-5 (id, logit) tiap langkah, waktu prefill dan decode. Dipakai engine bihaba sebagai acuan
kebenaran tiap tahap (token identik untuk konteks ≤ 2048, tempat QSA belum aktif).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROMPT = ("Jelaskan dalam tiga kalimat bagaimana mesin inferensi lokal di komputer Apple bisa lebih cepat "
          "dengan menulis kernel Metal sendiri.")


def main() -> None:
    args = sys.argv[1:]
    n, out, prompt, cmp_file, cmp_ids = 64, None, PROMPT, None, None
    for flag in ("--n", "--out", "--prompt", "--bandingkan", "--ids-bihaba"):
        if flag in args:
            i = args.index(flag); v = args[i + 1]; del args[i:i + 2]
            if flag == "--n": n = int(v)
            elif flag == "--out": out = v
            elif flag == "--prompt": prompt = v
            elif flag == "--bandingkan": cmp_file = v
            else: cmp_ids = [int(x) for x in v.split()]
    if cmp_file:   # bandingkan id keluaran engine dengan oracle tersimpan
        ref = json.load(open(cmp_file))
        a, b = ref["out"], cmp_ids or []
        same = 0
        while same < min(len(a), len(b)) and a[same] == b[same]:
            same += 1
        print(f"identik {same}/{len(a)} token greedy")
        if same < min(len(a), len(b)):
            top = ref["top5"][same]
            print(f"  beda di langkah {same}: oracle {a[same]} (top-5 {top}), bihaba {b[same]}")
        return
    if not args:
        sys.exit(__doc__)
    model_dir = str(Path(args[0]).expanduser())

    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    model, tok = load(model_dir)
    msgs = [{"role": "user", "content": prompt}]
    try:
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    ids = tok.encode(text, add_special_tokens=False)

    cache = make_prompt_cache(model)
    t0 = time.perf_counter()
    logits = model(mx.array(ids)[None], cache=cache)[:, -1, :]
    mx.eval(logits)
    t_pf = time.perf_counter() - t0
    eos = set(tok.eos_token_ids) if hasattr(tok, "eos_token_ids") else {tok.eos_token_id}
    outs, top5 = [], []
    t1 = time.perf_counter()
    for _ in range(n):
        lg = logits.astype(mx.float32)[0]
        o = mx.argsort(-lg)[:5]
        mx.eval(o, lg)
        nxt = int(o[0])
        top5.append([[int(x), round(float(lg[int(x)]), 4)] for x in o.tolist()])
        outs.append(nxt)
        if nxt in eos:
            break
        logits = model(mx.array([[nxt]]), cache=cache)[:, -1, :]
    mx.eval(logits)
    t_dec = time.perf_counter() - t1
    res = {"prompt_ids": ids, "out": outs, "top5": top5, "prefill_ms": t_pf * 1e3, "decode_ms": t_dec * 1e3,
           "text": tok.decode(outs)}
    print(f"prompt {len(ids)} token, prefill {t_pf * 1e3:.0f} ms ({len(ids) / t_pf:.0f} tok/s) | "
          f"decode {len(outs)} token {t_dec * 1e3:.0f} ms ({len(outs) / t_dec:.1f} tok/s)")
    print("teks:", repr(res["text"][:300]))
    if out:
        json.dump(res, open(out, "w"))
        print("oracle disimpan:", out)


if __name__ == "__main__":
    main()
