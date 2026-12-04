#!/usr/bin/env python3
"""Oracle Qwen4-35B-A3B dari mlx-lm PR #2141: token greedy + top-5 logit per langkah + kecepatan.

  ~/q4-env/bin/python scripts/cek_qwen4.py ~/models/Qwen4-35B-A3B-4bit [--n 64] [--prompt "…"] [--out FILE.json] [--f32]
      --panjang N: prompt ±N token (dokumen catatan berkode + pertanyaan tentang catatan awal) → menguji QSA (> 2048)
      --f32: skala/bias & aktivasi float32 = rujukan presisi tinggi (bihaba memakai aliran residual f32; acuan
             kebenaran yang adil, karena mlx-lm bf16 sendiri menyimpang dari f32 sesudah ±8 token)
  python3 scripts/cek_qwen4.py MODEL --bandingkan FILE.json [--bin ./build/bihaba-qwen35]
      → engine bihaba dijalankan dengan id prompt oracle (--ids-gen), lalu token & top-5 logit dibandingkan.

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
    panjang = 0
    for flag in ("--n", "--out", "--prompt", "--bandingkan", "--ids-bihaba", "--panjang"):
        if flag in args:
            i = args.index(flag); v = args[i + 1]; del args[i:i + 2]
            if flag == "--n": n = int(v)
            elif flag == "--out": out = v
            elif flag == "--prompt": prompt = v
            elif flag == "--bandingkan": cmp_file = v
            elif flag == "--panjang": panjang = int(v)
            else: cmp_ids = [int(x) for x in v.split()]
    if cmp_file:   # bandingkan id keluaran engine dengan oracle tersimpan
        ref = json.load(open(cmp_file))
        a, b = ref["out"], cmp_ids or []
        top_b = []
        if not b:
            import subprocess, tempfile
            binp = "./build/bihaba-qwen35"
            if "--bin" in args:
                i = args.index("--bin"); binp = args[i + 1]; del args[i:i + 2]
            td = tempfile.mkdtemp()
            ids_f, t5_f = f"{td}/ids.txt", f"{td}/top5.txt"
            open(ids_f, "w").write(" ".join(map(str, ref["prompt_ids"])))
            ms = str(max(4096, len(ref["prompt_ids"]) + len(a) + 64))
            r = subprocess.run([binp, str(Path(args[0]).expanduser()), "--max-seq", ms, "--ids-gen", ids_f, str(len(a)), t5_f],
                               capture_output=True, text=True)
            if r.returncode != 0:
                sys.exit(f"engine gagal ({r.returncode}):\n{r.stderr[-3000:]}")
            for ln in r.stdout.splitlines():
                if ln.startswith("▸ ids-gen:"):
                    print("bihaba:", ln[len("▸ ids-gen:"):].strip())
                if ln.startswith("▸ ids-gen ids:"):
                    b = [int(x) for x in ln.split(":", 1)[1].split()]
            for ln in open(t5_f):
                v = ln.split()
                top_b.append([[int(v[j]), float(v[j + 1])] for j in range(0, len(v), 2)])
            print(f"mlx-lm: prefill {ref['prefill_ms']:.0f} ms | decode {len(a) / ref['decode_ms'] * 1e3:.1f} tok/s (loop per langkah)")
        if top_b:   # selisih logit token teratas oracle di langkah yang sama (sampai token pertama yang beda)
            diffs = []
            for k in range(min(len(top_b), len(ref["top5"]))):
                oid, olg = ref["top5"][k][0]
                bl = dict((i_, l_) for i_, l_ in top_b[k])
                if oid in bl:
                    diffs.append(abs(bl[oid] - olg))
                if k < len(b) and k < len(a) and a[k] != b[k]:
                    break
            if diffs:
                print(f"selisih logit token teratas: rata-rata {sum(diffs) / len(diffs):.3f}, maks {max(diffs):.3f} ({len(diffs)} langkah)")
        same = 0
        while same < min(len(a), len(b)) and a[same] == b[same]:
            same += 1
        print(f"identik {same}/{len(a)} token greedy")
        if same < min(len(a), len(b)):
            top = ref["top5"][same]
            print(f"  beda di langkah {same}: oracle {a[same]} (top-5 {top}), bihaba {b[same]}")
            if top_b and same < len(top_b):
                print(f"  top-5 bihaba di langkah itu: {top_b[same]}")
        return
    if not args:
        sys.exit(__doc__)
    model_dir = str(Path(args[0]).expanduser())

    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    f32 = "--f32" in args
    if f32:
        args.remove("--f32")
    model, tok = load(model_dir)
    if f32:
        model.set_dtype(mx.float32)
    if panjang:
        import random
        rng = random.Random(7)
        suku = ["ka", "ri", "mo", "ta", "lu", "se", "pa", "no", "di", "ga", "ve", "zu"]
        kota = ["Ambon", "Medan", "Kupang", "Sorong", "Padang", "Manado", "Jambi", "Palu", "Tegal", "Bima"]
        bagian, i = [], 0
        while True:
            kode = "".join(rng.choice(suku) for _ in range(3)) + str(rng.randint(10, 99))
            bagian.append(f"Catatan {i + 1}: tim di {rng.choice(kota)} menyimpan arsip nomor {rng.randint(100, 999)} "
                          f"dengan kode akses {kode}; arsip ini diperiksa setiap {rng.randint(2, 9)} minggu sekali.")
            i += 1
            if len(tok.encode(" ".join(bagian))) >= panjang:
                break
        target = 3   # catatan awal: jauh di luar 2048 token terakhir
        kode_t = bagian[target - 1].split("kode akses ")[1].split(";")[0]
        prompt = (" ".join(bagian) + f"\n\nPertanyaan: apa kode akses pada Catatan {target}? Jawab hanya kodenya.")
        print(f"prompt panjang: {i} catatan, jawaban benar = {kode_t}")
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
