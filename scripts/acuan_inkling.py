#!/usr/bin/env python3
"""Acuan Inkling 2 Mini dari mlx-vlm: token greedy dan kecepatan, sebelum engine apa pun ditulis.

  ~/ink-env/bin/python scripts/acuan_inkling.py ~/models/Inkling-2-Mini-MLX-4bit [--n 64] [--ulang 2]

Tiga prompt (prosa, chat, kode) seperti cek_kisi_identik. Untuk tiap prompt dicatat input_ids persis seperti yang
dimasukkan mlx-vlm (templat chat model), 64 token greedy, dan kecepatan prefill/decode. Prompt dijalankan --ulang
kali; yang dicatat run terakhir (hangat). Keluaran: ~/bihaba-acuan/inkling/<nama folder>/acuan.json.

Ini acuan engine Bihaba untuk Inkling: lulus bila greedy 64 token identik dan decode minimal setara mlx-vlm
(ambang ditetapkan sebelum engine ditulis).
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_vlm import load, stream_generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config, prepare_inputs

PROMPTS = {
    "prosa": "Tuliskan satu paragraf tentang sejarah kota Melbourne.",
    "chat": "Halo! Apa bedanya kopi arabika dan robusta? Jawab singkat.",
    "kode": "Write a Python function that returns the n-th Fibonacci number iteratively.",
}


def main() -> int:
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return 1
    model_dir = Path(args[0]).expanduser()
    n = int(args[args.index("--n") + 1]) if "--n" in args else 64
    ulang = int(args[args.index("--ulang") + 1]) if "--ulang" in args else 2
    t0 = time.perf_counter()
    model, processor = load(str(model_dir))
    config = load_config(str(model_dir))
    print(f"▸ dimuat dalam {time.perf_counter() - t0:.1f} s; mlx {mx.__version__}")
    hasil = {"model": model_dir.name, "mlx": mx.__version__, "n": n, "mesin": platform.machine(), "prompt": {}}
    for nama, teks in PROMPTS.items():
        fmt = apply_chat_template(processor, config, teks, num_images=0)
        ids = prepare_inputs(processor, prompts=[fmt])["input_ids"][0].tolist()
        for i in range(ulang):
            toks, last = [], None
            for r in stream_generate(model, processor, fmt, max_tokens=n, temperature=0.0):
                if r.token is not None:
                    toks.append(int(r.token))
                last = r
        hasil["prompt"][nama] = {
            "teks": teks, "input_ids": ids, "token": toks,
            "prefill_tps": round(last.prompt_tps, 1), "decode_tps": round(last.generation_tps, 1),
            "puncak_gb": round(last.peak_memory, 2),
        }
        print(f"  {nama:5s} prompt {len(ids)} token, {len(toks)} token keluar; prefill {last.prompt_tps:.0f} tok/s, "
              f"decode {last.generation_tps:.1f} tok/s, puncak {last.peak_memory:.1f} GB")
        print(f"        {processor.tokenizer.decode(toks)[:120]!r}")
    keluar = Path.home() / "bihaba-acuan" / "inkling" / model_dir.name
    keluar.mkdir(parents=True, exist_ok=True)
    (keluar / "acuan.json").write_text(json.dumps(hasil, indent=1))
    d = sorted(v["decode_tps"] for v in hasil["prompt"].values())[1]
    print(f"▸ decode median {d} tok/s; disimpan di {keluar / 'acuan.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
