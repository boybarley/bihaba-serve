#!/usr/bin/env python3
"""Titik pisah greedy engine vs mlx-vlm pada acuan vision: apakah seri (logit atas hampir sama)?

  ~/ink-env/bin/python scripts/cek_seri_vision.py ~/models/Inkling-2-Mini-MLX-4bit --nama besar --pisah 52 \
      --engine 156764

mlx-vlm dijalankan dengan prompt acuan + token greedy acuan sebelum titik pisah (teacher forcing); dicetak lima
logit teratas di titik itu, selisih peringkat 1 dan 2, dan peringkat token pilihan engine.
Ambang (ditetapkan sebelum diukur): seri bila selisih peringkat 1-2 < 0.25 dan token engine peringkat 2.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image
from mlx_vlm import load


def main() -> int:
    a = sys.argv[1:]
    model_dir = Path(a[0]).expanduser()
    nama = a[a.index("--nama") + 1] if "--nama" in a else ""
    pisah = int(a[a.index("--pisah") + 1])
    tok_engine = int(a[a.index("--engine") + 1])
    d = Path.home() / "bihaba-acuan" / "inkling" / model_dir.name
    j = json.loads((d / (f"vision_{nama}.json" if nama else "vision.json")).read_text())
    model, processor = load(str(model_dir))
    inp = processor.image_processor([Image.open(j["gambar"])])
    ids = mx.array([j["input_ids"] + j["token"][:pisah]])
    out = model(ids, pixel_values=inp["pixel_values"], image_grid_thw=inp["image_grid_thw"])
    logits = np.array(out.logits[0, -1].astype(mx.float32))
    urut = np.argsort(-logits)
    tok = processor.tokenizer
    print(f"▸ titik pisah token ke-{pisah + 1}; acuan memilih {j['token'][pisah]}, engine {tok_engine}")
    for r, t in enumerate(urut[:5]):
        print(f"  #{r + 1} {int(t):7d} {logits[t]:9.4f}  {tok.decode([int(t)])!r}")
    gap = float(logits[urut[0]] - logits[urut[1]])
    rank = int(np.where(urut == tok_engine)[0][0]) + 1
    seri = gap < 0.25 and rank == 2
    print(f"▸ selisih #1-#2 {gap:.4f}; token engine peringkat {rank} -> {'SERI' if seri else 'BUKAN seri'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
