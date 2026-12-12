#!/usr/bin/env python3
"""Uji pipa sampling qwen35 (BIHABA_PIPE_SAMPLE=1) di jalur daemon SEBENARNYA (spekulasi n-gram aktif seperti server).

Patokan (ditetapkan sebelum diukur):
  1. Identik: untuk seed yang sama, teks dengan pipa == tanpa pipa di SEMUA prompt (kode & teks berulang memicu draf
     n-gram — titik tempat versi awal patch menggeser urutan rng).
  2. Kecepatan: median tok/s dengan pipa tidak lebih rendah dari tanpa pipa (variasi ±1% diabaikan); laporkan selisihnya.

    python3 scripts/cek_pipa_sampling.py --model ~/models/Qwythos-9B-Claude
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from bihaba_serve.daemon import EngineDaemon       # noqa: E402
from bihaba_serve.detector import detect_model     # noqa: E402

PROMPTS = [
    "Write a Python class for a bank account with deposit, withdraw and balance methods, with docstrings.",
    "Tulis daftar 10 tips belajar pemrograman, masing-masing dengan satu kalimat penjelasan.",
    "Write a JSON array of 8 fictional users with id, name, email and city fields.",
    "Explain how a hash map works, then give a short example in JavaScript.",
]


def run_all(info, pipe: bool, max_tokens: int):
    os.environ["BIHABA_PIPE_SAMPLE"] = "1" if pipe else "0"
    d = EngineDaemon(info, ROOT, session_cache=False)
    out = []
    try:
        for p in PROMPTS:
            parts, st = [], {}
            for ev in d.stream_tokens([{"role": "user", "content": p}], temperature=0.7, top_p=0.9, top_k=40,
                                      min_p=0.05, seed=42, max_tokens=max_tokens):
                if "delta" in ev:
                    parts.append(ev["delta"])
                elif "stats" in ev:
                    st = ev["stats"]
                elif "error" in ev:
                    raise SystemExit(ev["error"])
            out.append(("".join(parts), float(st.get("tps") or 0), st.get("tok_per_step")))
    finally:
        d.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="~/models/Qwythos-9B-Claude")
    ap.add_argument("--max-tokens", type=int, default=256)
    a = ap.parse_args()
    info = detect_model(Path(a.model).expanduser())
    print(f"▸ {info.name} ({info.engine}); seed 42, T 0.7, spekulasi aktif (jalur daemon)")
    base = run_all(info, False, a.max_tokens)
    pipe = run_all(info, True, a.max_tokens)
    ok = True
    for i, ((t0, v0, s0), (t1, v1, s1)) in enumerate(zip(base, pipe)):
        same = t0 == t1
        ok &= same
        k = next((j for j in range(min(len(t0), len(t1))) if t0[j] != t1[j]), None)
        print(f"  {'✓' if same else '✗'} prompt {i + 1}: {'identik' if same else f'BEDA mulai karakter {k}'} — "
              f"tanpa pipa {v0:.1f} tok/s (tok/langkah {s0}) · berpipa {v1:.1f} tok/s (tok/langkah {s1})")
    m0, m1 = statistics.median(v for _, v, _ in base), statistics.median(v for _, v, _ in pipe)
    gain = (m1 / m0 - 1) * 100 if m0 else 0.0
    ok &= gain >= -1.0
    print(f"▸ median: tanpa pipa {m0:.1f} → berpipa {m1:.1f} tok/s ({gain:+.1f}%)")
    print("LULUS" if ok else "GAGAL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
