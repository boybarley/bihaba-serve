#!/usr/bin/env python3
"""Decode lewat jalur server (EngineDaemon + engine --daemon, tanpa HTTP) dibanding bench engine.

  python3 scripts/prof_decode_server.py ~/models/Qwen4-35B-A3B-kisi-4bit.kisi4 [--tokens 512]

Empat konfigurasi pada prompt nyata yang sama: spekulasi k7 / mati × greedy / sampling (suhu 0.6, seed tetap).
Tiap konfigurasi: satu pemanasan pendek lalu satu pengukuran. Dilaporkan:
  engine  = token / (ms engine − prefill_ms)   (waktu di dalam engine)
  klien   = token / (token terakhir − token pertama) diterima Python
plus langkah, token per langkah, draf diusulkan/diterima. Server memakai --max-seq 16384, jadi di sini juga.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
from bihaba_serve.daemon import EngineDaemon  # noqa: E402
from bihaba_serve.detector import detect_model  # noqa: E402

PROMPT = "Tulis esai panjang tentang sejarah komputer."


def run(d: EngineDaemon, ids: list, n: int, temp: float) -> dict:
    first = last = None
    st: dict = {}
    for ev in d.stream_prompt_ids(ids, max_tokens=n, temperature=temp, seed=7):
        now = time.monotonic()
        if "stats" in ev:
            st = ev["stats"]
        else:
            first = first or now
            last = now
    tok = int(st.get("tokens", 0))
    dec_ms = float(st.get("ms", 0)) - float(st.get("prefill_ms", 0))
    st["engine_tps"] = tok * 1000.0 / dec_ms if dec_ms > 0 else 0.0
    st["klien_tps"] = (tok - 1) / (last - first) if first and last and last > first else 0.0
    return st


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--tokens", type=int, default=512)
    a = ap.parse_args()
    info = detect_model(Path(a.model).expanduser())
    print(f"▸ model {info.path.name}: engine {info.engine}")
    for spec in (7, 0):
        d = EngineDaemon(info, REPO, enable_thinking=False, max_spec=spec, default_temp=0.0, max_seq=16384,
                         session_cache=False)
        try:
            ids, _ = d.tok.format_chat_with_prefix([{"role": "user", "content": PROMPT}], enable_thinking=False)
            run(d, ids, 32, 0.0)   # pemanasan
            for temp in (0.0, 0.6):
                s = run(d, ids, a.tokens, temp)
                print(f"▸ spek {'k7 ' if spec else 'mati'} | {'greedy  ' if temp == 0 else 'sampling'}: "
                      f"engine {s['engine_tps']:5.1f} tok/s | klien {s['klien_tps']:5.1f} tok/s | "
                      f"{s.get('tokens')} token, {s.get('tok_per_step', 0)} tok/langkah, "
                      f"draf {s.get('proposed', 0)}/{s.get('accepted', 0)} | prefill {float(s.get('prefill_ms', 0)):.0f} ms")
        finally:
            d.close()
    print("▸ pembanding: bench engine 'Live Decode Bench' (greedy, tanpa server) ±72 tok/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
