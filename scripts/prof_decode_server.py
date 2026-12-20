#!/usr/bin/env python3
"""Decode lewat jalur server (EngineDaemon + engine --daemon, tanpa HTTP) dibanding bench engine.

  python3 scripts/prof_decode_server.py ~/models/Qwen4-35B-A3B-kisi-4bit.kisi4 [--tokens 512]

Satu proses engine (--max-seq 16384 seperti server), prompt nyata yang sama, permintaan diselang-seling
(spekulasi k7 / mati per permintaan × greedy / sampling suhu 0.6 seed tetap, dua putaran) → urutan dan suhu GPU
tidak berat sebelah. Per permintaan (angka engine):
  tok/s        = token / waktu decode
  GPU/langkah  = rata-rata durasi command buffer
  CPU/langkah  = rata-rata waktu encode
  celah        = (waktu decode − GPU − encode) / langkah: GPU menganggur menunggu CPU (baca token, sampling, cetak)
  klien        = kecepatan teks sampai di Python
Pembanding: bench engine 'Live Decode Bench' ±72 tok/s ≈ 13.9 ms per token.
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


def run(d: EngineDaemon, ids: list, n: int, temp: float, spec: int) -> dict:
    orig = d._payload

    def payload(*a, **k):
        p, err = orig(*a, **k)
        if p:
            p = dict(p, max_spec=spec)
        return p, err
    d._payload = payload
    first = last = None
    st: dict = {}
    try:
        for ev in d.stream_prompt_ids(ids, max_tokens=n, temperature=temp, seed=7):
            now = time.monotonic()
            if "stats" in ev:
                st = ev["stats"]
            elif ev.get("delta"):
                first = first or now
                last = now
    finally:
        d._payload = orig
    tok, ms = int(st.get("tokens", 0)), float(st.get("ms", 0))
    steps = max(1, int(st.get("steps", 0) or 0))
    gpu, enc = float(st.get("gpu_ms", 0)), float(st.get("enc_ms", 0))
    st["tps"] = tok * 1000.0 / ms if ms > 0 else 0.0
    st["gpu_l"], st["enc_l"] = gpu / steps, enc / steps
    st["celah_l"] = (ms - gpu - enc) / steps
    st["klien"] = (tok - 1) / (last - first) if first and last and last > first else 0.0
    return st


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--jeda", type=float, default=0.0, help="detik menunggu setelah engine siap (prefetch bobot)")
    a = ap.parse_args()
    info = detect_model(Path(a.model).expanduser())
    print(f"▸ model {info.path.name}: engine {info.engine}")
    d = EngineDaemon(info, REPO, enable_thinking=False, max_spec=7, default_temp=0.0, max_seq=16384, session_cache=False)
    try:
        ids, _ = d.tok.format_chat_with_prefix([{"role": "user", "content": PROMPT}], enable_thinking=False)
        if a.jeda > 0:
            time.sleep(a.jeda)
        run(d, ids, 32, 0.0, 0)   # pemanasan
        if "gpu_ms" not in run(d, ids, 8, 0.0, 0):
            print("✗ engine belum melaporkan gpu_ms — jalankan make dulu")
            return 1
        for putaran in (1, 2):
            for temp in (0.0, 0.6):
                for spec in (7, 0):
                    s = run(d, ids, a.tokens, temp, spec)
                    print(f"▸ #{putaran} spek {'k7 ' if spec else 'mati'} | {'greedy  ' if temp == 0 else 'sampling'}: "
                          f"{s['tps']:5.1f} tok/s | GPU {s['gpu_l']:5.2f} | CPU {s['enc_l']:4.2f} | celah {s['celah_l']:5.2f} "
                          f"ms/langkah | {s.get('tok_per_step', 0)} tok/langkah, draf {s.get('proposed', 0)}/{s.get('accepted', 0)} "
                          f"| klien {s['klien']:5.1f}")
    finally:
        d.close()
    print("▸ pembanding: bench engine 'Live Decode Bench' (greedy, tanpa server) ±72 tok/s ≈ 13.9 ms/token")
    return 0


if __name__ == "__main__":
    sys.exit(main())
