#!/usr/bin/env python3
"""P6 best-of-k: ukur dulu, putuskan dengan patokan yang ditetapkan SEBELUM angka keluar.

  1. Kebenaran 'fork': kandidat ke-2.. memakai ulang KV prompt (reused = panjang prompt − 1); tanpa fork, perilaku
     lama (regenerate prompt sama → prefill penuh, teks greedy identik bit dengan jawaban pertama).
  2. Waktu best-of-4 berurutan: dengan fork vs tanpa fork (prefill ulang tiap kandidat).
  3. Potensi decode paralel dari biaya langkah engine sendiri (step_ms M = 1, 2, 4, 8): ideal_k = k·c1 / c_k.
     Patokan: ideal_4 ≥ 2.0× → decode paralel layak dikerjakan (setelah efisiensi implementasi ±70% masih ≥ 1.4×);
     di bawah itu → jalur berurutan dipertahankan sebagai final.

Jalankan tanpa server lain:  python3 scripts/cek_bestof.py [--model <folder>]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from bihaba_serve.daemon import EngineDaemon       # noqa: E402
from bihaba_serve.detector import detect_model     # noqa: E402

SYSTEM = ("You are a careful senior software engineer. Answer with correct, idiomatic, well-documented code. "
          "Explain trade-offs briefly. ") * 12
USER = "Write a Python function that merges two sorted lists into one sorted list."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="~/models/Bihaba-Modular-1-0.3B-preview-modular")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=96)
    a = ap.parse_args()
    info = detect_model(Path(a.model).expanduser())
    d = EngineDaemon(info, ROOT, session_cache=False)
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}]
    ok = True

    def run(**kw):
        parts, st = [], {}
        for ev in d.stream_tokens(msgs, max_tokens=a.max_tokens, **kw):
            if "delta" in ev:
                parts.append(ev["delta"])
            elif "stats" in ev:
                st = ev["stats"]
            elif "error" in ev:
                raise SystemExit(ev["error"])
        return "".join(parts), st

    def check(name, cond, info=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'✓' if cond else '✗'} {name}{(' — ' + info) if info else ''}")

    try:
        print(f"▸ {info.name} ({info.engine}); fork={'ya' if d.can_fork else 'tidak'}; step_ms {d.step_ms}")
        run(temperature=0.0)                                            # pemanasan
        t1, s1 = run(temperature=0.0)
        n_prompt = int(s1.get("prompt_tokens", 0))
        t2, s2 = run(temperature=0.0)                                   # tanpa fork: perilaku lama
        check("tanpa fork: regenerate greedy identik bit", t1 == t2,
              f"reused {s2.get('reused')} / {n_prompt}, prefill {s2.get('prefill_ms')} ms")
        t3, s3 = run(temperature=0.0, fork=True)
        if d.can_fork:
            check("fork: KV prompt dipakai ulang", int(s3.get("reused", 0)) == n_prompt - 1,
                  f"reused {s3.get('reused')} / {n_prompt}, prefill {s3.get('prefill_ms')} ms "
                  f"(tanpa fork {s2.get('prefill_ms')} ms)")
            print(f"    info: teks greedy dengan fork {'identik' if t3 == t1 else 'BEDA'} dengan jawaban pertama"
                  + ("" if t3 == t1 else " (token terakhir prompt dihitung sebagai decode 1 baris, bukan bagian prefill)"))

        def best_of(fork):
            t0 = time.monotonic()
            c = d.complete_n(msgs, a.k, temperature=0.8, seed=11, max_tokens=a.max_tokens) if fork else \
                [{"text": x[0], "stats": x[1]} for x in (run(temperature=0.8, seed=11 + i) for i in range(a.k))]
            return (time.monotonic() - t0) * 1000.0, c
        ms_nf, c_nf = best_of(False)
        ms_f, c_f = best_of(True)
        toks = sum(int(c["stats"].get("tokens", 0)) for c in c_f)
        print(f"▸ best-of-{a.k} (T 0.8, seed 11..): tanpa fork {ms_nf:.0f} ms · dengan fork {ms_f:.0f} ms "
              f"({toks} token, prefill kandidat: {[c['stats'].get('prefill_ms') for c in c_f]} ms)")
        check(f"{a.k} kandidat berbeda", len({c["text"] for c in c_f}) == a.k,
              f"{len({c['text'] for c in c_f})} unik")
        same = sum(x["text"] == y["text"] for x, y in zip(c_f, c_nf))
        print(f"    info: seed sama, dengan vs tanpa fork: {same}/{a.k} kandidat identik"
              + ("" if same == a.k else " (beda = token terakhir prompt dihitung sebagai decode 1 baris; sampling peka)"))
        if len(d.step_ms) == 4:
            c1, c2, c4, c8 = d.step_ms
            ideal = {2: 2 * c1 / c2, 4: 4 * c1 / c4, 8: 8 * c1 / c8}
            print(f"▸ potensi decode paralel (ideal): k2 {ideal[2]:.2f}× · k4 {ideal[4]:.2f}× · k8 {ideal[8]:.2f}× "
                  f"(c1 {c1:.2f} ms, c4 {c4:.2f} ms, c8 {c8:.2f} ms)")
            print("  KEPUTUSAN: " + ("decode paralel LAYAK dikerjakan (ideal_4 ≥ 2.0×)" if ideal[4] >= 2.0
                                     else "jalur berurutan dipertahankan (ideal_4 < 2.0×)"))
    finally:
        d.close()
    print("LULUS" if ok else "GAGAL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
