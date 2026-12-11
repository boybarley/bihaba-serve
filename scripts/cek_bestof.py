#!/usr/bin/env python3
"""P6 best-of-k: ukur dulu, putuskan dengan patokan yang ditetapkan SEBELUM angka keluar.

  1. 'fork' (P6): kandidat ke-2.. memakai ulang KV prompt; tanpa fork perilaku lama identik bit.
  2. Cabang paralel (P6b): kandidat paralel ke-m IDENTIK BIT dengan kandidat berurutan ke-m (spekulasi mati, seed sama
     → urutan panggilan rng sama, matvec per baris sama) — di prompt pendek, prompt > 1024 token (attn_split per
     baris), dan dengan kartu (jalur terfusi M = k) bila model punya kartu.
  3. Kecepatan best-of-k: paralel vs berurutan terbaik (spekulasi aktif). Patokan: k=4 ≥ 1.5× lebih cepat.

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

SYS = ("You are a careful senior software engineer. Answer with correct, idiomatic, well-documented code. "
       "Explain trade-offs briefly. ")
USER = "Write a Python function that merges two sorted lists into one sorted list."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="~/models/Bihaba-Modular-1-0.3B-preview-modular")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=96)
    a = ap.parse_args()
    info = detect_model(Path(a.model).expanduser())
    cards = []
    if getattr(info, "cards_dir", None):
        from bihaba_serve import cards as C
        try:
            bank = C.load_bank(info.cards_dir)
            cards = [(c.name, str(c.path), None) for c in bank.cards.values()]
        except Exception as exc:                     # noqa: BLE001
            print(f"  (kartu tidak dipakai: {exc})")
    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'✓' if cond else '✗'} {name}{(' — ' + extra) if extra else ''}")

    def msgs(rep):
        return [{"role": "system", "content": SYS * rep}, {"role": "user", "content": USER}]

    def texts(c):
        return [x.get("text") for x in c]

    def run(dm, m, **kw):          # satu kandidat lewat jalur biasa, TANPA fork (logit token terakhir dari prefill)
        return "".join(ev.get("delta", "") for ev in dm.stream_tokens(m, fork=False, **kw))

    # ── A. spekulasi mati: acuan bit-identik (berurutan) vs cabang paralel ──
    d = EngineDaemon(info, ROOT, session_cache=False, max_spec=0, cards=cards or None)
    try:
        print(f"▸ {info.name}: fork={'ya' if d.can_fork else 'tidak'}, cabang maks {d.max_branches}, step_ms {d.step_ms}")
        if not d.max_branches:
            raise SystemExit("engine ini belum mendukung cabang paralel (jalankan make)")
        d.complete_n(msgs(12), 2, temperature=0.8, seed=1, max_tokens=8)            # pemanasan
        cases = [("prompt pendek", msgs(12), None), ("prompt > 1024 token (attn_split)", msgs(45), None)]
        if cards:
            cases.append((f"kartu {cards[0][0]} (jalur terfusi M = k)", msgs(12), {cards[0][0]: 1.0}))
        for name, m, crd in cases:
            kw = dict(temperature=0.8, max_tokens=a.max_tokens, cards=crd)
            seq = [{"text": run(d, m, seed=11 + i, **kw)} for i in range(a.k)]      # acuan: berurutan, prefill sendiri
            par = d.complete_n(m, a.k, seed=11, **kw)                               # cabang paralel
            same = sum(x == y for x, y in zip(texts(seq), texts(par)))
            check(f"identik bit: {name}", same == a.k and par[0]["stats"].get("branches") == a.k,
                  f"{same}/{a.k} kandidat sama, prompt {par[0]['stats'].get('prompt_tokens')} token")
        g_seq = d.complete_n(msgs(12), 1, temperature=0.0, max_tokens=a.max_tokens)[0]["text"]
        g_par = d.complete_n(msgs(12), 3, temperature=0.0, max_tokens=a.max_tokens)
        check("greedy: semua cabang = jawaban greedy biasa", all(x == g_seq for x in texts(g_par)))
    finally:
        d.close()

    # ── B. kecepatan: paralel vs berurutan terbaik (spekulasi aktif) ──
    d = EngineDaemon(info, ROOT, session_cache=False, cards=cards or None)
    try:
        kw = dict(temperature=0.8, max_tokens=a.max_tokens)
        d.complete_n(msgs(12), 2, seed=1, **dict(kw, max_tokens=8))
        res = {}
        for mode in ("berurutan", "paralel"):
            mb = d.max_branches
            if mode == "berurutan":
                d.max_branches = 0
            ts, toks = [], 0
            for rep in range(3):
                t0 = time.monotonic()
                c = d.complete_n(msgs(12), a.k, seed=100 + rep, **kw)
                ts.append((time.monotonic() - t0) * 1000.0)
                toks += sum(int(x["stats"].get("tokens", 0) or 0) for x in c)
            d.max_branches = mb
            res[mode] = (sorted(ts)[1], toks / 3)
            print(f"  {mode:9s}: best-of-{a.k} median {res[mode][0]:.0f} ms, ±{res[mode][1]:.0f} token/kali")
        sp = res["berurutan"][0] / res["paralel"][0]
        check(f"kecepatan best-of-{a.k} ≥ 1.5×", sp >= 1.5, f"{sp:.2f}× (token per kali: berurutan {res['berurutan'][1]:.0f}, "
              f"paralel {res['paralel'][1]:.0f})")
    finally:
        d.close()
    print("LULUS" if ok else "GAGAL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
