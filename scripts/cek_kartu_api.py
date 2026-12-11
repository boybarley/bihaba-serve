#!/usr/bin/env python3
"""Uji end-to-end API kartu Bihaba Modular (P5) di model asli: server dinyalakan sendiri (port sendiri), lalu

  1. GET /v1/cards: kartu bank termuat, base_hash cocok
  2. alias model 'X+coding' == field cards {"coding": 1} (jalur engine sama → teks harus identik)
  3. bongkar pasang: base → kartu → base memberi teks base yang sama; kartu mengubah jawaban
  4. bihaba_stats memuat kartu + mode; /v1/models memuat alias
  5. keamanan: nama kartu '../x' → 400; kartu tidak termuat → 400 sebelum antre
  6. lepas → alias ditolak; muat lagi → jalan lagi
  7. varian lebur: '@merged' aktif, jawaban dibandingkan dengan runtime (beda kecil di posisi nyaris seri wajar);
     lepas lebur → base kembali identik

Jalankan tanpa server lain di port yang sama:  python3 scripts/cek_kartu_api.py [--modular <folder>]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPT = "Write a Python function that checks whether a string is a palindrome."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modular", default="~/models/Bihaba-Modular-1-0.3B-preview-modular")
    ap.add_argument("--port", type=int, default=8097)
    a = ap.parse_args()
    mdir = Path(a.modular).expanduser()
    X = mdir.name
    base = f"http://127.0.0.1:{a.port}"
    env = dict(os.environ, PYTHONPATH=str(ROOT / "python"))
    log = open("/tmp/cek_kartu_api.log", "w")
    srv = subprocess.Popen([sys.executable, "-m", "bihaba_serve.cli", "serve", "--model", str(mdir), "--port", str(a.port)],
                           cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    ok = True

    def call(method, path, body=None):
        r = urllib.request.Request(base + path, method=method, data=json.dumps(body).encode() if body is not None else None)
        try:
            with urllib.request.urlopen(r, timeout=120) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def chat(model=None, cards=None, max_tokens=48):
        body = {"messages": [{"role": "user", "content": PROMPT}], "temperature": 0, "max_tokens": max_tokens}
        if model:
            body["model"] = model
        if cards is not None:
            body["cards"] = cards
        return call("POST", "/v1/chat/completions", body)

    def check(name, cond, info=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'✓' if cond else '✗'} {name}{(' — ' + info) if info else ''}")

    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(base + "/health", timeout=1)
                break
            except Exception:
                if srv.poll() is not None:
                    raise SystemExit("server berhenti — lihat /tmp/cek_kartu_api.log")
                time.sleep(0.1)
        print(f"▸ server {X} di :{a.port}")

        st, js = call("GET", "/v1/cards")
        cards = {c["id"]: c for c in js.get("data", [])}
        check("GET /v1/cards", st == 200 and cards and all(c["loaded"] and c["base_ok"] for c in cards.values()),
              ", ".join(f"{k} rank {c['rank']} layer {c['layers']}" for k, c in cards.items()))
        card = "coding" if "coding" in cards else next(iter(cards))

        txt = lambda js: js["choices"][0]["message"]["content"]   # noqa: E731
        _, b1 = chat(X)
        st, r1 = chat(f"{X}+{card}")
        check(f"alias {X}+{card}", st == 200 and r1["bihaba_stats"].get("card_mode") == "runtime",
              f"{r1['bihaba_stats'].get('tps', 0):.0f} tok/s")
        _, r2 = chat(X, {card: 1})
        check("alias == field cards (teks identik)", txt(r1) == txt(r2))
        _, b2 = chat(X)
        check("base → kartu → base: teks base identik", txt(b1) == txt(b2))
        check("kartu mengubah jawaban", txt(b1) != txt(r1), "sama persis dengan base" if txt(b1) == txt(r1) else "")
        st, js = call("GET", "/v1/models")
        check("/v1/models memuat alias", f"{X}+{card}" in [m["id"] for m in js["data"]])

        st, _ = call("POST", "/v1/cards/load", {"name": "../" + card})
        check("muat '../kartu' → 400", st == 400)
        st, js = chat(X, {"tidak-ada": 1})
        check("kartu tidak termuat → 400", st == 400, js.get("error", {}).get("message", "")[:70])

        st, _ = call("DELETE", f"/v1/cards/{card}")
        st2, _ = chat(f"{X}+{card}")
        check("lepas kartu → alias ditolak", st == 200 and st2 == 400)
        st, _ = call("POST", "/v1/cards/load", {"name": card})
        st2, r3 = chat(f"{X}+{card}")
        check("muat lagi → teks sama seperti sebelum dilepas", st == 200 and st2 == 200 and txt(r3) == txt(r1))

        t0 = time.monotonic()
        st, js = call("POST", "/v1/cards/merge", {"name": card, "alpha": 1})
        check("lebur (varian terpisah)", st == 200, f"{js.get('model')} dalam {(time.monotonic() - t0) * 1000:.0f} ms")
        st, m1 = chat(f"{X}+{card}@merged")
        if st != 200:
            check("varian lebur menjawab", False, f"HTTP {st}: {m1.get('error', {}).get('message', m1)}")
        else:
            same = txt(m1) == txt(r1)
            check("varian lebur menjawab", m1["bihaba_stats"].get("card_mode") == "merged",
                  f"{m1['bihaba_stats'].get('tps', 0):.0f} tok/s; teks {'identik' if same else 'beda'} dengan runtime"
                  + ("" if same else " (wajar bila di posisi nyaris seri — cek_kartu memeriksanya dengan margin)"))
        _, b3 = chat(X)
        check("base diminta saat lebur aktif → base asli (bukan lebur)", txt(b3) == txt(b1))
        st, _ = call("POST", "/v1/cards/unmerge", {})
        _, b4 = chat(X)
        check("lepas lebur → base identik", st == 200 and txt(b4) == txt(b1))
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv.kill()
    print("LULUS" if ok else "GAGAL (log server: /tmp/cek_kartu_api.log)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
