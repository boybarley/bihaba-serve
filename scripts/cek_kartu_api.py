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
  8. (bank ≥ 2 kartu, rilis 03b) semua kartu resident, ganti per request: A → B → A → base memberi teks A dan base
     yang sama persis; prefill dan tok/s per mode; komposisi semua kartu α 1 → 200, ditandai EKSPERIMENTAL, deterministik;
     melepas satu kartu tidak mengubah jawaban kartu lain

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
        names = sorted(cards)
        if len(names) >= 2:
            print(f"  ── {len(names)} kartu resident: {', '.join(names)}")
            seq = [None] + names + [names[0], None]          # base → A → B (…) → A → base
            got = {}
            for nm in seq:
                st, js = chat(X, {nm: 1} if nm else None)
                bs = js.get("bihaba_stats", {}) if st == 200 else {}
                label = nm or "base"
                got.setdefault(label, []).append(txt(js) if st == 200 else None)
                print(f"    • {label:12} HTTP {st}, prefill {bs.get('prefill_ms', 0):.1f} ms, decode {bs.get('tps', 0):.0f} tok/s")
            check("ganti kartu per request tanpa reload: teks tiap mode identik saat diulang",
                  all(len(set(v)) == 1 and v[0] is not None for v in got.values()))
            check("tiap kartu mengubah jawaban base", all(got[n][0] != got["base"][0] for n in names))
            comp = {n: 1 for n in names}
            st, c1 = chat(X, comp)
            _, c2 = chat(X, comp)
            good = st == 200 and c1["bihaba_stats"].get("cards_experimental") is True and txt(c1) == txt(c2)
            check("komposisi semua kartu α 1 (EKSPERIMENTAL): 200, ditandai, deterministik", good,
                  f"{c1.get('bihaba_stats', {}).get('tps', 0):.0f} tok/s" if st == 200 else f"HTTP {st}")
            st, _ = call("DELETE", f"/v1/cards/{names[1]}")
            _, a2 = chat(X, {names[0]: 1})
            check(f"lepas {names[1]} → jawaban {names[0]} tetap", st == 200 and txt(a2) == got[names[0]][0])
            call("POST", "/v1/cards/load", {"name": names[1]})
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
