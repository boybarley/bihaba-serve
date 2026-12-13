#!/usr/bin/env python3
"""Bandingkan token prompt server dengan "ids" golden, token demi token (permintaan lab Bihaba Modular).

Untuk tiap prompt golden: format_messages([{"role":"user","content": text}], enable_thinking=False) — template
server, sumber kebenaran — ditokenisasi dengan tokenizer base yang sama dengan server (jalur format_chat_with_prefix
yang dipakai /v1/chat/completions), lalu dibandingkan dengan "ids" golden. Laporan: IDENTIK, atau posisi pertama yang
berbeda + token server vs golden di posisi itu (id dan teksnya). Template server TIDAK diubah.

    python3 scripts/cek_template.py [--modular <folder>] [--golden <folder golden>]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from bihaba_serve.detector import detect_model        # noqa: E402
from bihaba_serve.templates import format_messages    # noqa: E402
from bihaba_serve.tokenizer import ResilientTokenizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modular", default="~/models/Bihaba-Modular-1-0.3B-preview-modular")
    ap.add_argument("--golden", default=None)
    a = ap.parse_args()
    root = Path(a.modular).expanduser()
    info = detect_model(root)
    gdirs = [Path(a.golden).expanduser()] if a.golden else sorted((root / "golden").glob("golden-*"))
    tok = ResilientTokenizer(str(info.path), template=info.template)
    show = lambda ids: " ".join(f"{t}:{tok.decode([t])!r}" for t in ids)   # noqa: E731
    semua_ok = True
    for gdir in gdirs:
        semua_ok &= cek_satu(gdir, info, tok, show)
    print("LULUS — token prompt server IDENTIK dengan golden" if semua_ok else "GAGAL")
    sys.exit(0 if semua_ok else 1)


def cek_satu(gdir, info, tok, show) -> bool:
    g = json.loads((gdir / "golden.json").read_text())
    ok = True
    tk = g.get("template_kwargs")
    if tk is not None and tk.get("enable_thinking") is not False:
        print(f"  ✗ {gdir.name}: template_kwargs {tk} — server memakai enable_thinking=False")
        ok = False
    print(f"▸ {info.name}: template server '{info.template}', enable_thinking=False; golden {gdir.name}"
          f" (template_kwargs {tk if tk is not None else 'tidak dicatat'})")
    for p in g["prompts"]:
        msgs = [{"role": "user", "content": p["text"]}]
        pre, tail = format_messages(msgs, template=info.template, enable_thinking=False)
        txt_ids = tok.encode_raw(pre + tail)                                    # format_messages → token
        srv_ids, _ = tok.format_chat_with_prefix(msgs, enable_thinking=False)   # jalur server sebenarnya
        gold = list(p["ids"])
        same_path = "sama" if txt_ids == srv_ids else "BEDA (format_messages vs format_chat_with_prefix!)"
        if srv_ids == gold:
            print(f"  ✓ {p['id']}: IDENTIK ({len(gold)} token); format_messages vs jalur server: {same_path}")
            continue
        ok = False
        i = next((k for k in range(min(len(srv_ids), len(gold))) if srv_ids[k] != gold[k]), min(len(srv_ids), len(gold)))
        print(f"  {p['id']}: BEDA di posisi {i} (server {len(srv_ids)} token, golden {len(gold)} token); "
              f"format_messages vs jalur server: {same_path}")
        print(f"      server[{i}:] = {show(srv_ids[i:i + 8])}")
        print(f"      golden[{i}:] = {show(gold[i:i + 8]) or '(habis — golden berakhir di sini)'}")
        if srv_ids[:len(gold)] == gold:
            print(f"      → golden adalah AWALAN token server; server menambah {len(srv_ids) - len(gold)} token di belakang")

    return ok


if __name__ == "__main__":
    main()
