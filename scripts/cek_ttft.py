#!/usr/bin/env python3
"""Ukur TTFT (waktu ke token pertama) per skenario di server yang sedang berjalan — dasar keputusan "prefill saat
mengetik": berapa yang sebenarnya bisa dihemat? (stdlib saja)

  python3 scripts/cek_ttft.py [--url http://127.0.0.1:8090] [--key …] [--panjang 1000,2000,4000]

Skenario dalam SATU percakapan (seperti di Web Console):
  1. pesan pertama pendek             2. lanjutan pendek (session cache: hanya pesan baru yang di-prefill)
  3. lanjutan berisi teks tempelan N token (± --panjang) + pertanyaan
Dicetak: TTFT di klien, prefill engine (ms, token, tok/s), token yang dipakai ulang dari cache, dan porsi prefill dari
TTFT — porsi itulah batas atas yang bisa dihemat prefill saat mengetik.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request

PARAGRAF = ("Pada tahun {n}, koperasi nelayan di pesisir Sabang mencatat hasil tangkapan sebanyak {m} ton ikan tongkol, "
            "naik dari tahun sebelumnya karena cuaca yang lebih bersahabat dan perbaikan {k} kapal motor. Para pengurus "
            "membagi keuntungan kepada {j} anggota, menyisihkan dana untuk perawatan dermaga, dan membuka kelas "
            "pembukuan sederhana bagi istri nelayan setiap hari Kamis. ")


def tempelan(n_tok: int) -> str:
    out, i = [], 0
    while len(" ".join(out)) < n_tok * 4.2:          # ±4 karakter per token untuk teks Indonesia
        out.append(PARAGRAF.format(n=1990 + i, m=120 + 7 * i, k=3 + i % 9, j=40 + 3 * i))
        i += 1
    return "".join(out)


def stream(url, key, messages, max_tokens=8):
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True}
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = f"Bearer {key}"
    r = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers=h)
    t0, ttft, text, st = time.monotonic(), None, "", {}
    with urllib.request.urlopen(r, timeout=600) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            j = json.loads(line[6:])
            if "error" in j:
                sys.exit(f"✗ {j['error']}")
            d = j["choices"][0]["delta"].get("content")
            if d:
                ttft = ttft or time.monotonic()
                text += d
            if j.get("bihaba_stats"):
                st = j["bihaba_stats"]
    return (ttft - t0) * 1000 if ttft else None, text, st


def pageins() -> int | None:
    """Penghitung page-in macOS (vm_stat): halaman yang dibaca ulang dari disk — naik bila bobot model sempat dikeluarkan."""
    import re
    import subprocess
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"Pageins:\s+(\d+)", out)
    return int(m.group(1)) if m else None


def page_size() -> int:
    try:
        return os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError):
        return 16384


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--key", default=os.environ.get("BIHABA_API_KEY"))
    ap.add_argument("--panjang", default="1000,2000,4000")
    ap.add_argument("--awal", action="store_true", help="uji pembeda TTFT percakapan baru (0a–0e) sebelum skenario biasa")
    ap.add_argument("--idle", default=None, help="mis. 0,10,30,90: diam N detik lalu satu pesan baru pendek; dicetak TTFT "
                                                 "dan page-in macOS selama request (beda: bobot dibaca ulang vs GPU)")
    a = ap.parse_args()
    rows = []
    if a.idle:
        q = [{"role": "user", "content": "Halo, siapa kamu? Jawab satu kalimat."}]
        stream(a.url, a.key, q)                                          # titik awal hangat
        print(f"{'diam':>6} {'TTFT':>8} {'prefill':>8} {'page-in':>9} {'dibaca ulang':>13}")
        for w in [float(x) for x in a.idle.split(",") if x.strip()]:
            time.sleep(w)
            p0 = pageins()
            ttft, _, st = stream(a.url, a.key, q)
            p1 = pageins()
            dp = (p1 - p0) if p0 is not None and p1 is not None else None
            mb = f"{dp * page_size() / 1e6:.0f} MB" if dp is not None else "—"
            print(f"{w:5.0f}s {ttft or 0:7.0f}ms {st.get('prefill_ms', 0):7.0f}ms {dp if dp is not None else '—':>9} {mb:>13}")
        return

    def run(label, msgs, max_tokens=8):
        ttft, text, st = stream(a.url, a.key, msgs, max_tokens)
        pf, n_in, reused = st.get("prefill_ms"), st.get("prompt_tokens") or st.get("prompt_toks"), st.get("reused", 0)
        n_pf = (n_in or 0) - (reused or 0)
        rows.append((label, ttft, pf, n_in, reused, n_pf))
        return text

    if a.awal:   # pembeda: percakapan BARU selalu lambat, atau hanya setelah percakapan lain / panjang?
        q = [{"role": "user", "content": "Halo, siapa kamu? Jawab satu kalimat."}]
        run("0a. baru: pendek", q, 8)
        run("0b. baru: pendek, diulang", q, 8)
        run("0c. baru: pendek, teks lain", [{"role": "user", "content": "Apa warna daun? Satu kata saja."}], 8)
        run("0d. baru: ±300 token", [{"role": "user", "content": tempelan(300) + "\n\nRingkas."}], 8)
        run("0e. baru: pendek lagi", q, 8)
    conv = [{"role": "user", "content": "Halo, siapa kamu? Jawab satu kalimat."}]
    a1 = run("1. pesan pertama pendek", conv, 48)
    conv += [{"role": "assistant", "content": a1}, {"role": "user", "content": "Sebutkan satu buah berwarna kuning."}]
    a2 = run("2. lanjutan pendek", conv, 24)
    conv += [{"role": "assistant", "content": a2}]
    for n in [int(x) for x in a.panjang.split(",") if x.strip()]:
        msgs = conv + [{"role": "user", "content": tempelan(n) + "\n\nRingkas teks di atas dalam satu kalimat."}]
        run(f"3. tempel ±{n} token", msgs)

    print(f"\n{'Skenario':26} {'TTFT':>9} {'prefill':>9} {'token':>7} {'dipakai':>8} {'diprefill':>10} {'tok/s':>7} {'porsi':>6}")
    for label, ttft, pf, n_in, reused, n_pf in rows:
        tps = f"{n_pf / pf * 1000:.0f}" if pf and n_pf > 0 else "—"
        share = f"{pf / ttft * 100:.0f}%" if pf and ttft else "—"
        print(f"{label:26} {ttft or 0:8.0f}ms {pf or 0:8.0f}ms {n_in or 0:7} {reused or 0:8} {n_pf:10} {tps:>7} {share:>6}")
    print("\nporsi = prefill / TTFT: batas atas yang bisa dihemat prefill saat mengetik (sisanya decode token pertama, "
          "tokenisasi, HTTP).")


if __name__ == "__main__":
    main()
