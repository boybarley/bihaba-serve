#!/usr/bin/env python3
"""Uji checkpoint percakapan di SSD (qwen35, BIHABA_CKPT_DIR) di skenario yang memang memakainya.

Checkpoint per pesan hanya diambil di titik GRID (kelipatan chunk 2048 dari awal prefill jalur penuh) supaya restore
identik bit dengan prefill penuh, plus snapshot AKHIR GILIRAN. Skenario cek_ttft (tempelan sebagai pesan ke-3, prefill
mulai di token 66) tidak sejajar grid → tidak membuat checkpoint sama sekali. Di sini:

  fase tulis  (server dengan BIHABA_CKPT_DIR, folder boleh kosong):
     A1  percakapan BARU, dokumen ±8000 token sebagai pesan pertama   → checkpoint grid ditulis ke disk
     A2  lanjutan: tanya satu hal tentang dokumen                      → snapshot akhir giliran A1 ditulis
  (matikan server, nyalakan lagi dengan env yang sama)
  fase baca:
     B2  lanjutan A2 persis (riwayat di-render ulang dari teks)        → snapshot akhir giliran dari disk, bila
                                                                          render ulang cocok token demi token
     B1  dokumen yang sama di percakapan baru                          → checkpoint grid dari disk

Patokan (ditetapkan sebelum diukur): jawaban fase baca IDENTIK dengan fase tulis (restore = salinan byte);
B1 memakai ulang ≥ 6144 token dan TTFT-nya < separuh A1; B2 ≤ 1 s (ideal) — bila B2 hanya memakai grid, dilaporkan
apa adanya (batas yang dicatat penulis patch: riwayat yang di-render ulang bisa beda dari token hasil model).

    python3 scripts/cek_ckpt_disk.py --fase tulis      # lalu restart server
    python3 scripts/cek_ckpt_disk.py --fase baca
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cek_ttft import stream, tempelan    # noqa: E402

STATE = Path(os.path.expanduser("~/.bihaba/cek_ckpt_disk.json"))
Q1 = "\n\nRingkas teks di atas dalam satu kalimat."
Q2 = "Tahun berapa yang pertama kali disebut? Jawab angkanya saja."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fase", choices=["tulis", "baca"], required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--key", default=os.environ.get("BIHABA_API_KEY"))
    ap.add_argument("--panjang", type=int, default=8000)
    a = ap.parse_args()
    a1_msgs = [{"role": "user", "content": tempelan(a.panjang) + Q1}]

    def row(label, msgs, mt):
        ttft, text, st = stream(a.url, a.key, msgs, mt)
        n = st.get("prompt_tokens") or st.get("prompt_toks") or 0
        r = st.get("reused", 0) or 0
        print(f"  {label:44s} TTFT {ttft or 0:8.0f} ms · prompt {n:5d} · dipakai {r:5d} · diprefill {n - r:5d}")
        return text, ttft or 0, r

    if a.fase == "tulis":
        print("▸ fase tulis")
        a1, t1, _ = row("A1 dokumen sebagai pesan pertama", a1_msgs, 32)
        a2_msgs = a1_msgs + [{"role": "assistant", "content": a1}, {"role": "user", "content": Q2}]
        a2, _, _ = row("A2 lanjutan", a2_msgs, 8)
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps({"a1": a1, "a2": a2, "ttft_a1": t1, "panjang": a.panjang}))
        print(f"▸ tersimpan: {STATE}. Sekarang matikan server, nyalakan lagi dengan env yang sama, lalu --fase baca.")
        return

    s = json.loads(STATE.read_text())
    if s.get("panjang") != a.panjang:
        sys.exit("✗ --panjang harus sama dengan fase tulis")
    print("▸ fase baca (setelah restart)")
    a2_msgs = a1_msgs + [{"role": "assistant", "content": s["a1"]}, {"role": "user", "content": Q2}]
    b2, tb2, rb2 = row("B2 lanjutan percakapan lama (akhir giliran)", a2_msgs, 8)
    b1, tb1, rb1 = row("B1 dokumen sama, percakapan baru (grid)", a1_msgs, 32)
    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'✓' if cond else '✗'} {name}{(' — ' + extra) if extra else ''}")

    check("jawaban identik dengan fase tulis", b1 == s["a1"] and b2 == s["a2"])
    check("B1 memakai checkpoint grid dari disk", rb1 >= 6144 and tb1 < s["ttft_a1"] / 2,
          f"dipakai {rb1}, TTFT {tb1:.0f} ms vs dingin {s['ttft_a1']:.0f} ms")
    if tb2 <= 1000:
        print(f"  ✓ B2 ≤ 1 s — snapshot akhir giliran dipakai (dipakai {rb2})")
    else:
        print(f"  • B2 {tb2:.0f} ms, dipakai {rb2}: snapshot akhir giliran TIDAK cocok setelah render ulang "
              f"(hanya grid) — batas yang memang dicatat penulis patch; dicatat, bukan GAGAL")
    print("LULUS" if ok else "GAGAL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
