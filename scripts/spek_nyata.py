#!/usr/bin/env python3
"""Spekulasi n-gram pada teks nyata: greedy biasa vs spekulatif, jalur daemon yang sama dengan server.

  python3 scripts/spek_nyata.py ~/models/Qwen4-35B-A3B-4bit [model lain ...] [--n 256] [--ronde 2]

`bench` mengukur spekulasi dengan prompt sintetis berulang — kasus terbaik n-gram. Skrip ini memakai prompt
sehari-hari: prosa, chat, kode, menulis ulang teks yang diberikan, ekstraksi JSON, dan revisi kode (dua giliran).
Untuk tiap prompt: tok/s greedy (--spec 0) dan spekulatif (--spec 7), token per langkah, rasio draft diterima,
dan cek lossless (teks spekulatif harus identik dengan greedy). Waktu yang dilaporkan adalah decode (tps engine),
ronde terbaik dari --ronde.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
from bihaba_serve.daemon import EngineDaemon, default_prefill_chunk, engine_env, find_engine_binary  # noqa: E402
from bihaba_serve.detector import detect_model  # noqa: E402

TEKS = ("Pelabuhan Ulee Lheue di Banda Aceh menjadi titik penyeberangan utama menuju Pulau Weh. Setiap hari, kapal "
        "cepat dan kapal lambat berangkat beberapa kali, tergantung cuaca dan musim. Pada akhir pekan dan hari libur, "
        "antrean penumpang bisa sangat panjang sehingga pengunjung disarankan datang lebih awal dan membeli tiket "
        "secara daring bila tersedia. Perjalanan dengan kapal cepat memakan waktu sekitar 45 menit, sedangkan kapal "
        "lambat sekitar dua jam, tetapi kapal lambat dapat mengangkut kendaraan.")

KODE = '''def hitung(data):
    hasil = {}
    for baris in data:
        k = baris["kategori"]
        if k not in hasil:
            hasil[k] = 0
        hasil[k] = hasil[k] + baris["jumlah"]
    return hasil'''

PROMPTS = [
    ("prosa", [{"role": "user", "content": "Tuliskan cerita pendek tentang seorang anak yang belajar berenang di "
                                            "pantai Lampuuk bersama kakeknya."}]),
    ("chat", [{"role": "user", "content": "Bagaimana cara mulai menabung kalau gaji pas-pasan? Beri langkah konkret."}]),
    ("kode", [{"role": "user", "content": "Write a Python function that validates an Indonesian phone number "
                                           "(formats +62, 62, or 08), with type hints, a docstring, and unit tests "
                                           "using pytest."}]),
    ("tulis-ulang", [{"role": "user", "content": "Tulis ulang teks berikut dengan bahasa yang lebih formal, tanpa "
                                                  "mengubah isinya:\n\n" + TEKS}]),
    ("json", [{"role": "user", "content": "Ekstrak informasi dari teks berikut menjadi JSON dengan kunci: lokasi, "
                                           "tujuan, jenis_kapal (daftar objek dengan nama dan durasi), saran. Teks:\n\n"
                                           + TEKS}]),
    ("revisi-kode", [{"role": "user", "content": "Perbaiki dan rapikan fungsi ini, tambahkan type hints dan "
                                                  "docstring:\n\n```python\n" + KODE + "\n```"},
                     {"role": "assistant", "content": "Tentu. Berikut versi yang lebih rapi:\n\n```python\nfrom collections "
                                                      "import defaultdict\n\n\ndef hitung(data: list[dict]) -> dict[str, float]:"
                                                      "\n    \"\"\"Menjumlahkan nilai per kategori.\"\"\"\n    hasil: dict[str, "
                                                      "float] = defaultdict(float)\n    for baris in data:\n        hasil["
                                                      "baris[\"kategori\"]] += baris[\"jumlah\"]\n    return dict(hasil)\n```"},
                     {"role": "user", "content": "Bagus. Sekarang tambahkan parameter opsional untuk memfilter tanggal "
                                                  "mulai dan akhir (kunci \"tanggal\" berformat YYYY-MM-DD), lalu tulis "
                                                  "ulang seluruh fungsinya."}]),
]


def jalankan(d: EngineDaemon, msgs: list[dict], n: int) -> tuple[str, dict]:
    text, st = [], {}
    for ev in d.stream_tokens(msgs, max_tokens=n, temperature=0.0):
        if "delta" in ev:
            text.append(ev["delta"])
        elif "error" in ev:
            raise RuntimeError(ev["error"])
        elif ev.get("done"):
            st = dict(ev.get("stats", {}))
            st["raw_ids"] = list(ev.get("raw_ids") or [])
    return "".join(text), st


def diagnosa(info, d_tok, msgs, g_ids, s_ids, top_k: int, nama: str) -> str:
    """Titik cabang pertama greedy vs spekulatif, lalu top-5 logit greedy (decode M=1) di titik itu lewat --ids-gen."""
    k = next((i for i, (a, b) in enumerate(zip(g_ids, s_ids)) if a != b), min(len(g_ids), len(s_ids)))
    prompt, _ = d_tok.format_chat_with_prefix(msgs, enable_thinking=False)
    binp = find_engine_binary(info.engine, REPO)
    with tempfile.TemporaryDirectory() as td:
        pf, t5 = Path(td) / "ids.txt", Path(td) / "top5.txt"
        pf.write_text(" ".join(map(str, prompt)))
        cmd = [str(binp), str(info.path), "--ids-gen", str(pf), str(k + 1), str(t5),
               "--prefill-chunk", str(default_prefill_chunk(info)), "--max-seq", "8192"]
        if top_k:
            cmd += ["--top-k", str(top_k)]
        out = subprocess.run(cmd, capture_output=True, text=True, env=engine_env(binp)).stdout
        rows = t5.read_text().splitlines() if t5.exists() else []
    ids_line = next((l for l in out.splitlines() if l.startswith("▸ ids-gen ids:")), "")
    gen = [int(x) for x in ids_line.split(":", 1)[1].split()] if ids_line else []
    sama = sum(1 for a, b in zip(gen, g_ids[:k + 1]) if a == b)
    if len(rows) <= k:
        return f"cabang di token {k}; top-5 tidak terbaca (ids-gen: {len(rows)} baris)"
    f = rows[k].split()
    top = [(int(f[2 * j]), float(f[2 * j + 1])) for j in range(5)]
    sid = s_ids[k] if k < len(s_ids) else None
    rank = next((j + 1 for j, (t, _) in enumerate(top) if t == sid), None)
    gap = top[0][1] - (dict(top).get(sid, float("nan")))
    Path(f"/tmp/spek_beda_{info.name}_{nama}.json").write_text(json.dumps(
        {"prompt": prompt, "greedy": g_ids, "spek": s_ids, "cabang": k, "top5": top}))
    return (f"cabang di token {k}: greedy {g_ids[k]} vs spek {sid} | ids-gen ulang greedy {sama}/{k + 1} sama | "
            f"top-5 M=1: " + ", ".join(f"{t}:{v:.3f}" for t, v in top)
            + (f" | spek = peringkat {rank}, selisih logit {gap:.3f}" if rank else " | spek di luar top-5 (BUG?)"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--ronde", type=int, default=2)
    ap.add_argument("--top-k", type=int, default=0)
    a = ap.parse_args()
    for mp in a.models:
        info = detect_model(mp)
        print(f"\n■ {info.name}  ({a.n} token per jawaban, ronde terbaik dari {a.ronde})")
        hasil, tok = {}, None
        for spec in (0, 7):
            d = EngineDaemon(info, REPO, session_cache=False, top_k_moe=a.top_k, max_spec=spec, max_seq=8192,
                             default_temp=0.0)
            tok = d.tok
            try:
                jalankan(d, PROMPTS[1][1], 32)   # pemanasan
                for nama, msgs in PROMPTS:
                    best = None
                    for _ in range(a.ronde):
                        t, st = jalankan(d, msgs, a.n)
                        if best is None or (st.get("tps") or 0) > (best[1].get("tps") or 0):
                            best = (t, st)
                    hasil[(nama, spec)] = best
            finally:
                d.close()
        print(f"   {'prompt':<12} {'greedy':>8} {'spek':>8} {'kali':>6} {'tok/langkah':>12} {'diterima':>9}  lossless")
        rasio = []
        for nama, _ in PROMPTS:
            (tg, sg), (ts, ss) = hasil[(nama, 0)], hasil[(nama, 7)]
            g, s = sg.get("tps") or 0.0, ss.get("tps") or 0.0
            prop, acc = ss.get("proposed") or 0, ss.get("accepted") or 0
            r = s / g if g else 0.0
            rasio.append(r)
            print(f"   {nama:<12} {g:8.1f} {s:8.1f} {r:5.2f}× {ss.get('tok_per_step') or 0:12.2f} "
                  f"{(100.0 * acc / prop) if prop else 0:8.0f}%  {'identik ✓' if tg == ts else 'BERBEDA ✗'}")
        print(f"   median kali: {statistics.median(rasio):.2f}× | rentang {min(rasio):.2f}–{max(rasio):.2f}×")
        for nama, msgs in PROMPTS:
            (tg, sg), (ts, ss) = hasil[(nama, 0)], hasil[(nama, 7)]
            if tg != ts:
                print(f"   ▸ diagnosis {nama}: " + diagnosa(info, tok, msgs, sg["raw_ids"], ss["raw_ids"], a.top_k, nama))
    return 0


if __name__ == "__main__":
    sys.exit(main())
