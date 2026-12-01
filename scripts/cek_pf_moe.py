#!/usr/bin/env python3
"""Flash attention prefill pada MoE: bandingkan jawaban chat panjang kernel lama vs flash (kebijakan B langkah 3).

  python3 scripts/cek_pf_moe.py ~/models/Bihaba-bagus-pakai [--top-k 4]

Dokumen panjang (±4000 token, di atas ambang flash 2048) + beberapa pertanyaan, greedy, mode non-thinking.
Engine dijalankan dua kali: BIHABA_PF_FLASH=0 (kernel lama) dan =1 (flash). Ditampilkan: identik / titik beda
pertama, waktu prefill, dan kedua jawaban untuk dinilai manusia. Pada MoE perbedaan kecil attention bisa menggeser
routing top-8 (Δlogit 0.6–0.7, §27), jadi teks yang berbeda BUKAN otomatis salah — yang dinilai: benar dan masuk akal.
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from bihaba_serve.daemon import EngineDaemon  # noqa: E402
from bihaba_serve.detector import detect_model  # noqa: E402

QUESTIONS = [
    "Apa nama proyek ini dan untuk perangkat apa?",
    "Sebutkan dua kernel Metal yang dibahas dan fungsinya masing-masing.",
    "Apa itu prefill dan mengapa chunk 512 dipakai?",
]


def run(d, messages, n):
    text, stats = [], {}
    for ev in d.stream_tokens(messages, max_tokens=n, temperature=0.0):
        if "error" in ev:
            raise SystemExit(f"error: {ev['error']}")
        if "delta" in ev:
            text.append(ev["delta"])
        if ev.get("done"):
            stats = ev["stats"]
    return "".join(text), stats


def jalan(info, flash: bool, extra: dict, n: int):
    os.environ["BIHABA_PF_FLASH"] = "1" if flash else "0"
    d = EngineDaemon(info, REPO, enable_thinking=False, **extra)
    hasil = []
    try:
        doc = (REPO / "docs" / "CATATAN_TEKNIS.md").read_text()[:15000]   # ±4000 token; definisi kebijakan B ada di §24 (di luar potongan)
        for q in QUESTIONS:
            msgs = [{"role": "user", "content": "Baca catatan teknis berikut.\n\n" + doc + "\n\n" + q}]
            hasil.append(run(d, msgs, n))
    finally:
        d.close()
    return hasil


def main() -> int:
    mdir = Path(sys.argv[1]).expanduser()
    extra = {}
    if "--top-k" in sys.argv:
        extra["top_k_moe"] = int(sys.argv[sys.argv.index("--top-k") + 1])
    info = detect_model(mdir)
    n = 160
    lama = jalan(info, False, extra, n)
    baru = jalan(info, True, extra, n)
    os.environ.pop("BIHABA_PF_FLASH", None)
    sama_semua = True
    for q, (ta, sa), (tb, sb) in zip(QUESTIONS, lama, baru):
        same = ta == tb
        sama_semua &= same
        i = next((k for k in range(min(len(ta), len(tb))) if ta[k] != tb[k]), min(len(ta), len(tb)))
        print(f"\n▸ {q}  [{sa.get('prompt_tokens')} token prompt]")
        print(f"  prefill lama {sa.get('prefill_ms', 0):.0f} ms | flash {sb.get('prefill_ms', 0):.0f} ms | "
              + ("✓ identik" if same else f"≠ sama {i} karakter pertama"))
        print(f"  ── lama : {ta.strip()}")
        if not same:
            print(f"  ── flash: {tb.strip()}")
    print("\n" + ("✓ semua jawaban identik" if sama_semua else
                  "≠ ada jawaban berbeda — nilai: apakah jawaban flash benar dan masuk akal? (kebijakan B langkah 3)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
