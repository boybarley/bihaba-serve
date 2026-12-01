#!/usr/bin/env python3
"""Cache sesi multi-percakapan (1.8.1.dev7) lewat jalur daemon yang sama dengan server/API.

  python3 scripts/cek_sesi.py ~/models/Qwythos-9B-Claude

Percakapan A punya riwayat panjang (±3000 token), B pendek. Diukur:
  1. Acuan: A1 → A2 berturut-turut (state live, perilaku lama).
  2. Baru:  A1 → B1 → A2 (berpindah percakapan). A2 harus memakai ulang seluruh riwayat A dari snapshot akhir
     giliran, dan jawabannya IDENTIK dengan acuan (restore state = salinan memori persis).
  3. Lalu B2: percakapan B juga dilanjutkan dari snapshot-nya.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from bihaba_serve.daemon import EngineDaemon  # noqa: E402
from bihaba_serve.detector import detect_model  # noqa: E402


def run(d, messages, n=48):
    text, stats = [], {}
    for ev in d.stream_tokens(messages, max_tokens=n, temperature=0.0):
        if "error" in ev:
            raise SystemExit(f"error: {ev['error']}")
        if "delta" in ev:
            text.append(ev["delta"])
        if ev.get("done"):
            stats = ev["stats"]
    return "".join(text), stats


def main() -> int:
    mdir = Path(sys.argv[1]).expanduser()
    info = detect_model(mdir)
    doc = (REPO / "docs" / "CATATAN_TEKNIS.md").read_text()[:12000]
    a1 = [{"role": "user", "content": "Baca catatan teknis ini, jawab singkat.\n\n" + doc + "\n\nApa nama proyek ini?"}]
    b1 = [{"role": "user", "content": "Sebutkan tiga warna primer."}]
    d = EngineDaemon(info, REPO, enable_thinking=False)
    ok = True
    try:
        # 1. acuan: A1 → A2 langsung
        t_a1, s_a1 = run(d, a1)
        a2 = a1 + [{"role": "assistant", "content": t_a1}, {"role": "user", "content": "Sebutkan satu kernel yang dibahas."}]
        t_ref, s_ref = run(d, a2)
        print(f"A1: {s_a1.get('prompt_tokens')} token prompt, prefill {s_a1.get('prefill_ms', 0):.0f} ms")
        print(f"1. acuan A1→A2 (live): dipakai ulang {s_ref.get('reused')} | prefill {s_ref.get('prefill_ms', 0):.0f} ms")
        # 2. A1 → B1 → A2
        d.clear_state()
        t_a1b, _ = run(d, a1)
        ok &= t_a1b == t_a1
        t_b1, s_b1 = run(d, b1)
        t_new, s_new = run(d, a2)
        hit = s_new.get("session_hit") and s_new.get("reused", 0) >= s_ref.get("reused", 0)
        same = t_new == t_ref
        ok &= bool(hit) and same
        print(f"2. A1→B1→A2 (snapshot): {'✓' if hit else '✗'} dipakai ulang {s_new.get('reused')} "
              f"(acuan {s_ref.get('reused')}) | prefill {s_new.get('prefill_ms', 0):.0f} ms | "
              f"jawaban {'✓ identik' if same else '✗ BEDA'} | checkpoint {s_new.get('ckpts')} ({s_new.get('ckpt_mb')} MB)")
        if not same:
            print(f"   acuan: {t_ref!r}\n   baru : {t_new!r}")
        # 3. B2
        b2 = b1 + [{"role": "assistant", "content": t_b1}, {"role": "user", "content": "Dan warna sekunder?"}]
        _, s_b2 = run(d, b2)
        hit_b = s_b2.get("session_hit") and s_b2.get("reused", 0) > s_b1.get("prompt_tokens", 0)
        ok &= bool(hit_b)
        print(f"3. B2 (snapshot B): {'✓' if hit_b else '✗'} dipakai ulang {s_b2.get('reused')} | prefill {s_b2.get('prefill_ms', 0):.0f} ms")
    finally:
        d.close()
    print("✓ SEMUA COCOK" if ok else "✗ ADA YANG GAGAL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
