#!/usr/bin/env python3
"""Cache sesi Inkling 2 (engine): giliran kedua dengan cache harus sama dengan tanpa cache.

  python3 scripts/cek_inkling_sesi.py ~/models/Inkling-2-Mini-MLX-4bit

Untuk chat dan vision (gambar acuan):
  giliran 1  : pertanyaan → jawaban (greedy), masuk riwayat
  giliran 2  : riwayat + pertanyaan lanjutan, dengan cache            → token A, reused, prefill_ms
  ulang      : prompt giliran 2 yang sama sekali lagi (regenerate)     → token B
  tanpa cache: clear_state lalu prompt giliran 2                       → token C (reused 0)
Ambang (ditetapkan sebelum mengukur): A == C dan B == C (semua token, maks 96, greedy); reused giliran 2 ≥ panjang
prompt giliran 1; vision: gambar tidak di-encode ulang di giliran 2 (tanpa vision_ms).
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
from bihaba_serve.daemon import EngineDaemon  # noqa: E402
from bihaba_serve.detector import detect_model  # noqa: E402

N = 96


def jalan(d, ids, images=None):
    text, st, raw = [], {}, []
    for ev in d.stream_prompt_ids(ids, max_tokens=N, temperature=0.0, images=images):
        if ev.get("delta"):
            text.append(ev["delta"])
        if "stats" in ev:
            st, raw = ev["stats"], ev.get("raw_ids", [])
        if ev.get("error"):
            raise SystemExit(f"✗ {ev['error']}")
    return "".join(text), st, raw


def kasus(d, nama, q1, q2, image=None):
    vis = image is not None
    def isi(teks):
        if not vis:
            return teks
        url = "data:image/png;base64," + base64.b64encode(Path(image).read_bytes()).decode()
        return [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": teks}]
    m1 = [{"role": "user", "content": isi(q1)}]
    ids1, _ = d.tok.format_chat_with_prefix(m1, enable_thinking=False, vision=vis)
    imgs = [str(image)] if vis else None
    d.clear_state()
    t1, s1, _ = jalan(d, ids1, imgs)
    m2 = m1 + [{"role": "assistant", "content": t1}, {"role": "user", "content": q2}]
    ids2, _ = d.tok.format_chat_with_prefix(m2, enable_thinking=False, vision=vis)
    _, sa, a = jalan(d, ids2, imgs)
    _, sb, b = jalan(d, ids2, imgs)
    d.clear_state()
    _, sc, c = jalan(d, ids2, imgs)
    p1 = int(s1.get("prompt_toks", 0))
    beda = lambda x: next((i for i, (u, v) in enumerate(zip(x, c)) if u != v), None if len(x) == len(c) else min(len(x), len(c)))
    ka, kb = beda(a), beda(b)
    ok = ka is None and kb is None and int(sa.get("reused", 0)) >= p1
    if vis:
        ok = ok and not sa.get("vision_ms")
    print(f"▸ {nama}: giliran 1 prompt {p1} token → jawaban {len(t1)} huruf")
    print(f"  giliran 2 cache : reused {sa.get('reused')}/{sa.get('prompt_toks')}, prefill {sa.get('prefill_ms', 0):.0f} ms"
          + (f", ViT {sa['vision_ms']:.0f} ms" if sa.get("vision_ms") else ", ViT dilewati" if vis else "")
          + f" | token {'SAMA' if ka is None else f'BEDA mulai {ka}'} ({len(a)})")
    print(f"  ulang (regen)   : reused {sb.get('reused')}/{sb.get('prompt_toks')}, prefill {sb.get('prefill_ms', 0):.0f} ms"
          f" | token {'SAMA' if kb is None else f'BEDA mulai {kb}'}")
    print(f"  tanpa cache     : reused {sc.get('reused')}, prefill {sc.get('prefill_ms', 0):.0f} ms"
          + (f", ViT {sc['vision_ms']:.0f} ms" if sc.get("vision_ms") else ""))
    if sa.get("prefill_ms"):
        print(f"  percepatan prefill giliran 2: {sc.get('prefill_ms', 0) / max(sa['prefill_ms'], 1e-6):.1f}×")
    return ok


def main() -> int:
    model = Path(sys.argv[1]).expanduser()
    info = detect_model(model)
    d = EngineDaemon(info, REPO, enable_thinking=False, default_temp=0.0, max_seq=8192)
    try:
        ok = kasus(d, "chat", "Jelaskan singkat apa itu fotosintesis.", "Di bagian sel mana itu terjadi, dan kenapa di sana?")
        acuan = Path.home() / "bihaba-acuan" / "inkling" / model.name / "vision.json"
        if acuan.exists():
            img = Path(json.loads(acuan.read_text())["gambar"])
            ok = kasus(d, "vision", "Apa isi gambar ini?", "Sebutkan tiga warna yang paling menonjol.", image=img) and ok
        else:
            print("▸ vision dilewati: acuan vision.json tidak ada")
    finally:
        d.close()
    print("LULUS" if ok else "BELUM")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
