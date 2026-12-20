#!/usr/bin/env python3
"""Cache sesi Inkling 2 (engine): giliran kedua dengan cache harus sama dengan tanpa cache.

  python3 scripts/cek_inkling_sesi.py ~/models/Inkling-2-Mini-MLX-4bit

Untuk chat dan vision (gambar acuan):
  giliran 1  : pertanyaan → jawaban (greedy), masuk riwayat
  giliran 2  : riwayat + pertanyaan lanjutan, dengan cache            → token A, reused, prefill_ms
  ulang      : prompt giliran 2 yang sama sekali lagi (regenerate)     → token B
  tanpa cache: clear_state lalu prompt giliran 2                       → token C (reused 0)
Ambang: B == A persis (salinan dipulihkan apa adanya); A == C, atau beda pertama di posisi k dengan selisih logit
top1−top2 (softcap) di jalan C < 0.25 = seri (state dari token decode vs prefill berbeda di bit terakhir, metode seri
yang sama seperti cek greedy lain); reused giliran 2 ≥ panjang prompt giliran 1; vision: ViT dilewati di giliran 2.
(Ambang awal "A == C persis" diganti terbuka setelah jalan pertama: beda di token 15 pada jalur state live — token
jawaban giliran 1 masuk lewat decode, tanpa cache lewat prefill.)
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


def mentah(d, ids, images=None):
    """Satu permintaan langsung ke engine dengan selisih logit per token."""
    p, err = d._payload(ids, 0, N, 0.0, None, None, None, None, None, None, images)
    if err:
        raise SystemExit(f"✗ {err}")
    p["gaps"] = True
    toks, gaps, done = [], [], {}
    with d.lock:
        d.proc.stdin.write(json.dumps(p) + "\n")
        d.proc.stdin.flush()
        while True:
            line = d.proc.stdout.readline()
            if not line:
                raise SystemExit("✗ engine berhenti")
            o = json.loads(line)
            if "tok" in o:
                toks.append(o["tok"]); gaps.append(o.get("gap", 0.0))
            elif o.get("done"):
                done = o
                break
    if done.get("error"):
        raise SystemExit(f"✗ {done['error']}")
    return done, toks, gaps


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
    sa, a, ga = mentah(d, ids2, imgs)
    sb, b, _ = mentah(d, ids2, imgs)
    d.clear_state()
    sc, c, gc = mentah(d, ids2, imgs)
    p1 = int(s1.get("prompt_toks", 0))
    beda = lambda x, y: next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), None if len(x) == len(y) else min(len(x), len(y)))
    ka, kb = beda(a, c), beda(b, a)
    seri = ka is not None and ka < len(gc) and gc[ka] < 0.25
    ok = (ka is None or seri) and kb is None and int(sa.get("reused", 0)) >= p1
    if vis:
        ok = ok and not sa.get("vision_ms")
    print(f"▸ {nama}: giliran 1 prompt {p1} token → jawaban {len(t1)} huruf")
    print(f"  giliran 2 cache : reused {sa.get('reused')}/{sa.get('prompt_toks')}, prefill {sa.get('prefill_ms', 0):.0f} ms"
          + (f", ViT {sa['vision_ms']:.0f} ms" if sa.get("vision_ms") else ", ViT dilewati" if vis else "")
          + f" | vs tanpa cache: {'SAMA' if ka is None else f'beda mulai {ka}'} ({len(a)})"
          + (f", selisih logit di sana {gc[ka]:.3f} → {'SERI' if seri else 'BUKAN seri'}" if ka is not None and ka < len(gc) else ""))
    print(f"  ulang (regen)   : reused {sb.get('reused')}/{sb.get('prompt_toks')}, prefill {sb.get('prefill_ms', 0):.0f} ms"
          f" | vs giliran 2 cache: {'SAMA' if kb is None else f'BEDA mulai {kb}'}")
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
