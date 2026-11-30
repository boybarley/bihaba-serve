#!/usr/bin/env python3
"""Vision V4 lewat jalur daemon (sama dengan server/API): templat, ekspansi token, cache ViT, reset sesudah gambar.

  python3 scripts/cek_vision_api.py ~/models/Qwythos-9B-Claude
1. Templat: id prompt buatan bihaba (pesan OpenAI berisi data URL) == input_ids acuan mlx-vlm (pad diciutkan).
2. Generasi greedy 48 token == teks acuan mlx-vlm.
3. Giliran ke-2 dengan gambar sama → ViT dari cache (vit_ms ≈ 0), jawaban sama.
4. Permintaan teks saja sesudahnya → engine reset bersih, tetap menjawab.
"""
import base64
import json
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
            return None, {"error": ev["error"]}
        if "delta" in ev:
            text.append(ev["delta"])
        if ev.get("done"):
            stats = ev["stats"]
    return "".join(text), stats


def main() -> int:
    mdir = Path(sys.argv[1]).expanduser()
    vdir = Path.home() / "bihaba-acuan" / "vision"
    ref = json.loads((vdir / mdir.name / "ref.json").read_text())
    info = detect_model(mdir)
    print(f"model {info.name}: vision={info.vision}")
    if not info.vision:
        return 1
    url = "data:image/png;base64," + base64.b64encode((vdir / "uji.png").read_bytes()).decode()
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                         {"type": "text", "text": ref["question"]}]}]
    # Templat chat model bisa menyisipkan system prompt default (mis. Qwythos): ambil dari prompt acuan agar setara.
    pr = ref.get("prompt", "")
    if pr.startswith("<|im_start|>system\n") and "<|im_end|>" in pr:
        sys_txt = pr[len("<|im_start|>system\n"):pr.index("<|im_end|>")]
        msgs.insert(0, {"role": "system", "content": sys_txt})
        print(f"system prompt dari templat acuan disertakan ({len(sys_txt)} karakter)")
    d = EngineDaemon(info, REPO, enable_thinking=True)
    ok = True
    try:
        ids, _ = d.tok.format_chat_with_prefix(msgs, enable_thinking=True, vision=True)
        img = 248056
        rid = [t for i, t in enumerate(ref["input_ids"]) if not (t == img and i > 0 and ref["input_ids"][i - 1] == img)]
        same = ids == rid
        ok &= same
        print(f"1. templat: {'✓ identik' if same else '✗ beda'} ({len(ids)} token, acuan {len(rid)} setelah pad diciutkan)")
        if not same:
            k = next((i for i, (a, b) in enumerate(zip(ids, rid)) if a != b), min(len(ids), len(rid)))
            print(f"   beda mulai indeks {k}: bihaba {ids[k:k + 8]} vs acuan {rid[k:k + 8]}")
        t1, s1 = run(d, msgs)
        if t1 is None:
            print("✗ generasi gagal:", s1["error"]); return 1
        g = t1.strip() == ref["greedy_text"].strip()
        ok &= g
        print(f"2. generasi: {'✓ identik dengan mlx-vlm' if g else '≠ berbeda'} | prompt {s1.get('prompt_tokens')} token | "
              f"ViT {s1.get('vit_ms', 0):.0f} ms | prefill {s1.get('prefill_ms', 0):.0f} ms | {s1.get('tps', 0):.1f} tok/s")
        if not g:
            a_, b_ = t1.strip(), ref["greedy_text"].strip()
            k = next((i for i, (x, y) in enumerate(zip(a_, b_)) if x != y), min(len(a_), len(b_)))
            print(f"   sama {k} karakter pertama; sesudahnya:")
            print("   bihaba :", a_[max(0, k - 40):k + 260].replace("\n", " "))
            print("   mlx-vlm:", b_[max(0, k - 40):k + 260].replace("\n", " "))
        t2, s2 = run(d, msgs)
        c = t2 == t1 and s2.get("vit_ms", 1) < 1.0
        ok &= c
        print(f"3. giliran ulang, gambar sama: {'✓' if c else '✗'} ViT {s2.get('vit_ms', 0):.1f} ms (cache), jawaban {'sama' if t2 == t1 else 'BEDA'}")
        # 3b. giliran lanjutan seperti Web Console (mode non-thinking → cache sesi Python aktif; DeltaNet tidak bisa mundur,
        #     jadi state hanya dipakai ulang bila SELURUH giliran lalu menjadi awalan prompt baru).
        d.enable_thinking = False
        d._sess = None
        ta, sa = run(d, msgs, n=48)
        conv = msgs + [{"role": "assistant", "content": ta}, {"role": "user", "content": "Ada berapa bentuk geometris?"}]
        t4, s4 = run(d, conv, n=32)
        reuse = bool(s4.get("vis_reuse")) and s4.get("reused", 0) > 200
        ok &= t4 is not None and reuse
        print(f"3b. giliran lanjutan (non-thinking): {'✓' if reuse else '✗'} dipakai ulang {s4.get('reused', 0)} dari "
              f"{s4.get('prompt_tokens')} token | prefill {s4.get('prefill_ms', 0):.0f} ms (giliran 1: {sa.get('prefill_ms', 0):.0f} ms) | "
              f"sesi Python {'kena' if s4.get('session_hit') else 'tidak'} | jawab: {(t4 or '')[:60]!r}")
        t3, s3 = run(d, [{"role": "user", "content": "Sebutkan tiga warna primer."}], n=32)
        ok &= t3 is not None
        print(f"4. teks saja sesudah gambar: {'✓' if t3 else '✗'} {(t3 or s3.get('error', ''))[:100]!r}")
    finally:
        d.close()
    print("✓ SEMUA COCOK" if ok else "✗ ada yang tidak cocok")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
