#!/usr/bin/env python3
"""Inkling 2 lewat jalur server (EngineDaemon + engine --daemon) dibanding acuan mlx-vlm.

  python3 scripts/cek_inkling_server.py ~/models/Inkling-2-Mini-MLX-4bit
  python3 scripts/cek_inkling_server.py ~/models/Inkling-2-Mini-kisi-4bit.kisi4 Inkling-2-Mini-MLX-4bit
      (file KISI 4.4: tokenizer dan template dari berkas tertanam; acuan = folder MLX asalnya)

1. Template: prompt dari chat template model (via tokenizer server, effort 0.9) harus SAMA PERSIS dengan input_ids
   acuan mlx-vlm (prompt chat dan prompt vision; di vision placeholder gambar diekspansi engine).
2. Greedy lewat protokol daemon: 64 token SAMA dengan acuan (chat dan vision).
3. Contoh jawaban lewat stream_tokens (kanal → teks server) dengan thinking mati dan hidup.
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


def main() -> int:
    model = Path(sys.argv[1]).expanduser()
    acuan = Path.home() / "bihaba-acuan" / "inkling" / (sys.argv[2] if len(sys.argv) > 2 else model.name)
    a = json.loads((acuan / "acuan.json").read_text())["prompt"]["chat"]
    v = json.loads((acuan / "vision.json").read_text())
    info = detect_model(model)
    print(f"▸ detector: engine {info.engine}, template {info.template}, vision {info.vision}")
    d = EngineDaemon(info, REPO, enable_thinking=True, default_temp=0.0, max_seq=4096)
    ok = True
    try:
        ids, _ = d.tok.format_chat_with_prefix([{"role": "user", "content": a["teks"]}], enable_thinking=True)
        same = ids == a["input_ids"]
        ok &= same
        print(f"▸ template chat: {'SAMA' if same else 'BEDA'} dengan acuan ({len(ids)} vs {len(a['input_ids'])} token)")
        evs = list(d.stream_prompt_ids(ids, max_tokens=64, temperature=0.0))
        raw = evs[-1].get("raw_ids", [])
        n = sum(1 for x, y in zip(raw, a["token"]) if x == y)
        k = next((i for i, (x, y) in enumerate(zip(raw, a["token"])) if x != y), min(len(raw), 64))
        ok &= k >= 64
        print(f"▸ greedy chat lewat daemon: {k}/64 token sama; {evs[-1]['stats'].get('decode_tps', 0):.1f} tok/s decode")
        img = Path(v["gambar"])
        url = "data:image/png;base64," + base64.b64encode(img.read_bytes()).decode()
        msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                             {"type": "text", "text": v["teks"]}]}]
        vids, _ = d.tok.format_chat_with_prefix(msgs, enable_thinking=True, vision=True)
        img_tok = 200054
        exp, cnt = [], v["input_ids"].count(img_tok)
        for t in vids:
            exp.extend([t] * cnt if t == img_tok else [t])
        same = exp == v["input_ids"]
        ok &= same
        print(f"▸ template vision (placeholder diekspansi {cnt}): {'SAMA' if same else 'BEDA'} dengan acuan")
        evs = list(d.stream_prompt_ids(vids, max_tokens=64, temperature=0.0, images=[str(img)]))
        st = evs[-1].get("stats", {})
        raw = evs[-1].get("raw_ids", [])
        k = next((i for i, (x, y) in enumerate(zip(raw, v["token"])) if x != y), min(len(raw), 64))
        ok &= k >= 64 and st.get("prompt_toks") == len(v["input_ids"])
        print(f"▸ greedy vision lewat daemon: {k}/64 token sama; prompt_toks {st.get('prompt_toks')} "
              f"(acuan {len(v['input_ids'])}); ViT {st.get('vision_ms', 0):.0f} ms")
        import time
        for think in (False, True):
            d.enable_thinking = think
            t0, first, parts, st = time.monotonic(), None, [], {}
            for e in d.stream_tokens([{"role": "user", "content": "Jelaskan singkat apa itu fotosintesis."}],
                                     max_tokens=400, temperature=0.0):
                if e.get("delta"):
                    first = first or time.monotonic()
                    parts.append(e["delta"])
                st = e.get("stats", st)
            t1 = time.monotonic()
            txt = "".join(parts)
            ttft = (first - t0) * 1000 if first else -1
            print(f"▸ stream_tokens thinking={'hidup' if think else 'mati'}: TTFT {ttft:.0f} ms, {st.get('tokens', 0)} token "
                  f"keluar, decode {st.get('decode_tps', 0):.1f} tok/s, prefill {st.get('prefill_ms', 0):.0f} ms")
            print(f"  {txt.strip()[:240]!r}")
    finally:
        d.close()
    print("LULUS" if ok else "BELUM")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
