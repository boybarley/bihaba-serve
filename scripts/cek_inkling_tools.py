#!/usr/bin/env python3
"""Tool call Inkling 2 lewat jalur server (EngineDaemon.stream_tokens + parse_tool_calls).

  python3 scripts/cek_inkling_tools.py ~/models/Inkling-2-Mini-MLX-4bit

Ambang (ditetapkan sebelum mengukur):
  1. template: prompt dengan tools + riwayat tool call (argumen string JSON gaya OpenAI) + hasil tool ter-render;
     memuat deklarasi tool_declare dan pemanggilan {"name":"cuaca","args":{"kota":"Jakarta"}} persis gaya template
  2. pertanyaan yang butuh tool → tepat satu tool call sah: nama 'cuaca', argumen objek dengan 'kota' memuat Jakarta
  3. setelah hasil tool dikirim → jawaban teks (tanpa tool call) yang memuat angka suhu dari hasil tool (31)
  4. pertanyaan biasa dengan tools tersedia → jawaban teks, tanpa tool call
Kasus 2–4 dijalankan dua varian: "pikir" (effort 0, model boleh menulis pemikiran tersembunyi) dan "kosong" (blok
pemikiran kosong ditutup di prompt, bawaan). Varian kosong dipertahankan sebagai bawaan hanya bila 2–4 lulus dan TTFT
tiap kasus < 1000 ms; selain itu bawaan kembali ke "pikir".
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
from bihaba_serve.daemon import EngineDaemon  # noqa: E402
from bihaba_serve.detector import detect_model  # noqa: E402
from bihaba_serve.tools import parse_tool_calls  # noqa: E402

TOOLS = [{"type": "function", "function": {
    "name": "cuaca", "description": "Cuaca saat ini di sebuah kota.",
    "parameters": {"type": "object", "properties": {"kota": {"type": "string", "description": "nama kota"}},
                   "required": ["kota"]}}}]
Q = "Bagaimana cuaca di Jakarta sekarang?"


def tanya(d, msgs, tools=TOOLS):
    t0, first, parts, st = time.monotonic(), None, [], {}
    for ev in d.stream_tokens(msgs, tools=tools, max_tokens=400, temperature=0.0):
        if ev.get("error"):
            raise SystemExit(f"✗ {ev['error']}")
        if ev.get("delta"):
            first = first or time.monotonic()
            parts.append(ev["delta"])
        st = ev.get("stats", st)
    text = "".join(parts)
    content, calls, errs = parse_tool_calls(text, tools)
    return text, content, calls, errs, (first - t0) * 1000 if first else -1, st


def main() -> int:
    d = EngineDaemon(detect_model(Path(sys.argv[1]).expanduser()), REPO, enable_thinking=False, default_temp=0.0,
                     max_seq=8192)
    ok = True
    try:
        call = {"id": "call_1", "type": "function", "function": {"name": "cuaca", "arguments": '{"kota": "Jakarta"}'}}
        hist = [{"role": "user", "content": Q}, {"role": "assistant", "content": None, "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "call_1", "content": '{"suhu_c": 31, "kondisi": "cerah berawan"}'}]
        ids, _ = d.tok.format_chat_with_prefix(hist, enable_thinking=False, tools=TOOLS)
        s = d.tok._tok.decode(ids, skip_special_tokens=False)
        t1 = "tool_declare" in s and '{"name":"cuaca","args":{"kota":"Jakarta"}}' in s and "<|message_tool|>cuaca" in s
        ok &= t1
        print(f"▸ 1 template dengan tools + riwayat tool: {'✓' if t1 else '✗'} ({len(ids)} token)")
        if not t1:
            print("  " + s[-700:].replace("\n", "\\n"))

        hasil = {}
        for varian in ("pikir", "kosong"):
            d.tok.inkling_tools_empty_think = varian == "kosong"
            v_ok, ttfts = True, []
            text, content, calls, errs, ttft, st = tanya(d, [{"role": "user", "content": Q}])
            args = json.loads(calls[0]["function"]["arguments"]) if len(calls) == 1 else {}
            t2 = not errs and len(calls) == 1 and calls[0]["function"]["name"] == "cuaca" \
                and "jakarta" in str(args.get("kota", "")).lower()
            v_ok &= t2; ttfts.append(ttft)
            print(f"▸ [{varian}] 2 butuh tool: {'✓' if t2 else '✗'} {[c['function'] for c in calls]} "
                  f"| TTFT {ttft:.0f} ms, {st.get('tokens', 0)} token" + (f" | galat {errs}" if errs else ""))
            if not t2:
                print(f"  keluaran: {text[:400]!r}")
            text, content, calls, errs, ttft, st = tanya(d, hist)
            t3 = not calls and not errs and "31" in (content or "")
            v_ok &= t3; ttfts.append(ttft)
            print(f"▸ [{varian}] 3 setelah hasil tool: {'✓' if t3 else '✗'} {(content or text)[:160]!r} | TTFT {ttft:.0f} ms")
            text, content, calls, errs, ttft, st = tanya(d, [{"role": "user", "content": "Berapa 12 dikali 7?"}])
            t4 = not calls and not errs and "84" in (content or "")
            v_ok &= t4; ttfts.append(ttft)
            print(f"▸ [{varian}] 4 tanpa perlu tool: {'✓' if t4 else '✗'} {(content or text)[:160]!r} | TTFT {ttft:.0f} ms")
            hasil[varian] = (v_ok, max(ttfts))
        kos_ok = hasil["kosong"][0] and hasil["kosong"][1] < 1000
        print(f"▸ keputusan: bawaan {'kosong (blok pemikiran kosong)' if kos_ok else 'pikir — varian kosong TIDAK memenuhi ambang'}")
        ok &= hasil["pikir"][0] and (kos_ok or hasil["pikir"][0])
        if not kos_ok:
            print("  → kirim hasil ini; bawaan dikembalikan ke 'pikir' di patch berikut")
    finally:
        d.close()
    print("LULUS" if ok else "BELUM")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
