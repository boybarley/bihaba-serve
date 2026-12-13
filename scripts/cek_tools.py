#!/usr/bin/env python3
"""
B. Function calling: server prompt tokens vs HF `tokenizer.apply_chat_template(messages, tools=…,
add_generation_prompt=True, enable_thinking=False)`. The source of truth is the model's Jinja chat template in base/.

Pass criterion: every test conversation is IDENTICAL (same text and same tokens). The conversations are:
no tools; 1 tool; 3 tools; tool call + tool response + final answer; 2 turns.
Then prints the token render of one tool-call conversation (for the lab).
--jalan: also run the 0.3B engine through the server path (auto, named tool_choice, none), parse <tool_call>.

  python3 scripts/cek_tools.py [--modular ~/models/Bihaba-Modular-1-0.3B-preview-modular] [--jalan]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from bihaba_serve.detector import detect_model          # noqa: E402
from bihaba_serve.templates import jinja_messages       # noqa: E402
from bihaba_serve.tokenizer import ResilientTokenizer   # noqa: E402
from bihaba_serve.tools import ToolStream, parse_tool_calls, validate_tools   # noqa: E402

W = {"type": "function", "function": {"name": "get_weather", "description": "Ambil cuaca terkini sebuah kota.",
                                      "parameters": {"type": "object", "properties": {
                                          "city": {"type": "string", "description": "Nama kota, mis. Jakarta"},
                                          "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                                          "required": ["city"]}}}
S = {"type": "function", "function": {"name": "search_docs", "description": "Cari dokumen internal (teks bebas, émoji 🚀 ok).",
                                      "parameters": {"type": "object", "properties": {"query": {"type": "string"},
                                                                                       "limit": {"type": "integer"}},
                                                     "required": ["query"]}}}
C = {"type": "function", "function": {"name": "calc", "description": "Hitung ekspresi aritmetika.",
                                      "parameters": {"type": "object", "properties": {"expr": {"type": "string"}},
                                                     "required": ["expr"]}}}
CALL = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Jakarta\"}"}}

CONVS = [
    ("tanpa tools", None, [{"role": "system", "content": "Kamu asisten yang ringkas."},
                           {"role": "user", "content": "Apa ibu kota Jepang?"}]),
    ("1 tool", [W], [{"role": "user", "content": "Bagaimana cuaca di Jakarta sekarang?"}]),
    ("3 tools + system", [W, S, C], [{"role": "system", "content": "Kamu asisten. Pakai tool bila perlu."},
                                     {"role": "user", "content": "Berapa 17*23, lalu cari dokumen tentang 'cuti'."}]),
    ("tool call + response + jawaban", [W], [
        {"role": "user", "content": "Bagaimana cuaca di Jakarta sekarang?"},
        {"role": "assistant", "content": None, "tool_calls": [CALL]},
        {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp_c\": 31, \"kondisi\": \"cerah berawan\"}"},
        {"role": "assistant", "content": "Jakarta sekarang 31°C, cerah berawan."},
        {"role": "user", "content": "Kalau Bandung?"}]),
    ("2 giliran (2 call paralel)", [W, C], [
        {"role": "user", "content": "Cuaca Jakarta dan Surabaya?"},
        {"role": "assistant", "content": "Saya cek dulu.", "tool_calls": [
            CALL, {"id": "call_2", "type": "function", "function": {"name": "get_weather",
                                                                   "arguments": {"city": "Surabaya", "unit": "celsius"}}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "31"},
        {"role": "tool", "tool_call_id": "call_2", "content": "33"},
        {"role": "assistant", "content": "Jakarta 31°C, Surabaya 33°C."},
        {"role": "user", "content": "Terima kasih. Hitung selisihnya."}]),
]


def hf_ids(hf, msgs, tools):
    r = hf.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, enable_thinking=False, tokenize=True)
    if isinstance(r, dict) or hasattr(r, "input_ids"):
        r = r["input_ids"]
    return list(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modular", default="~/models/Bihaba-Modular-1-0.3B-preview-modular")
    ap.add_argument("--jalan", action="store_true", help="also run the engine (tool call end-to-end)")
    a = ap.parse_args()
    info = detect_model(Path(a.modular).expanduser())
    from transformers import AutoTokenizer
    hf = AutoTokenizer.from_pretrained(str(info.path))
    tok = ResilientTokenizer(str(info.path), template=info.template)
    print(f"▸ {info.name}: template server '{info.template}' (Jinja: {'ya' if tok.jinja else 'TIDAK'}); "
          f"HF chat_template {len(hf.chat_template or '')} char")
    ok = tok.jinja is not None
    for name, tools, msgs in CONVS:
        h_txt = hf.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, enable_thinking=False, tokenize=False)
        h = hf_ids(hf, msgs, tools)
        s_txt = tok.jinja.render(jinja_messages(msgs), tools=tools, add_generation_prompt=True,
                                 enable_thinking=False) if tok.jinja else ""
        s, pre = tok.format_chat_with_prefix(msgs, enable_thinking=False, tools=tools)
        same = h == s and h_txt == s_txt
        ok &= same
        if same:
            print(f"  ✓ {name:32} IDENTIK ({len(h)} token, prefix sistem {pre})")
        else:
            i = next((k for k in range(min(len(h), len(s))) if h[k] != s[k]), min(len(h), len(s)))
            j = next((k for k in range(min(len(h_txt), len(s_txt))) if h_txt[k] != s_txt[k]), min(len(h_txt), len(s_txt)))
            print(f"  ✗ {name:32} BEDA token di {i} (HF {len(h)}, server {len(s)}); teks beda di char {j}")
            print(f"      HF    : {h_txt[max(0, j - 40):j + 60]!r}")
            print(f"      server: {s_txt[max(0, j - 40):j + 60]!r}")
    # tag tools must survive decoding (if they are 'special' in the vocab, the server keeps them)
    probe = tok.encode_raw("<tool_call>\n{\"a\": 1}\n</tool_call>")
    dec = tok.decode(probe)
    print(f"  {'✓' if '<tool_call>' in dec else '✗'} decode tag <tool_call>: {dec!r} (id {probe[:3]}…)")
    ok &= "<tool_call>" in dec

    name, tools, msgs = CONVS[3]
    ids, _ = tok.format_chat_with_prefix(msgs, enable_thinking=False, tools=tools)
    print(f"\n▸ contoh render untuk lab — '{name}' ({len(ids)} token):")
    print("  ids  :", ids)
    print("  token:", " ".join(repr(tok._tok.id_to_token(t)) if hasattr(tok._tok, "id_to_token") else str(t) for t in ids))

    if a.jalan:
        from bihaba_serve.daemon import EngineDaemon
        ROOTp = ROOT
        d = EngineDaemon(info, ROOTp, session_cache=False)
        try:
            for title, tools_, choice, msgs_ in [
                ("auto, 1 tool", [W], "auto", CONVS[1][2]),
                ("auto, 3 tools + system", [W, S, C], "auto", CONVS[2][2]),
                ("bernama get_weather", [W], {"type": "function", "function": {"name": "get_weather"}}, CONVS[1][2]),
                ("required, 3 tools", [W, S, C], "required", CONVS[2][2]),
                ("none (tools tidak dirender)", [W], "none", CONVS[1][2]),
                ("jawaban akhir setelah tool response", [W], "auto", CONVS[3][2][:3]),
            ]:
                t_, force = validate_tools(tools_, choice)
                kw = {"tools": t_} if t_ else {}
                if force:
                    kw["tool_force"] = force
                parts, st = [], {}
                for ev in d.stream_tokens(msgs_, max_tokens=96, temperature=0.0, seed=0, **kw):
                    if "delta" in ev:
                        parts.append(ev["delta"])
                    elif "error" in ev:
                        print(f"  ✗ {title}: {ev['error']}")
                    elif "stats" in ev:
                        st = ev["stats"]
                text = "".join(parts)
                content, calls, errs = parse_tool_calls(text, t_) if t_ else (text, [], [])
                valid = st.get("tool_call_valid")
                print(f"\n  ── {title} ({st.get('tokens')} token, {st.get('tps') or 0:.0f} tok/s"
                      + (f", constrained: {'valid' if valid else 'TIDAK valid'}" if valid is not None else "") + ")")
                if force and valid is not None:
                    ok &= bool(valid) and len(calls) == 1 and not errs
                if choice == "auto" and t_:              # auto: tool call yang DIMULAI model juga dikunci → selalu valid
                    print(f"     auto        : {st.get('tool_segments', 0)} tool call dimulai model"
                          + (", semua valid" if not errs else f", ✗ {errs}"))
                    ok &= not errs
                print(f"     teks mentah : {text[:200]!r}")
                print(f"     tool_calls  : {json.dumps([c['function'] for c in calls], ensure_ascii=False)}"
                      + (f"   ⚠ error: {errs}" if errs else ""))
                print(f"     content     : {content!r}"[:220])
                if t_:                                   # streaming: delta asli engine → hasil sama dengan non-stream
                    tsm = ToolStream(t_)
                    evs = [e for p_ in parts for e in tsm.feed(p_)] + tsm.finish()
                    s_content = "".join(e.get("content", "") for e in evs) or None
                    s_calls = [e["tool_call"]["function"] for e in evs if "tool_call" in e]
                    same = errs or (s_content, s_calls) == (content, [c["function"] for c in calls])
                    print(f"     stream      : {'✓ sama dengan non-stream' if same else '✗ BEDA'} ({len(parts)} delta)")
                    ok &= bool(same)
        finally:
            d.close()
    print("\nLULUS — render tools server IDENTIK dengan HF apply_chat_template" if ok else "\nGAGAL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
