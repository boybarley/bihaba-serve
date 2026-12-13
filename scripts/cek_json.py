#!/usr/bin/env python3
"""Ukur constrained decoding JSON (response_format json_object) di engine sungguhan.

Patokan (ditetapkan sebelum diukur):
  1. Valid: SEMUA prompt dengan json_mode menghasilkan objek JSON yang lolos json.loads apa adanya.
  2. Kecepatan: tok/s json_mode ≥ 80% dari decode greedy biasa TANPA spekulasi (pembanding adil: mode JSON tidak
     berspekulasi; tiap token butuh keputusan grammar lewat bolak-balik engine ↔ Python).
Info: berapa jawaban TANPA constraint yang valid (ketat = apa adanya; longgar = setelah membuang pagar ```json),
token yang dipaksa, dan TTFT.

    python3 scripts/cek_json.py [--model ~/models/Bihaba-AI-1.7B-Final]
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from bihaba_serve.daemon import EngineDaemon       # noqa: E402
from bihaba_serve.detector import detect_model     # noqa: E402

PROMPTS = [
    "Return a JSON object with fields name, age and city for a fictional person.",
    "Buat objek JSON berisi daftar 3 buah dengan nama dan warnanya.",
    "Extract the date and amount from: 'Paid $42.50 on March 3rd 2024'. Respond in JSON.",
    "List three programming languages and their creators as JSON.",
    "Apa ibu kota Indonesia? Jawab dalam JSON.",
]


def valid(text: str, loose: bool) -> bool:
    t = text.strip()
    if loose:
        m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
        t = (m.group(1) if m else t).strip()
    try:
        return isinstance(json.loads(t), dict)
    except ValueError:
        return False


def run(d, prompt, **kw):
    t0, ttft, parts, st = time.monotonic(), None, [], {}
    for ev in d.stream_tokens([{"role": "user", "content": prompt}], temperature=0, max_tokens=256, **kw):
        if "delta" in ev:
            ttft = ttft or (time.monotonic() - t0) * 1000
            parts.append(ev["delta"])
        elif "stats" in ev:
            st = ev["stats"]
        elif "error" in ev:
            raise SystemExit(ev["error"])
    return "".join(parts), st, ttft or 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="~/models/Bihaba-AI-1.7B-Final")
    a = ap.parse_args()
    info = detect_model(Path(a.model).expanduser())
    d = EngineDaemon(info, ROOT, session_cache=False, max_spec=0)
    ok = True
    try:
        print(f"▸ {info.name} ({info.engine}); lockstep={'ya' if getattr(d, 'can_lockstep', False) else 'TIDAK'}")
        if not getattr(d, "can_lockstep", False):
            raise SystemExit("engine model ini belum mendukung mode JSON")
        run(d, "Halo")                                           # pemanasan
        free_tps, json_tps, v_strict, v_loose, forced = [], [], 0, 0, 0
        for i, p in enumerate(PROMPTS, 1):
            t_free, s_free, _ = run(d, p)
            t_json, s_json, ttft = run(d, p, json_mode=True)
            free_tps.append(float(s_free.get("tps") or 0)); json_tps.append(float(s_json.get("tps") or 0))
            v_strict += valid(t_free, False); v_loose += valid(t_free, True)
            forced += int(s_json.get("forced") or 0)
            good = valid(t_json, False)
            ok &= good
            print(f"  {'✓' if good else '✗'} prompt {i}: JSON {s_json.get('tps')} tok/s, {s_json.get('tokens')} token, "
                  f"dipaksa {s_json.get('forced')}, TTFT {ttft:.0f} ms | tanpa constraint {s_free.get('tps')} tok/s, "
                  f"valid {'ya' if valid(t_free, False) else ('longgar' if valid(t_free, True) else 'TIDAK')}")
            print(f"      JSON : {t_json.strip()[:110]}")
        r = statistics.median(json_tps) / max(statistics.median(free_tps), 1e-9)
        ok &= r >= 0.8
        print(f"▸ kecepatan: JSON median {statistics.median(json_tps):.1f} vs biasa (tanpa spekulasi) "
              f"{statistics.median(free_tps):.1f} tok/s = {r:.0%} {'✓' if r >= 0.8 else '✗'} (patokan ≥ 80%)")
        print(f"▸ tanpa constraint: valid ketat {v_strict}/{len(PROMPTS)}, longgar {v_loose}/{len(PROMPTS)}; "
              f"token dipaksa total {forced}")
    finally:
        d.close()
    print("LULUS" if ok else "GAGAL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
