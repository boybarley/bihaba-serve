#!/usr/bin/env python3
"""
Proves a .kisi4 written by kisi-convert from an MLX folder (a byte copy) gives the SAME tokens as that folder: the
folder through the qwen35 engine, the .kisi4 through bihaba-kisi, alternating, with the same prompts. Used for Qwen4
MoE (family 3 with extensions) and any other family the converter copies byte for byte.
Pass criteria (set before measuring):
  - every token identical on every prompt and mode (greedy with speculation 7, greedy without, seeded sampling);
  - decode tok/s median of the .kisi4 within ±3% of the folder.
Each model runs as one block (a warm-up load, then every mode), folder first, then the .kisi4: two 32 GB models
alternating on a 64 GB Mac measure page-cache refills, not the format. To compare tokens across different kernel
choices on purpose, set the same BIHABA_* switches for both (the env is passed to both engines).

  python3 scripts/cek_kisi_identik.py --folder ~/models/Qwen4-35B-A3B-4bit --kisi ~/models/Qwen4-35B-A3B-4bit.kisi4
Run with no other server or test running.
"""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
from cek_fork_bihaba import MODES, PROMPTS, run   # noqa: E402
from bihaba_serve.daemon import EngineDaemon     # noqa: E402
from bihaba_serve.detector import detect_model   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--kisi", required=True)
    ap.add_argument("--tokens", type=int, default=64)
    a = ap.parse_args()
    f = detect_model(Path(a.folder).expanduser())
    k = detect_model(Path(a.kisi).expanduser())
    if f.engine != "qwen35" or k.engine != "kisi":
        raise SystemExit(f"engines {f.engine} / {k.engine}: expected a qwen35 folder and a .kisi4")
    d0 = EngineDaemon(f, ROOT, max_spec=0, session_cache=False)
    ids = [d0.tok.format_chat_with_prefix(m)[0] for m in PROMPTS]
    d0.close()
    print(f"▸ {f.name} (folder, qwen35) vs {k.name} (.kisi4, bihaba-kisi), {len(PROMPTS)} prompts × {len(MODES)} modes, "
          f"{a.tokens} tokens")
    ok, sp = True, {"folder": [], "kisi": []}
    res = {}
    for nama, info in (("folder", f), ("kisi", k)):
        run(info, 0, dict(temperature=0.0, seed=0), ids[:1], 8)          # warm-up: page cache of this model
        for label, kw, spec in MODES:
            res[(nama, label)] = run(info, spec, kw, ids, a.tokens)
    for label, kw, spec in MODES:
        r0, r1 = res[("folder", label)], res[("kisi", label)]
        for i, ((t0, s0), (t1, s1)) in enumerate(zip(r0, r1)):
            same = t0 == t1 and len(t0) > 0
            ok &= same
            sp["folder"].append(s0)
            sp["kisi"].append(s1)
            j = next((x for x in range(min(len(t0), len(t1))) if t0[x] != t1[x]), min(len(t0), len(t1)))
            print(f"  {'✓' if same else '✗'} {label:16} prompt {i}: {len(t0)}/{len(t1)} tokens"
                  + ("" if same else f", first difference at {j}") + f"; {s0:.1f} vs {s1:.1f} tok/s")
    m0, m1 = statistics.median(sp["folder"]), statistics.median(sp["kisi"])
    dev = (m1 - m0) / m0 * 100 if m0 else 0.0
    fast = abs(dev) <= 3.0
    print(f"▸ decode median: folder {m0:.1f}, .kisi4 {m1:.1f} tok/s ({dev:+.1f}%, threshold ±3%)")
    print("LULUS — the .kisi4 is token-identical to its folder" if ok and fast else "GAGAL")
    sys.exit(0 if ok and fast else 1)


if __name__ == "__main__":
    main()
