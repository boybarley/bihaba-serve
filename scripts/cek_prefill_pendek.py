#!/usr/bin/env python3
"""
Breaks down the cost of a SHORT prefill after a reused prefix: the voice-assistant first turn, 22 new tokens after
the system-prompt snapshot, takes ±160 ms, while 22 × 3.2 ms/token (the 9B large-batch prefill rate) ≈ 70 ms.

Per number of new tokens n, two paths that reuse the same prefix:
  A. snapshot: prefix from ram_snap (restore_snapshot = memcpy DeltaNet/conv/KV state) + prefill n tokens
  B. live:     prefix already in the engine's live state (no restore)            + prefill n tokens
A − B = restore cost. B(n) for small n = fixed cost (launch, lm_head/top-64 of the first token, DeltaNet chunk).
The jump in B around n = 64/65 = GEMM tile / chunk padding.

Decision thresholds (set before measuring):
  - median(A − B) ≥ 30 ms      → restore is the target (blit on the GPU / keep the snapshot GPU-resident)
  - B(1) ≥ 30 ms               → the fixed cost of one prefill is the target
  - B(65) − B(64) ≥ 30 ms      → chunk/tile padding is the target
  none → the remaining time is ordinary prefill compute; close the item.

  python3 scripts/cek_prefill_pendek.py [--model ~/models/Qwythos-9B-Claude] [--ulang 3]
Run with no other server/test running (GPU timings).
"""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from bihaba_serve.daemon import EngineDaemon     # noqa: E402
from bihaba_serve.detector import detect_model   # noqa: E402
from bihaba_serve.voice import DEFAULT_SYSTEM    # noqa: E402

TEKS = ("The quick brown fox jumps over the lazy dog while the river flows past old stone bridges and quiet farms. "
        "Engineers measure every millisecond because users notice delay long before they can name it. ") * 40


def run(d, ids, prefix_len, raw=False):
    st, rid = {}, []
    for ev in d.stream_prompt_ids(list(ids), prefix_len=prefix_len, max_tokens=1, temperature=0.0, seed=0):
        if ev.get("done"):
            st, rid = ev.get("stats") or {}, ev.get("raw_ids") or []
    out = (float(st.get("prefill_ms") or 0.0), int(st.get("reused") or 0))
    return out + (rid,) if raw else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="~/models/Qwythos-9B-Claude")
    ap.add_argument("--ulang", type=int, default=3)
    a = ap.parse_args()
    info = detect_model(Path(a.model).expanduser())
    d = EngineDaemon(info, ROOT, session_cache=False)
    try:
        tok = d.tok
        sys_ids = tok.encode_raw(f"<|im_start|>system\n{DEFAULT_SYSTEM}<|im_end|>\n")
        pool = tok.encode_raw(TEKS)
        res = d.bake_system_prompt(DEFAULT_SYSTEM)
        print(f"▸ {info.name}: prefix system {len(sys_ids)} token (bake {res.get('tokens')} token, {res.get('ms')} ms)")
        # probe: does the live state after a request include the generated token? (determines how B is extended)
        probe = sys_ids + pool[:16]
        _, _, g = run(d, probe, len(sys_ids), raw=True)
        _, r = run(d, probe + pool[16:20], len(sys_ids))
        with_gen = r < len(probe)
        if with_gen:
            run(d, probe, len(sys_ids))
            _, r = run(d, probe + g[:1] + pool[16:20], len(sys_ids))
        print(f"  probe live state: {'prompt + generated token' if with_gen else 'prompt only'} (reused {r})")
        ns = [1, 4, 8, 16, 22, 32, 48, 63, 64, 65, 96, 128, 512]
        off = 0
        print(f"  {'n':>4} | {'A snapshot':>10} | {'B live':>8} | {'A−B':>6} | B ms/token | reused A/B")
        rows = {}
        for n in ns:
            ta, tb, ra, rb = [], [], 0, 0
            for _ in range(a.ulang):
                off = (off + 7) % (len(pool) - 2 * n - 40)
                # A: the first token after the prefix differs from the previous request → live state does not match,
                #    the ram_snap snapshot does
                ms, ra = run(d, sys_ids + pool[off:off + n], len(sys_ids))
                ta.append(ms)
                # B: base prompt (16 tokens) is prefilled first, then extended by n → live state matches, no restore
                basep = sys_ids + pool[off + n + 3:off + n + 19]
                _, _, g = run(d, basep, len(sys_ids), raw=True)
                ext = (g[:1] if with_gen else []) + pool[off + n + 19:off + n + 19 + n]
                ms, rb = run(d, basep + ext, len(sys_ids))
                tb.append(ms)
            A, B = statistics.median(ta), statistics.median(tb)
            rows[n] = (A, B)
            print(f"  {n:>4} | {A:>8.1f}ms | {B:>6.1f}ms | {A - B:>5.1f} | {B / n:>9.2f} | {ra}/{rb}")
        restore = statistics.median(A - B for A, B in rows.values())
        b1, pad = rows[1][1], rows[65][1] - rows[64][1]
        print(f"\n▸ restore snapshot (median A−B): {restore:.1f} ms {'← TARGET' if restore >= 30 else ''}")
        print(f"▸ fixed cost of one prefill (B, n=1): {b1:.1f} ms {'← TARGET' if b1 >= 30 else ''}")
        print(f"▸ jump 64→65 tokens (padding): {pad:.1f} ms {'← TARGET' if pad >= 30 else ''}")
        print(f"▸ large-batch rate (B, n=512): {rows[512][1] / 512:.2f} ms/token")
        if restore < 30 and b1 < 30 and pad < 30:
            print("KESIMPULAN: the remaining time is ordinary prefill compute — no engine overhead worth chasing")
    finally:
        d.close()


if __name__ == "__main__":
    main()
