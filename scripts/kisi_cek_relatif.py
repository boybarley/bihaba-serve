#!/usr/bin/env python3
"""
Logit check for half-precision GPU engines (the profile proposed to bihaba-creator for KISI spec 4.3), next to
the package's cek_logit.py, whose tolerance is meant for float32 engines.

  python3 scripts/kisi_cek_relatif.py EMAS_FOLDER OUR_LOGITS.f32 [--q8]

EMAS_FOLDER: e.g. ~/models/Qwen3.5-0.8B-KISI/emas/qwen35_08b (ids.i32 + logit_ref64_sudut32.f64 / logit_q8_acuan64.f64).
Thresholds for the half-precision profile, set before measuring:
  - argmax identical, except at near-ties (golden gap top1−top2 ≤ 1% of that position's logit range);
  - top-5 identical as a set at ≥ 98% of positions;
  - max |difference| ≤ 5% of that position's logit range (max − min).
Standard library only (no numpy needed).
"""
from __future__ import annotations

import argparse
import heapq
import os
import struct
import sys
from array import array


def load(path, n, dtype):
    a = array(dtype)
    with open(path, "rb") as f:
        a.frombytes(f.read())
    if sys.byteorder != "little":
        a.byteswap()
    if len(a) != n:
        raise SystemExit(f"{path}: {len(a)} values, expected {n}")
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("emas")
    ap.add_argument("ours")
    ap.add_argument("--q8", action="store_true")
    a = ap.parse_args()
    emas = os.path.expanduser(a.emas)
    T = os.path.getsize(os.path.join(emas, "ids.i32")) // 4
    ref_name = "logit_q8_acuan64.f64" if a.q8 else "logit_ref64_sudut32.f64"
    V = os.path.getsize(os.path.join(emas, ref_name)) // 8 // T
    ref = load(os.path.join(emas, ref_name), T * V, "d")
    ours = load(os.path.expanduser(a.ours), T * V, "f")
    am_same = near = top5_same = 0
    worst_rel, worst_abs, worst_t = 0.0, 0.0, 0
    for t in range(T):
        r = ref[t * V:(t + 1) * V]
        o = ours[t * V:(t + 1) * V]
        lo, hi = min(r), max(r)
        rng = hi - lo or 1.0
        d = max(abs(x - y) for x, y in zip(r, o))
        if d / rng > worst_rel:
            worst_rel, worst_abs, worst_t = d / rng, d, t
        tr = heapq.nlargest(5, range(V), key=r.__getitem__)
        to = heapq.nlargest(5, range(V), key=o.__getitem__)
        if tr[0] == to[0]:
            am_same += 1
        elif r[tr[0]] - r[tr[1]] <= 0.01 * rng:
            near += 1
        top5_same += set(tr) == set(to)
    ok_am = am_same + near == T
    ok_t5 = top5_same >= 0.98 * T
    ok_rel = worst_rel <= 0.05
    print(f"{os.path.basename(emas)}{' q8' if a.q8 else ''}: T={T} V={V} | argmax same {am_same}/{T} (+{near} near-tie) "
          f"| top-5 same {top5_same}/{T} | max diff {worst_abs:.4g} = {worst_rel * 100:.2f}% of the logit range (token {worst_t})")
    print("LULUS (half-precision profile)" if ok_am and ok_t5 and ok_rel else
          "GAGAL (half-precision profile): " + ", ".join(x for x, b in (("argmax", ok_am), ("top-5", ok_t5), ("relative", ok_rel)) if not b))
    sys.exit(0 if ok_am and ok_t5 and ok_rel else 1)


if __name__ == "__main__":
    main()
