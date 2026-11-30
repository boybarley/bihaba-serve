#!/usr/bin/env python3
"""Bandingkan keluaran vision bihaba dengan acuan mlx-vlm (file float32 mentah), tanpa dependensi.

  python3 scripts/cek_vision.py <bihaba.f32> <acuan.f32> [toleransi_maks]
Cetak jumlah elemen, selisih maksimum & rata-rata, dan indeks selisih terbesar. Keluar 0 bila maks ≤ toleransi.
"""
import array
import sys


def load(p):
    a = array.array("f")
    with open(p, "rb") as f:
        a.frombytes(f.read())
    return a


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    tol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-5
    if len(a) != len(b):
        print(f"✗ jumlah elemen beda: bihaba {len(a)} vs acuan {len(b)}")
        return 1
    mx, imx, tot = 0.0, 0, 0.0
    for i, (x, y) in enumerate(zip(a, b)):
        d = abs(x - y)
        tot += d
        if d > mx:
            mx, imx = d, i
    same = sum(1 for x, y in zip(a, b) if x == y)
    print(f"elemen {len(a)} | identik bit {same} ({100.0 * same / len(a):.2f}%) | maks |Δ| {mx:.3g} di [{imx}] "
          f"(bihaba {a[imx]:.6g}, acuan {b[imx]:.6g}) | rata-rata |Δ| {tot / len(a):.3g}")
    ok = mx <= tol
    print("✓ COCOK" if ok else f"✗ melebihi toleransi {tol}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
