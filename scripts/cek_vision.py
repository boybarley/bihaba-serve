#!/usr/bin/env python3
"""Bandingkan keluaran vision bihaba dengan acuan mlx-vlm (file float32 mentah), tanpa dependensi.

  python3 scripts/cek_vision.py <bihaba.f32> <acuan.f32> [toleransi_maks]      # preprocessing: harus ~identik
  python3 scripts/cek_vision.py <bihaba.f32> <acuan.f32> --cos 0.999            # keluaran ViT: kemiripan kosinus
Cetak jumlah elemen, selisih maksimum & rata-rata, galat relatif L2 dan kemiripan kosinus.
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
    cos_min = None
    if "--cos" in sys.argv:
        cos_min = float(sys.argv[sys.argv.index("--cos") + 1])
        tol = float("inf")
    else:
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
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    nd = sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5
    cos = dot / (na * nb) if na > 0 and nb > 0 else 0.0
    print(f"kemiripan kosinus {cos:.6f} | galat relatif L2 {nd / nb if nb > 0 else 0.0:.4%} | norma bihaba {na:.4g} acuan {nb:.4g}")
    ok = mx <= tol and (cos_min is None or cos >= cos_min)
    print("✓ COCOK" if ok else ("✗ di bawah batas kosinus" if cos_min is not None else f"✗ melebihi toleransi {tol}"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
