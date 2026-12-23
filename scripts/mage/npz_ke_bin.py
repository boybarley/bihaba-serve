#!/usr/bin/env python3
"""Ubah acuan .npz (dump_dit32.py) menjadi folder yang dibaca engine bihaba-mage: <nama>.f32 (float32 LE) + index.json.

    ~/mage-env/bin/python scripts/mage/npz_ke_bin.py ~/bihaba-acuan/mageflow/blok32_1024.npz

Hasil: ~/bihaba-acuan/mageflow/blok32_1024/ (folder di samping file .npz).
"""
import json
import os
import sys

import numpy as np


def main():
    src = os.path.expanduser(sys.argv[1])
    dst = os.path.splitext(src)[0]
    os.makedirs(dst, exist_ok=True)
    idx = {}
    with np.load(src) as z:
        for k in z.files:
            a = z[k]
            if a.dtype.kind not in "fiu":
                continue
            a = np.ascontiguousarray(a, dtype="<f4")
            a.tofile(os.path.join(dst, k + ".f32"))
            idx[k] = list(a.shape)
    with open(os.path.join(dst, "index.json"), "w") as f:
        json.dump(idx, f, indent=1)
    print("OK", dst, len(idx), "larik")


if __name__ == "__main__":
    main()
