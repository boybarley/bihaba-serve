#!/usr/bin/env python3
"""Inventaris tensor sebuah folder safetensors: hanya membaca header, tidak membaca bobot, tanpa numpy.

  python3 scripts/inventaris_model.py ~/models/Inkling-2-Mini-MLX-4bit [--config]

Nama dikelompokkan (angka lapis/expert menjadi N) bersama dtype dan bentuk, jadi varian dengan bentuk berbeda (misal
expert NVFP4 di lapis 0-19 dan affine di lapis 20-23) muncul sebagai baris terpisah, dengan lapis pertama yang
memakainya. --config juga mencetak config.json.
"""
import json
import re
import struct
import sys
from collections import OrderedDict
from pathlib import Path

d = Path(sys.argv[1]).expanduser()
if "--config" in sys.argv:
    print(json.dumps(json.loads((d / "config.json").read_text()), indent=1)[:8000])
grup = OrderedDict()
n = 0
for f in sorted(d.glob("*.safetensors")):
    with open(f, "rb") as fh:
        h = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
    for k, v in h.items():
        if k == "__metadata__":
            continue
        n += 1
        pola = re.sub(r"\.\d+\.", ".N.", k)
        kunci = (f.name.split("-")[0] if f.name.startswith("mtp") else "", pola, v["dtype"], tuple(v["shape"]))
        g = grup.setdefault(kunci, {"n": 0, "contoh": k})
        g["n"] += 1
print("=== %d tensor, %d kelompok" % (n, len(grup)))
for (_, pola, dt, bentuk), g in grup.items():
    print("%5d  %-5s %-24s %-60s %s" % (g["n"], dt, list(bentuk), pola, g["contoh"] if g["contoh"] != pola else ""))
