#!/usr/bin/env python3
"""Bandingkan engine bihaba-inkling dengan acuan mlx-vlm.

  python3 scripts/cek_inkling.py ~/models/Inkling-2-Mini-MLX-4bit [--prompt prosa] [--n 64]

1. Keadaan per kunjungan: engine dijalankan dengan --dump atas input_ids prompt (token satu per satu) dan
   dibandingkan dengan ~/bihaba-acuan/inkling/<model>/dump_<prompt>.npz (scripts/dump_inkling.py): kosinus dan
   selisih relatif per kunjungan, untuk tiap posisi. Kunjungan pertama yang menyimpang ditunjukkan.
2. Greedy: token engine dibandingkan dengan token mlx-vlm di acuan.json (scripts/acuan_inkling.py), dan kecepatan
   decode dengan decode median mlx-vlm.
Butuh numpy (pakai ~/ink-env/bin/python).
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    a = sys.argv[1:]
    model = Path(a[0]).expanduser()
    nama = a[a.index("--prompt") + 1] if "--prompt" in a else "prosa"
    n = int(a[a.index("--n") + 1]) if "--n" in a else 64
    acuan_dir = Path.home() / "bihaba-acuan" / "inkling" / model.name
    acuan = json.loads((acuan_dir / "acuan.json").read_text())
    ids = acuan["prompt"][nama]["input_ids"]
    ref_tok = acuan["prompt"][nama]["token"]
    dump = Path("/tmp/inkling_engine_dump.bin")
    cmd = [str(REPO / "build" / "bihaba-inkling"), str(model), "--ids", " ".join(map(str, ids)), "--n", str(n),
           "--dump", str(dump)]
    env = {"BIHABA_SHADER_DIR": str(REPO / "build"), "PATH": "/usr/bin:/bin"}
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    print(r.stderr.strip())
    if r.returncode != 0:
        print(r.stdout)
        return 1
    m = re.search(r"▸ inkling ids:(.*)", r.stdout)
    toks = [int(x) for x in m.group(1).split()]

    npz = acuan_dir / f"dump_{nama}.npz"
    ok = True
    if npz.exists():
        ref = np.load(npz)["visit"]                       # [49, T, D]
        nv, T, D = ref.shape
        eng = np.fromfile(dump, np.float32).reshape(T, nv, D).transpose(1, 0, 2)
        print(f"▸ keadaan per kunjungan ({T} posisi): kosinus minimum per kunjungan, selisih relatif maks")
        first_bad = None
        for v in range(nv):
            e, rf = eng[v].astype(np.float64), ref[v].astype(np.float64)
            cos = (e * rf).sum(-1) / (np.linalg.norm(e, axis=-1) * np.linalg.norm(rf, axis=-1) + 1e-30)
            rel = np.abs(e - rf).max(-1) / (np.abs(rf).max(-1) + 1e-30)
            worst = int(cos.argmin())
            tanda = "" if cos.min() > 0.999 else "  <-- menyimpang"
            if tanda and first_bad is None:
                first_bad = v
            if v < 8 or v % 6 == 0 or v == nv - 1 or tanda:
                print(f"  kunjungan {v:2d}: kos min {cos.min():.6f} (posisi {worst}), rel maks {rel.max():.3g}{tanda}")
        if first_bad is not None:
            print(f"✗ menyimpang pertama di kunjungan {first_bad}")
            ok = False
    else:
        print(f"(tidak ada {npz}, lewati banding per kunjungan)")

    same = 0
    while same < min(len(toks), len(ref_tok)) and toks[same] == ref_tok[same]:
        same += 1
    print(f"▸ greedy: {same}/{min(len(toks), len(ref_tok))} token sama dengan mlx-vlm")
    if same < min(len(toks), len(ref_tok)):
        print(f"  engine {toks[same:same + 6]} vs mlx-vlm {ref_tok[same:same + 6]}")
        ok = False
    dm = re.search(r"decode \d+ token, ([\d.]+) tok/s", r.stderr)
    ref_dec = sorted(v["decode_tps"] for v in acuan["prompt"].values())[1]
    if dm:
        print(f"▸ decode {dm.group(1)} tok/s vs mlx-vlm {ref_dec} tok/s (median acuan)")
    print("LULUS" if ok else "BELUM")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
