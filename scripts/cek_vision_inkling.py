#!/usr/bin/env python3
"""Cek vision engine bihaba-inkling terhadap acuan mlx-vlm (scripts/acuan_vision_inkling.py).

  ~/ink-env/bin/python scripts/cek_vision_inkling.py ~/models/Inkling-2-Mini-MLX-4bit [--nama X]

--nama X: acuan vision_X (acuan_vision_inkling.py --gambar G --nama X); ambangnya greedy 64 token identik
(fitur hanya dilaporkan: pada gambar besar derau mlx sendiri sudah di bawah 0.999, lihat banding_vit.py).

Engine dijalankan dengan input_ids acuan (sudah berisi token gambar) dan gambar uji yang sama. Dibandingkan per baris:
emb (setelah pre_layernorm), lapis0, akhir (setelah semua lapis ViT), fitur (yang disisipkan ke model teks); lalu
greedy 64 token. Lulus (ditetapkan sebelum engine ditulis): fitur kosinus minimum >= 0.999 dan greedy identik.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
N_GREEDY = 64   # ambang: 64 token greedy identik (acuan mlx-vlm menyimpan satu token lebih, token itu tidak dinilai)


def kos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-30)


def main() -> int:
    model = Path(sys.argv[1]).expanduser()
    acuan_dir = Path.home() / "bihaba-acuan" / "inkling" / model.name
    nama = sys.argv[sys.argv.index("--nama") + 1] if "--nama" in sys.argv else ""
    akhiran = f"_{nama}" if nama else ""
    j = json.loads((acuan_dir / f"vision{akhiran}.json").read_text())
    z = np.load(acuan_dir / f"vision{akhiran}.npz")
    ambang_fitur = 0.999 if not nama else 0.0   # gambar lain: fitur hanya dilaporkan (ambang = greedy)
    dump = Path("/tmp/inkling_vision_dump.bin")
    cmd = [str(REPO / "build" / "bihaba-inkling"), str(model), "--ids", " ".join(map(str, j["input_ids"])),
           "--n", str(N_GREEDY), "--gambar", j["gambar"], "--dump-vision", str(dump)]
    env = {"BIHABA_SHADER_DIR": str(REPO / "build"), "PATH": "/usr/bin:/bin"}
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    print(r.stderr.strip())
    if r.returncode != 0:
        print(r.stdout)
        return 1
    toks = [int(x) for x in re.search(r"▸ inkling ids:(.*)", r.stdout).group(1).split()]
    N, D = z["emb"].shape
    count, DT = z["fitur"].shape
    raw = np.fromfile(dump, np.float32)
    if raw.size != 3 * N * D + count * DT:
        print(f"✗ ukuran dump {raw.size} != {3 * N * D + count * DT} (grid berbeda?)")
        return 1
    ok = True
    o = 0
    for nama, n, d in (("emb", N, D), ("lapis0", N, D), ("akhir", N, D), ("fitur", count, DT)):
        e = raw[o:o + n * d].reshape(n, d)
        o += n * d
        c = kos(e, z[nama])
        rel = np.abs(e - z[nama]).max() / (np.abs(z[nama]).max() + 1e-30)
        tanda = ""
        if nama == "fitur":
            if ambang_fitur:
                tanda = "  ✓" if c.min() >= ambang_fitur else f"  ✗ di bawah {ambang_fitur}"
                ok &= c.min() >= ambang_fitur
        print(f"  {nama:7s} kos min {c.min():.6f} (baris {int(c.argmin())}), rata-rata {c.mean():.6f}, rel maks {rel:.3g}{tanda}")
    l0 = acuan_dir / ("vision_l0.npz" if not nama else "tidak_ada")
    f0 = Path(str(dump) + ".l0")
    if l0.exists() and f0.exists():   # lapis 0 langkah demi langkah (acuan_vision_dalam.py)
        z0 = np.load(l0)
        FF = z0["f1"].shape[1]
        raw0 = np.fromfile(f0, np.float32)
        print("▸ lapis 0 langkah demi langkah: kosinus minimum, persis sama")
        o = 0
        for nama in ("ln1", "q", "k", "v", "qr", "kr", "att", "o", "x1", "ln2", "f1", "g", "f2", "x2"):
            d = FF if nama in ("f1", "g") else D
            e = raw0[o:o + N * d].reshape(N, d)
            o += N * d
            c = kos(e, z0[nama])
            print(f"  {nama:4s} kos min {c.min():.7f} (baris {int(c.argmin())}), persis sama {100 * np.mean(e == z0[nama]):6.2f}%")
    ref = j["token"][:N_GREEDY]
    same = 0
    while same < min(len(toks), len(ref)) and toks[same] == ref[same]:
        same += 1
    print(f"▸ greedy: {same}/{len(ref)} token sama dengan mlx-vlm")
    if same < len(ref):
        print(f"  engine {toks[same:same + 6]} vs mlx-vlm {ref[same:same + 6]}")
        ok = False
    print(f"▸ mlx-vlm: ViT {j['vit_ms']} ms, prefill {j['prefill_tps']} tok/s, decode {j['decode_tps']} tok/s")
    print("LULUS" if ok else "BELUM")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
