#!/usr/bin/env python3
"""Engine Inkling dari file KISI 4.4 (keluarga 4) harus sama persis dengan dari folder MLX.

  python3 scripts/cek_inkling_kisi.py ~/models/Inkling-2-Mini-MLX-4bit ~/models/Inkling-2-Mini-kisi-4bit.kisi4

1. Pembaca kedua (engines/kisi/kisi_reader.h, --spek 4.4): kit 5 dan kit 4 dari ~/kisi-format (bila ada), lalu
   verify file KISI (SHA-256 setiap tensor).
2. Untuk setiap prompt acuan (~/bihaba-acuan/inkling/<folder>/acuan.json dan vision.json): build/bihaba-inkling
   dijalankan dari folder dan dari file KISI dengan token yang sama, greedy 64 token.

Ambang (ditetapkan sebelum diukur): LULUS bila
  - kit 5 44/44 dan Level 2 4/4, kit 4 (dengan override 4.4) 99/99 dan Level 2 21/21, verify ok;
  - setiap prompt: 64/64 token sama DAN dump keadaan per kunjungan identik byte demi byte (bobotnya byte yang sama,
    jadi angka harus identik, bukan sekadar mirip);
  - decode dari KISI >= 0,95 x decode dari folder (jalan berurutan, jadi beda kecil = derau);
  - muat tanpa salin (file KISI dengan tensor rata 16 KiB, mlx_ke_kisi.py 0.5.1): >= 15 GB dipetakan, memori proses
    KISI <= memori proses folder - 10 GB, dan waktu muat KISI <= 1,0 s (cache file panas, prompt kedua dan seterusnya).
    File KISI lama (rata 64 byte) tetap benar tetapi disalin: baris ini lalu GAGAL sampai file dibuat ulang.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FORMAT = Path.home() / "kisi-format"


def jalan(model: Path, ids: list, gambar, dump: Path, n: int):
    cmd = [str(REPO / "build" / "bihaba-inkling"), str(model), "--ids", " ".join(map(str, ids)), "--n", str(n),
           "--dump", str(dump)]
    if gambar:
        cmd += ["--gambar", str(gambar)]
    env = {"BIHABA_SHADER_DIR": str(REPO / "build"), "PATH": "/usr/bin:/bin"}
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        print(r.stderr.strip()[-2000:])
        return None, 0.0, 0.0, 0.0, 0.0
    toks = [int(x) for x in re.search(r"▸ inkling ids:(.*)", r.stdout).group(1).split()]
    dec = re.search(r"decode \d+ token, ([\d.]+) tok/s", r.stderr)
    muat = re.search(r"dimuat dalam ([\d.]+) s", r.stderr)
    mem = re.search(r"phys_footprint\): ([\d.]+) GB", r.stderr)
    pet = re.search(r"([\d.]+) GB dipetakan tanpa salin", r.stderr)
    return (toks, float(dec.group(1)) if dec else 0.0, float(muat.group(1)) if muat else 0.0,
            float(mem.group(1)) if mem else 0.0, float(pet.group(1)) if pet else 0.0)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def pembaca(kisi: Path, tmp: Path) -> bool:
    exe = tmp / "kisi_cek"
    r = subprocess.run(["clang++", "-std=c++17", "-O2", "-o", str(exe), str(REPO / "engines/kisi/kisi_cek.cpp")],
                       capture_output=True, text=True)
    if r.returncode:
        print(r.stderr[-1500:])
        return False
    ok = True
    kes = FORMAT / "kesesuaian"
    if (kes / "jalankan.py").exists():
        for nama, argv, harap in (
                ("kit 5", ["vektor44"], ("44/ 44  PASS", "4/4 value digests match")),
                ("kit 4 (override 4.4)", ["vektor43", "--override", "vektor44/MANIFEST.json"],
                 ("99/ 99  PASS", "21/21 value digests match"))):
            r = subprocess.run([sys.executable, "-I", "jalankan.py"] + argv +
                               ["--reader", "cpp=%s check {} --spek 4.4" % exe, "--dump", "cpp=%s dump {} --spek 4.4" % exe],
                               cwd=kes, capture_output=True, text=True)
            lulus = all(h in r.stdout for h in harap)
            ok &= lulus
            print("▸ pembaca C++ %s: %s" % (nama, "lulus" if lulus else "GAGAL\n" + r.stdout[-1500:]))
    else:
        print("▸ (kit kesesuaian dilewati: %s tidak ada)" % FORMAT)
    r = subprocess.run([str(exe), "verify", str(kisi), "--spek", "4.4"], capture_output=True, text=True)
    print("▸ pembaca C++ verify: " + (r.stdout.strip() or r.stderr.strip()))
    return ok and r.returncode == 0


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    folder, kisi = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
    n = 64
    acuan = Path.home() / "bihaba-acuan" / "inkling" / folder.name
    prompt = [(k, v["input_ids"], None) for k, v in json.loads((acuan / "acuan.json").read_text())["prompt"].items()]
    if (acuan / "vision.json").exists():
        v = json.loads((acuan / "vision.json").read_text())
        prompt.append(("vision", v["input_ids"], v["gambar"]))
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        ok = pembaca(kisi, tmp)
        muat_kisi, mem_ok = [], True
        for nama, ids, gambar in prompt:
            a, da, ma, xa, _ = jalan(folder, ids, gambar, tmp / "a.bin", n)
            b, db, mb, xb, pb = jalan(kisi, ids, gambar, tmp / "b.bin", n)
            muat_kisi.append(mb)
            mem_ok &= pb >= 15.0 and xb <= xa - 10.0
            if a is None or b is None:
                print("▸ %s: engine GAGAL" % nama)
                ok = False
                continue
            k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            sama = sha(tmp / "a.bin") == sha(tmp / "b.bin")
            cepat = db >= 0.95 * da
            ok &= k >= n and sama and cepat
            print("▸ %-8s %d tok: greedy %d/%d sama, dump %s; decode %.1f (folder) vs %.1f (KISI) tok/s; "
                  "dimuat %.1f vs %.1f s; memori %.1f vs %.1f GB, %.1f GB tanpa salin"
                  % (nama, len(ids), k, n, "identik" if sama else "BEDA", da, db, ma, mb, xa, xb, pb))
        panas = muat_kisi[1:] or muat_kisi
        cepat_muat = max(panas) <= 1.0
        print("▸ muat tanpa salin: %s (muat KISI %s s)" % ("lulus" if mem_ok and cepat_muat else "GAGAL",
                                                          ", ".join("%.1f" % x for x in muat_kisi)))
        ok &= mem_ok and cepat_muat
    print("▸ " + ("LULUS" if ok else "GAGAL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
