#!/usr/bin/env python3
"""Ratakan awal data shard .safetensors ke kelipatan 64 byte (spasi di akhir header JSON; sesuai spesifikasi).

  python3 scripts/align_safetensors.py ~/models/Qwen4-35B-A3B-4bit [--cek]

Engine bihaba memetakan shard langsung ke buffer Metal (zero-copy). Tensor yang awalnya tidak selaras 4 byte harus
disalin saat load (pesan "[note] N tensors copied for alignment"): load lebih lama dan RAM terpakai dua kali. Beberapa
checkpoint mlx-lm (mis. Qwen4-35B-A3B-4bit: 6 dari 7 shard) punya panjang header yang membuat semua tensornya
tidak selaras. Isi tensor tidak berubah (offset tensor relatif terhadap awal data); mlx-lm, PyTorch dan HF tetap
membacanya. Setiap shard ditulis ulang lewat file sementara di folder yang sama (butuh ruang kosong ±1 shard).
--cek: hanya laporkan, tidak mengubah apa pun.
"""
from __future__ import annotations

import json
import os
import shutil
import struct
import sys
from pathlib import Path


def align_dir(model_dir: Path, cek: bool) -> int:
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        print(f"Tidak ada .safetensors di {model_dir}")
        return 1
    for fp in shards:
        with fp.open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            data_off = 8 + hlen
            if data_off % 64 == 0:
                print(f"✓ {fp.name}: sudah selaras (data_off={data_off})")
                continue
            pad = 64 - data_off % 64
            if cek:
                print(f"✗ {fp.name}: data_off={data_off} (mod 4 = {data_off % 4}) — perlu +{pad} B")
                continue
            hdr = f.read(hlen)
            json.loads(hdr)   # header harus JSON valid sebelum ditulis ulang
            size = fp.stat().st_size
            if shutil.disk_usage(fp.parent).free < size + (1 << 30):
                print(f"✗ {fp.name}: ruang disk kurang (butuh ±{size / 1e9:.1f} GB kosong)")
                return 1
            tmp = fp.with_suffix(".safetensors.align_tmp")
            with tmp.open("wb") as out:
                out.write(struct.pack("<Q", hlen + pad))
                out.write(hdr)
                out.write(b" " * pad)
                shutil.copyfileobj(f, out, 64 << 20)
            if tmp.stat().st_size != size + pad:
                tmp.unlink()
                print(f"✗ {fp.name}: ukuran hasil salah, file asli tidak diubah")
                return 1
        os.replace(tmp, fp)
        print(f"✓ {fp.name}: +{pad} B → data_off={data_off + pad}")
    return 0


def main() -> int:
    args = sys.argv[1:]
    cek = "--cek" in args
    dirs = [a for a in args if a != "--cek"]
    if not dirs:
        print(__doc__)
        return 1
    rc = 0
    for d in dirs:
        p = Path(d).expanduser().resolve()
        print(f"▸ {p.name}")
        rc |= align_dir(p, cek)
    return rc


if __name__ == "__main__":
    sys.exit(main())
