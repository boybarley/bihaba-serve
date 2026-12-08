#!/usr/bin/env python3
"""Ratakan awal data shard .safetensors ke kelipatan 64 byte (sama dengan `bihaba-serve align`; satu implementasi di
python/bihaba_serve/align.py).

  python3 scripts/align_safetensors.py ~/models/Qwen4-35B-A3B-4bit [--cek] [--verify]

Engine bihaba memetakan shard langsung ke buffer Metal (zero-copy). Tensor yang tidak selaras harus disalin saat load
(pesan "[note] N tensors copied for alignment"): load lebih lama dan RAM terpakai dua kali. Shard ditulis ulang
sebagai salinan + fsync + rename atomik (bukan di tempat): pembaca yang sedang memetakan file lama tidak terganggu,
dan bila terhenti di tengah, file asli tetap utuh. Isi tensor tidak berubah. Butuh ruang kosong ±1 shard.
--cek: hanya laporkan. --verify: SHA-256 blok data sebelum/sesudah dibandingkan sebelum file diganti.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from bihaba_serve.align import align_model_dir   # noqa: E402


def main() -> int:
    args = sys.argv[1:]
    dirs = [a for a in args if not a.startswith("--")]
    if not dirs:
        print(__doc__)
        return 1
    rc = 0
    for d in dirs:
        rc |= align_model_dir(d, verify="--verify" in args, check="--cek" in args or "--check" in args)
    return rc


if __name__ == "__main__":
    sys.exit(main())
