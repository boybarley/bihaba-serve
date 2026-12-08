#!/usr/bin/env python3
"""Bobot Supertonic 3 untuk engine native: ONNX → safetensors (sekali per model).

  ~/tts-env/bin/python scripts/supertonic_konversi.py ~/models/supertonic-3

Menulis <model>/bihaba/{text_encoder,duration_predictor,vector_estimator,vocoder}.safetensors: semua initializer
ONNX apa adanya, nama dipertahankan (engine membaca konstanta graf seperti bantalan, bentuk kepala, bobot CFG dari
sini). Butuh paket `onnx` (sudah ada di env pekerja Supertonic). Setelah ini `--tts-model <model>` memakai engine
Metal native; BIHABA_TTS_BACKEND=onnx memaksa jalur ONNX lama.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from supertonic_ekstrak import tulis_safetensors   # noqa: E402

MODUL = ("text_encoder", "duration_predictor", "vector_estimator", "vocoder")


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    mdir = Path(sys.argv[1]).expanduser()
    import onnx
    from onnx import numpy_helper
    out = mdir / "bihaba"
    out.mkdir(exist_ok=True)
    for m in MODUL:
        src = mdir / "onnx" / f"{m}.onnx"
        if not src.exists():
            print(f"✗ {src} tidak ada")
            return 1
        g = onnx.load(str(src)).graph
        inits = {t.name: numpy_helper.to_array(t) for t in g.initializer}
        tulis_safetensors(out / f"{m}.safetensors", inits)
        print(f"✓ {m}: {len(inits)} tensor, {sum(a.size for a in inits.values()) / 1e6:.2f}M → {out / (m + '.safetensors')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
