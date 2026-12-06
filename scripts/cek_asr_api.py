#!/usr/bin/env python3
"""Uji jalur STT server: prompt identik dengan mlx-audio, lalu transkripsi lewat AsrService (jalur yang sama dengan
/v1/audio/transcriptions dan `bihaba-serve transcribe`) pada klip uji banding_asr.py.

  ~/audio-env/bin/python scripts/cek_asr_api.py ~/models/Qwen3-ASR-1.7B

1. Prompt: id dari asr.prompt_text (n_pad = jumlah token encoder) harus sama persis dengan mlx-audio `_build_prompt`,
   tanpa bahasa dan dengan bahasa.
2. Transkripsi: untuk tiap klip di ~/bihaba-acuan/asr/ (id_30s, en_30s, id_5m, en_5m bila ada): WER terhadap teks
   acuan, bahasa terdeteksi, RTF. Klip dikirim juga sebagai M4A/AAC (afconvert), untuk menguji konversi format.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))
import banding_asr as B   # noqa: E402
from bihaba_serve.asr import AsrService, prompt_text   # noqa: E402
from bihaba_serve.detector import detect_model   # noqa: E402
from bihaba_serve.tokenizer import ResilientTokenizer   # noqa: E402


def acuan(nama: str) -> str:
    if nama in B.TEKS:
        return B.TEKS[nama][2]
    if nama in ("id_5m", "en_5m"):
        return B.kalimat_panjang(nama[:2], 60)
    return ""


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    mdir = Path(sys.argv[1]).expanduser()
    info = detect_model(mdir)
    print(f"model {info.name}: engine {info.engine}, asr {info.asr}")
    if not info.asr:
        return 1

    # 1. prompt
    gagal = 0
    try:
        import numpy as np
        from mlx_audio.stt import load
        m = load(str(mdir))
        tok = ResilientTokenizer(mdir, template="chatml")
        for lang in (None, "Indonesian", "English"):
            for n in (13, 390):
                ref = [int(x) for x in np.array(m._build_prompt(n, lang, None)).reshape(-1)]
                ours = tok.encode_raw(prompt_text(lang, None, n_pad=n))
                ok = ref == ours
                gagal += not ok
                print(f"   prompt bahasa={lang!s:<10} n_pad={n:<4}: {'identik ✓' if ok else 'BEDA ✗'}"
                      + ("" if ok else f"\n      mlx-audio {ref[:12]}…{ref[-12:]}\n      bihaba    {ours[:12]}…{ours[-12:]}"))
        del m
    except ImportError as exc:
        print(f"   (lewati cek prompt: {exc})")

    # 2. transkripsi
    svc = AsrService(info, REPO)
    try:
        svc.transcribe_file(B.OUT / "id_30s.wav", language=None)   # pemanasan (memuat encoder audio)
        for nama in ("id_30s", "en_30s", "id_5m", "en_5m"):
            wav = B.OUT / f"{nama}.wav"
            if not wav.exists():
                continue
            ref = acuan(nama)
            for label, path, lang in (("wav, deteksi", wav, None), ("wav, bahasa", wav, "id" if nama[:2] == "id" else "en"),
                                      ("m4a, deteksi", None, None)):
                with tempfile.TemporaryDirectory() as td:
                    if path is None:
                        path = Path(td) / f"{nama}.m4a"
                        subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", str(wav), str(path)],
                                       capture_output=True)
                        if not path.exists():
                            print(f"   {nama:<7} {label:<14}: (afconvert tidak bisa membuat m4a, lewati)")
                            continue
                    t = time.perf_counter()
                    r = svc.transcribe_file(path, language=lang)
                    wall = time.perf_counter() - t
                w = B.wer(ref, r["text"]) if ref else float("nan")
                print(f"   {nama:<7} {label:<14}: WER {w:5.1f}% | bahasa {r['language']!s:<10} | "
                      f"{r['duration']:6.1f} s audio, {wall:5.2f} s ({r['duration'] / wall:4.1f}× real-time) | "
                      f"{r['text'][:70]!r}")
    finally:
        svc.close()
    print("✓ prompt identik" if not gagal else f"✗ {gagal} prompt berbeda dari mlx-audio")
    return 1 if gagal else 0


if __name__ == "__main__":
    sys.exit(main())
