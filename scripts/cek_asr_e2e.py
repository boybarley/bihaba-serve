#!/usr/bin/env python3
"""ASR ujung-ke-ujung: bihaba (encoder Metal + decoder Qwen3, injeksi embedding audio) vs mlx-audio, bobot sama.

  ~/audio-env/bin/python scripts/cek_asr_e2e.py ~/models/Qwen3-ASR-1.7B-8bit ~/bihaba-acuan/asr/id_30s.wav [--language Indonesian]

Prompt dibangun dengan tokenizer & _build_prompt mlx-audio (jumlah <|audio_pad|> = token encoder), dikirim ke engine
sebagai id (`--asr-test WAV --ids FILE`); engine mengembalikan id keluaran (JSON) dan waktu per tahap. Teks kedua sisi
dibandingkan dengan teks acuan klip (banding_asr.py) bila nama klip dikenal.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import banding_asr as B   # noqa: E402  (TEKS, kalimat_panjang, wer)


def teks_acuan(nama: str) -> str:
    if nama in B.TEKS:
        return B.TEKS[nama][2]
    if nama == "id_5m":
        return B.kalimat_panjang("id", 60)
    if nama == "en_5m":
        return B.kalimat_panjang("en", 60)
    return ""


def main() -> None:
    args = sys.argv[1:]
    lang, engine = None, str(REPO / "build" / "bihaba-transformer")
    if "--language" in args:
        i = args.index("--language"); lang = args[i + 1]; del args[i:i + 2]
    if "--engine" in args:
        i = args.index("--engine"); engine = args[i + 1]; del args[i:i + 2]
    if len(args) < 2:
        sys.exit(__doc__)
    model, wav = (str(Path(a).expanduser()) for a in args[:2])
    nama = Path(wav).stem
    if lang is None:
        lang = "Indonesian" if nama.startswith("id") else ("English" if nama.startswith("en") else None)

    import numpy as np
    from mlx_audio.stt import load
    from mlx_audio.stt.utils import load_audio

    m = load(model)
    audio = np.array(load_audio(wav)).astype(np.float32).reshape(-1)
    _, _, n_audio = m._preprocess_audio(audio)
    ids = [int(x) for x in np.array(m._build_prompt(n_audio, lang, None)).reshape(-1)]

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(" ".join(map(str, ids))); idf = f.name
    max_new = 4096
    cmd = [engine, model, "--asr-test", wav, "--ids", idf, "--max-tokens", str(max_new),
           "--max-seq", str(len(ids) + max_new + 64), "--prefill-chunk", "2048"]
    env = dict(os.environ, BIHABA_SHADER_DIR=str(REPO / "build"))
    t = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    t_eng = time.perf_counter() - t
    os.unlink(idf)
    line = next((l for l in r.stdout.splitlines() if l.startswith("ASR:")), None)
    if r.returncode != 0 or line is None:
        sys.exit(f"engine gagal ({r.returncode}):\n{r.stderr[-3000:]}\n{r.stdout[-1000:]}")
    js = json.loads(line[4:])
    teks_b = m._tokenizer.decode(js["ids"], skip_special_tokens=True)
    if "<asr_text>" in teks_b:
        teks_b = teks_b.split("<asr_text>", 1)[1]

    kw = {"language": lang} if lang else {}
    m.generate(audio, **kw)   # pemanasan
    t = time.perf_counter(); res = m.generate(audio, **kw); t_mlx = time.perf_counter() - t
    teks_m = res.text

    dur = len(audio) / 16000.0
    n_out = len(js["ids"])
    tot_b = js["mel_ms"] + js["enc_wall_ms"] + js["prefill_ms"] + js["decode_ms"]   # tanpa muat model (mlx juga)
    print(f"klip {nama}  {dur:.1f} s  |  prompt {js['prompt']} id ({js['audio_tok']} audio)  |  bahasa {lang}")
    print(f"bihaba : mel {js['mel_ms']:.0f} ms | encoder {js['enc_wall_ms']:.0f} ms (GPU {js['enc_gpu_ms']:.0f}) | prefill {js['prefill_ms']:.0f} ms | "
          f"decode {n_out} tok {js['decode_ms']:.0f} ms ({n_out / max(js['decode_ms'], 1e-9) * 1e3:.1f} tok/s) | "
          f"jumlah {tot_b / 1e3:.2f} s → RTF {dur / (tot_b / 1e3):.1f}×  (proses engine {t_eng:.1f} s termasuk muat)")
    print(f"mlx    : {t_mlx:.2f} s → RTF {dur / t_mlx:.1f}× | token {getattr(res, 'generation_tokens', '-')}")
    ref = teks_acuan(nama)
    if ref:
        print(f"WER    : bihaba {B.wer(ref, teks_b):.1f}% | mlx-audio {B.wer(ref, teks_m):.1f}%")
    print(f"sama persis dengan mlx-audio: {'YA' if teks_b.strip() == teks_m.strip() else 'TIDAK'}")
    print(f"bihaba : {teks_b[:160]!r}")
    print(f"mlx    : {teks_m[:160]!r}")


if __name__ == "__main__":
    main()
