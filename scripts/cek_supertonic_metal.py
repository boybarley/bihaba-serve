#!/usr/bin/env python3
"""Cek ujung ke ujung Supertonic 3 native (stdlib saja):

  python3 scripts/cek_supertonic_metal.py ~/models/supertonic-3 [~/bihaba-acuan/supertonic]

1. Praproses + indexer (python/bihaba_serve/supertonic_text.py) atas kalimat acuan → id harus sama persis dengan
   in_text_ids yang direkam dari SDK resmi (ref/text_encoder_0.npz).
2. Engine `bihaba-supertonic --serve` dengan id itu, suara & kecepatan acuan → durasi harus sama dengan SDK
   (meta.json); waktu tiap tahap dan kelipatan real-time dicetak; WAV ke /tmp/supertonic_metal.wav.
3. Lewat adapter (SupertonicMetalBackend): teks dua paragraf → pemotongan + jeda; WAV ke /tmp/supertonic_metal_2.wav.
Derau awal acak (bukan derau numpy SDK), jadi gelombang tidak dibandingkan sampel per sampel: dengarkan WAV-nya.
"""
from __future__ import annotations

import ast
import io
import json
import struct
import sys
import tempfile
import time
import wave
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from bihaba_serve.supertonic_text import Indexer, preprocess   # noqa: E402


def npz_ints(path: Path, key: str) -> list[int]:
    with zipfile.ZipFile(path) as z:
        b = z.read(key + ".npy")
    hl = struct.unpack("<H", b[8:10])[0] if b[6] == 1 else struct.unpack("<I", b[8:12])[0]
    p = 10 if b[6] == 1 else 12
    hdr = ast.literal_eval(b[p:p + hl].decode("latin1"))
    data = b[p + hl:]
    if hdr["descr"] != "<i8":
        raise ValueError(f"{key}: dtype {hdr['descr']}")
    return list(struct.unpack(f"<{len(data) // 8}q", data))


def wav16(path: str, pcm: bytes, sr: int) -> None:
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(pcm)


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    mdir = Path(sys.argv[1]).expanduser()
    adir = Path(sys.argv[2]).expanduser() if len(sys.argv) > 2 else Path.home() / "bihaba-acuan" / "supertonic"
    meta = json.loads((adir / "ref" / "meta.json").read_text())
    ok_all = True

    idx = Indexer(mdir / "onnx" / "unicode_indexer.json")
    ids = idx.ids(preprocess(meta["kalimat"], meta["bahasa"]))
    ref = npz_ints(adir / "ref" / "text_encoder_0.npz", "in_text_ids")
    same = ids == ref
    ok_all &= same
    print(f"▸ praproses + indexer: {len(ids)} id vs SDK {len(ref)} → {'✓ sama persis' if same else '✗ BEDA'}")
    if not same:
        print("   kita:", ids[:40], "\n   SDK: ", ref[:40])

    from bihaba_serve.tts import SupertonicMetalBackend
    t0 = time.perf_counter()
    be = SupertonicMetalBackend(mdir)
    print(f"▸ engine siap {time.perf_counter() - t0:.2f} s (muat bobot {be.load_ms} ms) | suara: "
          + ", ".join(v["id"] for v in be.voices()))
    try:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "a.pcm"
            speed = 1.05   # bawaan SDK, dipakai saat acuan direkam
            for k in range(2):   # 1 pemanasan
                be.proc.stdin.write(json.dumps({"ids": ids, "voice": meta["suara"], "speed": speed, "steps": 8, "seed": 1,
                                                "out": str(out)}) + "\n")
                be.proc.stdin.flush()
                r = json.loads(be.proc.stdout.readline())
                if not r.get("ok"):
                    print("✗", r.get("error")); return 1
            rel = abs(r["dur"] - meta["durasi"]) / meta["durasi"]
            ok_all &= rel <= 1e-4
            audio_s = r["samples"] / r["sample_rate"]
            print(f"▸ satu potongan: durasi {r['dur']:.6f} s vs SDK {meta['durasi']:.6f} s (selisih relatif {rel:.1e}) "
                  f"{'✓' if rel <= 1e-4 else '✗'}")
            print(f"   {audio_s:.2f} s audio dalam {r['ms']:.0f} ms ({audio_s * 1000 / r['ms']:.0f}× real-time) | "
                  f"teks+durasi {r['te_ms']:.0f} ms, flow 8 langkah {r['ve_ms']:.0f} ms, vocoder {r['voc_ms']:.0f} ms")
            wav16("/tmp/supertonic_metal.wav", out.read_bytes(), r["sample_rate"])
            print("   → /tmp/supertonic_metal.wav")
        teks = (meta["kalimat"] + "\n\nKapal cepat berangkat setiap pagi pukul delapan. "
                "Perjalanan menuju Sabang memakan waktu sekitar empat puluh lima menit.")
        t1 = time.perf_counter()
        pcm = be.synthesize(teks, meta["suara"], meta["bahasa"], 1.0)
        dt = time.perf_counter() - t1
        sec = len(pcm) / 2 / be.sample_rate
        print(f"▸ adapter, 2 paragraf: {sec:.2f} s audio dalam {dt * 1000:.0f} ms ({sec / dt:.0f}× real-time)")
        wav16("/tmp/supertonic_metal_2.wav", pcm, be.sample_rate)
        print("   → /tmp/supertonic_metal_2.wav")
    finally:
        be.close()
    print("✓ LULUS" if ok_all else "✗ ADA YANG GAGAL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
