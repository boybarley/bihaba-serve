#!/usr/bin/env python3
"""Pekerja TTS Supertonic (ONNX, SDK resmi) untuk adapter bihaba-serve. Berjalan di env Python terpisah yang punya
paket `supertonic` (mis. ~/tts-env), bukan di proses server: inti bihaba tetap tanpa dependensi.

  ~/tts-env/bin/python -I tts_worker_supertonic.py ~/models/supertonic-3

Protokol NDJSON lewat stdin/stdout (satu permintaan, satu jawaban):
  → {"text": "...", "voice": "F1", "lang": "id", "speed": 1.0, "steps": null, "out": "/tmp/x.wav"}
  ← {"ok": true, "sample_rate": 44100, "samples": N, "ms": 123.4}   (WAV PCM16 mono ditulis ke "out")
  ← {"ok": false, "error": "..."}
Baris pertama setelah siap: {"ready": true, "voices": [...], "languages": [...]}.
"""
import inspect
import json
import sys
import time
import wave
from pathlib import Path

LANGS = ["en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hi", "hr", "hu", "id", "it",
         "lt", "lv", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi"]
STD_SR = (16000, 22050, 24000, 32000, 44100, 48000)


def main() -> int:
    mdir = Path(sys.argv[1]).expanduser()
    import numpy as np
    from supertonic import TTS
    params = inspect.signature(TTS).parameters
    kw = {}
    for k in ("model_dir", "model_path", "assets_dir", "onnx_dir"):
        if k in params:
            kw[k] = str(mdir)
            break
    else:
        kw["auto_download"] = True
    tts = TTS(**kw)
    syn_params = inspect.signature(tts.synthesize).parameters
    vdir = mdir / "voice_styles"
    voices = sorted(p.stem for p in vdir.glob("*.json")) if vdir.is_dir() else ["F1", "F2", "M1", "M2"]
    styles = {}
    print(json.dumps({"ready": True, "voices": voices, "languages": LANGS}), flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            v = req.get("voice") or ("F1" if "F1" in voices else voices[0])
            if v not in voices:
                raise ValueError(f"suara {v!r} tidak ada (tersedia: {', '.join(voices)})")
            if v not in styles:
                styles[v] = tts.get_voice_style(voice_name=v)
            lang = (req.get("lang") or "en").lower()[:2]
            if lang not in LANGS:
                raise ValueError(f"bahasa {lang!r} tidak didukung Supertonic 3")
            kw = {"voice_style": styles[v], "lang": lang}
            if "speed" in syn_params and req.get("speed"):
                kw["speed"] = float(req["speed"])
            if "total_steps" in syn_params and req.get("steps"):
                kw["total_steps"] = int(req["steps"])
            t0 = time.perf_counter()
            wav, dur = tts.synthesize(req["text"], **kw)
            ms = (time.perf_counter() - t0) * 1000
            a = np.asarray(wav, dtype=np.float32).reshape(-1)
            d = float(np.asarray(dur).reshape(-1)[0]) if np.size(dur) else 0.0
            sr = getattr(tts, "sample_rate", None) or (min(STD_SR, key=lambda s: abs(s - a.size / d)) if d > 0 else 44100)
            pcm = (np.clip(a, -1.0, 1.0) * 32767.0).astype("<i2")
            with wave.open(req["out"], "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(int(sr))
                w.writeframes(pcm.tobytes())
            print(json.dumps({"ok": True, "sample_rate": int(sr), "samples": int(pcm.size), "ms": round(ms, 1)}),
                  flush=True)
        except Exception as exc:   # satu permintaan gagal tidak mematikan pekerja
            print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
