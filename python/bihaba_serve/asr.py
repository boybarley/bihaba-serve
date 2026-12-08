"""Speech-to-text (Qwen3-ASR) untuk /v1/audio/transcriptions dan `bihaba-serve transcribe`.

Engine transformer menjalankan encoder audio + decoder di Metal (1.8.5.dev6). Di sini: konversi audio ke WAV 16 kHz
mono (afconvert bawaan macOS), prompt Qwen3-ASR dengan satu <|audio_pad|> (engine memperluasnya menjadi N token
encoder), lalu pemisahan "language X<asr_text>transkrip".

Format prompt mengikuti mlx-audio `_build_prompt`:
  <|im_start|>system\\n{konteks}<|im_end|>\\n<|im_start|>user\\n<|audio_start|><|audio_pad|>…<|audio_end|><|im_end|>\\n
  <|im_start|>assistant\\n[language {Bahasa}<asr_text>]
"""
from __future__ import annotations

import array
import json
import math
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path

from .daemon import EngineDaemon
from .detector import ModelInfo

SAMPLE_RATE = 16000
# kode ISO-639-1 (gaya OpenAI) → nama bahasa Qwen3-ASR
ISO_LANG = {
    "id": "Indonesian", "en": "English", "zh": "Chinese", "yue": "Cantonese", "ar": "Arabic", "de": "German",
    "fr": "French", "es": "Spanish", "pt": "Portuguese", "it": "Italian", "ko": "Korean", "ru": "Russian",
    "th": "Thai", "vi": "Vietnamese", "ja": "Japanese", "tr": "Turkish", "hi": "Hindi", "ms": "Malay",
    "nl": "Dutch", "sv": "Swedish", "da": "Danish", "fi": "Finnish", "pl": "Polish", "cs": "Czech",
    "fil": "Filipino", "tl": "Filipino", "fa": "Persian", "el": "Greek", "ro": "Romanian", "hu": "Hungarian",
    "mk": "Macedonian",
}
NAME_ISO = {v.lower(): k for k, v in ISO_LANG.items()}


class AsrError(ValueError):
    pass


def prompt_text(lang: str | None, context: str | None, n_pad: int = 1) -> str:
    """Prompt Qwen3-ASR (mlx-audio `_build_prompt`). Server memakai n_pad = 1; engine memperluasnya."""
    sys_c = (context.strip() + "\n") if context and context.strip() else ""
    return (f"<|im_start|>system\n{sys_c}<|im_end|>\n"
            f"<|im_start|>user\n<|audio_start|>{'<|audio_pad|>' * n_pad}<|audio_end|><|im_end|>\n<|im_start|>assistant\n"
            + (f"language {lang}<asr_text>" if lang else ""))


def to_wav16k(src: Path, dst: Path) -> None:
    """Format apa pun yang bisa dibaca CoreAudio (wav, mp3, m4a/aac, caf, flac, aiff) → WAV PCM16 16 kHz mono."""
    exe = shutil.which("afconvert")
    if not exe:
        raise AsrError("afconvert tidak ditemukan (bawaan macOS); kirim WAV 16 kHz mono")
    r = subprocess.run([exe, "-f", "WAVE", "-d", f"LEI16@{SAMPLE_RATE}", "-c", "1", str(src), str(dst)],
                       capture_output=True, text=True)
    if r.returncode != 0 or not dst.exists():
        msg = (r.stderr or r.stdout or "").strip().splitlines()
        raise AsrError("format audio tidak bisa dibaca (dukung: wav, mp3, m4a/aac, flac, caf, aiff)"
                       + (f": {msg[-1]}" if msg else ""))


def wav_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate() or SAMPLE_RATE)


# Audio panjang dipotong di titik paling hening dekat tiap SEG_TARGET detik (jendela pencarian SEG_SEARCH detik
# sebelum target), seperti chunking mlx-audio. Satu tarikan 392 s bisa kehilangan arah (deteksi bahasa jatuh ke
# Melayu, teks berulang: WER 40.8% pada M4A); segmen ≈ 30 s membatasi kerusakan dan dipakai ulang mode live.
SEG_TARGET, SEG_MAX, SEG_SEARCH = 30.0, 40.0, 8.0


def read_pcm16(path: Path) -> array.array:
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1:
            raise AsrError("internal: WAV harus PCM16 mono")
        a = array.array("h")
        a.frombytes(w.readframes(w.getnframes()))
    return a


def write_pcm16(path: Path, pcm: array.array) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())


def quietest(pcm: array.array, lo: int, hi: int, frame: int = 320, stride: int = 4) -> int:
    """Indeks sampel di tengah frame 20 ms paling hening di [lo, hi) (energi dari tiap `stride` sampel)."""
    best, best_e = (lo + hi) // 2, None
    for f0 in range(max(0, lo), max(lo, hi - frame), frame // 2):
        seg = pcm[f0:f0 + frame:stride]
        e = sum(x * x for x in seg)
        if best_e is None or e < best_e:
            best, best_e = f0 + frame // 2, e
    return best


def split_points(pcm: array.array) -> list[int]:
    """Batas segmen (indeks sampel), termasuk 0 dan len(pcm)."""
    n, sr = len(pcm), SAMPLE_RATE
    cuts, start = [0], 0
    while n - start > int(SEG_MAX * sr):
        target = start + int(SEG_TARGET * sr)
        cut = quietest(pcm, target - int(SEG_SEARCH * sr), target + int(2 * sr))
        cuts.append(cut)
        start = cut
    cuts.append(n)
    return cuts


class AsrService:
    """Satu engine ASR, dibuat saat permintaan pertama; satu transkripsi pada satu waktu."""

    def __init__(self, info: ModelInfo, repo_root: Path, max_seq: int = 16384):
        if not (Path(info.path) / "tokenizer.json").exists():
            raise AsrError(
                f"{info.name}: tokenizer.json tidak ada. Buat sekali dengan transformers, mis.:\n"
                f"  python3 -c \"from transformers import AutoTokenizer as A; "
                f"A.from_pretrained('{info.path}').backend_tokenizer.save('{info.path}/tokenizer.json')\"")
        self.info = info
        self.d = EngineDaemon(info, repo_root, max_seq=max_seq, default_temp=0.0, session_cache=False)
        tok = self.d.tok
        self.pad_id = tok.token_id("<|audio_pad|>")
        if self.pad_id is None:
            self.d.close()
            raise AsrError(f"{info.name}: token <|audio_pad|> tidak ada di tokenizer")
        cfg = json.loads((Path(info.path) / "config.json").read_text())
        langs = cfg.get("support_languages") or (cfg.get("thinker_config") or {}).get("support_languages") or []
        self.languages = {str(x).lower(): str(x) for x in langs}
        self.lock = threading.Lock()
        self.last_used = time.time()   # dibaca pemantau idle ModelPool
        self.users = 0                 # sesi live yang sedang terbuka (tidak dilepas selama > 0)
        self._pemanasan()

    def _pemanasan(self) -> None:
        """0.5 s hening sekali saat dimuat: encoder audio & kernelnya siap sebelum pengguna pertama bicara
        (tanpa ini transkripsi pertama ±1 s lebih lambat; uji live: final pertama +3.15 s vs +2.10 s)."""
        with tempfile.TemporaryDirectory(prefix="bihaba-asr-warm-") as td:
            wav = Path(td) / "warm.wav"
            write_pcm16(wav, array.array("h", [0]) * (SAMPLE_RATE // 2))
            try:
                self._satu(wav, "English", None, 4)
            except AsrError:
                pass

    def close(self) -> None:
        self.d.close()

    def nama_bahasa(self, language: str | None) -> str | None:
        if not language:
            return None
        s = language.strip()
        name = ISO_LANG.get(s.lower(), s)
        return self.languages.get(name.lower(), name[:1].upper() + name[1:])

    def prompt_ids(self, language: str | None, context: str | None) -> list[int]:
        return self.d.tok.encode_raw(prompt_text(self.nama_bahasa(language), context))

    def transcribe_wav16k(self, wav: Path, language: str | None = None, context: str | None = None,
                          max_tokens: int | None = None, prefix: str | None = None) -> dict:
        """Audio > SEG_MAX detik dipotong di titik hening; bahasa segmen pertama dipakai untuk segmen berikutnya.
        prefix (STT live, butuh bahasa): teks yang sudah disepakati dipaksakan sebagai awal transkrip — hanya
        lanjutannya yang di-decode (prefill murah, decode mahal)."""
        dur = wav_seconds(wav)
        if dur <= SEG_MAX:
            return self._satu(wav, language, context, max_tokens, prefix)
        pcm = read_pcm16(wav)
        cuts = split_points(pcm)
        texts, lang, agg = [], language, {"audio_tok": 0, "audio_ms": 0.0, "prefill_ms": 0.0, "ms": 0.0, "tokens": 0}
        with tempfile.TemporaryDirectory(prefix="bihaba-asr-seg-") as td:
            for i in range(len(cuts) - 1):
                seg = Path(td) / f"seg{i}.wav"
                write_pcm16(seg, pcm[cuts[i]:cuts[i + 1]])
                r = self._satu(seg, lang, context, max_tokens)
                if r["text"]:
                    texts.append(r["text"])
                lang = lang or r["language"]
                for k in agg:
                    agg[k] += r["stats"].get(k, 0) or 0
        agg["tps"] = round(agg["tokens"] * 1000.0 / agg["ms"], 1) if agg["ms"] else 0.0
        agg["segments"] = len(cuts) - 1
        return {"text": " ".join(texts), "language": self.nama_bahasa(lang) if lang else None,
                "duration": round(dur, 3), "stats": agg}

    def _satu(self, wav: Path, language: str | None, context: str | None, max_tokens: int | None,
              prefix: str | None = None) -> dict:
        self.last_used = time.time()
        dur = wav_seconds(wav)
        ids = self.prompt_ids(language, context)
        prefix = prefix.strip() if prefix and language else ""
        if prefix:
            ids = ids + self.d.tok.encode_raw(prefix)
        audio_tok = 13 * math.ceil(dur) + 13   # 13 token encoder per detik audio (blok 100 frame mel)
        room = self.d.max_seq - len(ids) - audio_tok - 16
        if room < 16:
            raise AsrError(f"audio {dur:.0f} detik terlalu panjang untuk max_seq {self.d.max_seq} "
                           f"(sekitar {int(self.d.max_seq / 13)} detik); jalankan dengan --asr-max-seq lebih besar")
        mt = min(room, max_tokens or 8192)
        parts, st = [], {}
        with self.lock:
            for ev in self.d.stream_prompt_ids(ids, max_tokens=mt, temperature=0.0, audio=str(wav),
                                               audio_pad_id=self.pad_id):
                if "delta" in ev:
                    parts.append(ev["delta"])
                elif "error" in ev:
                    raise AsrError(ev["error"])
                elif ev.get("done"):
                    st = ev.get("stats", {})
        raw = "".join(parts)
        lang = self.nama_bahasa(language)
        text = raw
        if not lang and "<asr_text>" in raw:
            head, text = raw.split("<asr_text>", 1)
            head = head.strip()
            lang = head[len("language "):].strip() if head.startswith("language ") else (head or None)
        elif "<asr_text>" in raw:
            text = raw.split("<asr_text>", 1)[1]
        if prefix:
            text = prefix + text
        return {"text": text.strip(), "language": lang, "duration": round(dur, 3), "stats": st}

    def transcribe_file(self, src: Path, **kw) -> dict:
        with tempfile.TemporaryDirectory(prefix="bihaba-asr-") as td:
            wav = Path(td) / "audio16k.wav"
            to_wav16k(src, wav)
            return self.transcribe_wav16k(wav, **kw)

    def transcribe_bytes(self, data: bytes, filename: str = "audio", **kw) -> dict:
        suffix = Path(filename).suffix if Path(filename).suffix else ".bin"
        with tempfile.TemporaryDirectory(prefix="bihaba-asr-") as td:
            src = Path(td) / ("upload" + suffix)
            src.write_bytes(data)
            wav = Path(td) / "audio16k.wav"
            to_wav16k(src, wav)
            return self.transcribe_wav16k(wav, **kw)


def iso_language(name: str | None) -> str | None:
    """Nama bahasa Qwen3-ASR → kode ISO (untuk verbose_json), atau None."""
    return NAME_ISO.get(name.lower()) if name else None
