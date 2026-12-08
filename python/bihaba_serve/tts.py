"""Text-to-speech: kontrak slot "tts" dan adapter per keluarga model.

Server (`/v1/audio/speech`, `/v1/audio/voices`) hanya bicara dengan antarmuka TtsBackend; model baru = adapter baru
yang dipilih dari `--tts-model`. Keluarga yang direncanakan: non-autoregresif (flow-matching/difusi + vocoder,
mis. Supertonic 3) dan LLM + codec audio (bagian LLM memakai engine yang sudah ada).

Adapter pertama, `system`: suara bawaan macOS (`say`, ImageIO/CoreAudio), tersedia di setiap Mac tanpa unduhan —
termasuk bahasa Indonesia (Damayanti). Ia menguji kontrak ujung ke ujung dan memberi TTS yang langsung berfungsi.
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path

MAX_INPUT_CHARS = 4096          # sama dengan batas OpenAI
FORMATS = {"wav": "audio/wav", "pcm": "audio/pcm", "flac": "audio/flac", "aac": "audio/aac"}


class TtsError(ValueError):
    pass


class TtsBackend:
    """Antarmuka adapter. synthesize → PCM16 mono little-endian pada self.sample_rate."""
    name = "?"
    family = "?"
    sample_rate = 24000

    def voices(self) -> list[dict]:
        raise NotImplementedError

    def synthesize(self, text: str, voice: str | None = None, language: str | None = None,
                   speed: float = 1.0) -> bytes:
        raise NotImplementedError

    def stream(self, text: str, voice: str | None = None, language: str | None = None, speed: float = 1.0):
        """PCM16 bertahap (potongan pertama secepat mungkin). Bawaan: satu potongan = seluruh teks."""
        yield self.synthesize(text, voice, language, speed)

    def close(self) -> None:
        pass


# ── adapter "system": suara bawaan macOS ──
_SAY_LINE = re.compile(r"^(?P<name>.+?)\s+(?P<loc>[a-z]{2,3}[_-][A-Za-z0-9]{2,4})\s+#")


def parse_say_voices(out: str) -> list[dict]:
    """Keluaran `say -v '?'` → [{"id", "language" (ISO-639-1), "locale"}]."""
    res = []
    for line in out.splitlines():
        m = _SAY_LINE.match(line.rstrip())
        if m:
            loc = m.group("loc").replace("-", "_")
            res.append({"id": m.group("name").strip(), "language": loc.split("_")[0].lower(), "locale": loc})
    return res


class SystemSayBackend(TtsBackend):
    name = "system"
    family = "macos-say"
    sample_rate = 24000

    def __init__(self):
        if not shutil.which("say") or not shutil.which("afconvert"):
            raise TtsError("adapter 'system' butuh `say` dan `afconvert` (bawaan macOS)")
        out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
        self._voices = parse_say_voices(out)
        if not self._voices:
            raise TtsError("tidak ada suara sistem yang terpasang (System Settings → Accessibility → Spoken Content)")

    def voices(self) -> list[dict]:
        return self._voices

    def pick(self, voice: str | None, language: str | None) -> str:
        if voice:
            for v in self._voices:
                if v["id"].lower() == voice.lower() or v["id"].split(" (")[0].lower() == voice.lower():
                    return v["id"]
        lang = (language or "").lower()[:2]
        if lang:
            for v in self._voices:
                if v["language"] == lang:
                    return v["id"]
        if voice or lang:
            raise TtsError(f"suara '{voice or ''}' / bahasa '{language or ''}' tidak tersedia; lihat /v1/audio/voices")
        return self._voices[0]["id"]

    def synthesize(self, text, voice=None, language=None, speed=1.0):
        v = self.pick(voice, language)
        rate = str(int(max(60, min(500, 175 * float(speed or 1.0)))))   # kata per menit; 175 ≈ normal
        with tempfile.TemporaryDirectory(prefix="bihaba-tts-") as td:
            src, wav = Path(td) / "in.txt", Path(td) / "out.wav"
            src.write_text(text, encoding="utf-8")
            r = subprocess.run(["say", "-v", v, "-r", rate, "-f", str(src), "-o", str(wav),
                                "--file-format=WAVE", f"--data-format=LEI16@{self.sample_rate}"],
                               capture_output=True, text=True)
            if r.returncode != 0 or not wav.exists():
                raise TtsError(f"say gagal: {(r.stderr or r.stdout).strip()[:200]}")
            with wave.open(str(wav), "rb") as w:
                if w.getsampwidth() != 2:
                    raise TtsError("say: format keluaran tak terduga")
                pcm = w.readframes(w.getnframes())
                if w.getnchannels() == 2:   # jaga-jaga: ambil kanal kiri
                    import array
                    a = array.array("h"); a.frombytes(pcm); pcm = a[::2].tobytes()
        return pcm


# ── adapter "supertonic-onnx": Supertonic 3 lewat SDK resmi di proses pekerja (env Python terpisah) ──
# Jembatan sampai port Metal native selesai, sekaligus acuan kebenarannya. Inti server tetap tanpa dependensi:
# onnxruntime/supertonic hanya ada di env pekerja (--tts-python, default ~/tts-env/bin/python).
class SupertonicOnnxBackend(TtsBackend):
    name = "supertonic"
    family = "flow-matching (ONNX, pekerja)"
    sample_rate = 44100

    def __init__(self, model_dir: Path, python: str | None = None):
        py = python or os.environ.get("BIHABA_TTS_PYTHON") or str(Path.home() / "tts-env" / "bin" / "python")
        if not Path(py).exists():
            raise TtsError(f"adapter Supertonic butuh Python dengan paket supertonic ({py} tidak ada). Buat sekali:\n"
                           "  python3 -m venv ~/tts-env && ~/tts-env/bin/pip install supertonic")
        worker = Path(__file__).with_name("tts_worker_supertonic.py")
        self.model_dir = model_dir
        self.proc = subprocess.Popen([py, "-I", str(worker), str(model_dir)], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        first = self.proc.stdout.readline()
        try:
            meta = json.loads(first)
        except ValueError:
            err = self.proc.stderr.read()[-800:] if self.proc.poll() is not None else first
            self.close()
            raise TtsError(f"pekerja Supertonic gagal start: {err.strip()}")
        self._voices = [{"id": v, "language": "multi", "locale": "multi"} for v in meta.get("voices", [])]
        self.languages = meta.get("languages", [])

    def voices(self) -> list[dict]:
        return self._voices

    def synthesize(self, text, voice=None, language=None, speed=1.0):
        if self.proc.poll() is not None:
            raise TtsError("pekerja Supertonic berhenti")
        lang = (language or "en").lower()[:2]
        with tempfile.TemporaryDirectory(prefix="bihaba-tts-") as td:
            out = Path(td) / "out.wav"
            self.proc.stdin.write(json.dumps({"text": text, "voice": voice, "lang": lang, "speed": speed,
                                              "out": str(out)}) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            if not line:
                raise TtsError("pekerja Supertonic berhenti di tengah sintesis")
            r = json.loads(line)
            if not r.get("ok"):
                raise TtsError(r.get("error") or "sintesis gagal")
            with wave.open(str(out), "rb") as w:
                self.sample_rate = w.getframerate()
                return w.readframes(w.getnframes())

    def close(self) -> None:
        p = getattr(self, "proc", None)
        if p and p.poll() is None:
            try:
                p.stdin.close(); p.terminate(); p.wait(timeout=3)
            except Exception:
                p.kill()


class SupertonicMetalBackend(TtsBackend):
    """Supertonic 3 native: engine `bihaba-supertonic --serve` (Metal + Accelerate, tanpa Python/onnxruntime).
    Praproses & pemotongan teks di sini (supertonic_text, port kode SDK); engine menerima id karakter dan mengembalikan
    PCM16 per potongan; potongan disambung dengan jeda 0.3 s seperti SDK."""
    name = "supertonic"
    family = "flow-matching (Metal native)"
    sample_rate = 44100

    def __init__(self, model_dir: Path, cmd: list[str] | None = None, env: dict | None = None, steps: int | None = None):
        from .supertonic_text import Indexer, LANGUAGES
        self.model_dir = model_dir
        self.indexer = Indexer(model_dir / "onnx" / "unicode_indexer.json")
        self.languages = [x for x in LANGUAGES if x != "na"]
        self.steps = int(steps or os.environ.get("BIHABA_TTS_STEPS") or 8)
        if cmd is None:
            from .daemon import engine_env, find_engine_binary
            try:
                bin_path = find_engine_binary("supertonic", Path(__file__).resolve().parents[2])
            except FileNotFoundError as e:
                raise TtsError(f"{e} (`make supertonic`)")
            cmd, env = [str(bin_path), "--serve", str(model_dir)], engine_env(bin_path)
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True, bufsize=1, env=env)
        first = self.proc.stdout.readline()
        try:
            meta = json.loads(first)
        except ValueError:
            meta = {}
        if not meta.get("ready"):
            err = meta.get("error") or (self.proc.stderr.read()[-800:] if self.proc.poll() is not None else first)
            self.close()
            raise TtsError(f"engine Supertonic gagal start: {str(err).strip()}")
        self.sample_rate = int(meta.get("sample_rate") or 44100)
        self._voices = [{"id": v, "language": "multi", "locale": "multi"} for v in meta.get("voices", [])]
        self.load_ms = meta.get("load_ms")

    def voices(self) -> list[dict]:
        return self._voices

    def _chunks(self, text, language, speed, max_len):
        from .supertonic_text import text_to_chunks
        if self.proc.poll() is not None:
            raise TtsError("engine Supertonic berhenti")
        lang = (language or "na").lower()[:2]
        if lang not in self.languages and lang != "na":
            raise TtsError(f"bahasa {lang!r} tidak didukung Supertonic 3")
        if not 0.7 <= float(speed) <= 2.0:
            raise TtsError("speed Supertonic harus 0.7–2.0")
        try:
            return text_to_chunks(text, lang, self.indexer, max_len)
        except ValueError as e:
            raise TtsError(str(e))

    def _run(self, chunks, voice, speed):
        """Satu potongan id → PCM16 (jeda 0.3 s di depan potongan kedua dst., seperti SDK)."""
        from .supertonic_text import SILENCE_S
        silence = b"\x00\x00" * int(SILENCE_S * self.sample_rate)
        with tempfile.TemporaryDirectory(prefix="bihaba-tts-") as td:
            out = Path(td) / "out.pcm"
            for i, ids in enumerate(chunks):
                self.proc.stdin.write(json.dumps({"ids": ids, "voice": voice, "speed": float(speed), "steps": self.steps,
                                                  "out": str(out)}) + "\n")
                self.proc.stdin.flush()
                line = self.proc.stdout.readline()
                if not line:
                    raise TtsError("engine Supertonic berhenti di tengah sintesis")
                r = json.loads(line)
                if not r.get("ok"):
                    raise TtsError(r.get("error") or "sintesis gagal")
                yield (silence if i else b"") + out.read_bytes()

    def synthesize(self, text, voice=None, language=None, speed=1.0):
        from .supertonic_text import MAX_CHUNK, MAX_CHUNK_KO
        lang = (language or "na").lower()[:2]
        chunks = self._chunks(text, language, speed, MAX_CHUNK_KO if lang == "ko" else MAX_CHUNK)
        return b"".join(self._run(chunks, voice, speed))

    def stream(self, text, voice=None, language=None, speed=1.0):
        """Per kalimat (potongan ≤ STREAM_CHUNK karakter): suara pertama keluar setelah kalimat pertama selesai."""
        from .supertonic_text import STREAM_CHUNK
        yield from self._run(self._chunks(text, language, speed, STREAM_CHUNK), voice, speed)

    def close(self) -> None:
        p = getattr(self, "proc", None)
        if p and p.poll() is None:
            try:
                p.stdin.close(); p.terminate(); p.wait(timeout=3)
            except Exception:
                p.kill()


def detect_tts_family(p: Path) -> str | None:
    """Keluarga model TTS dari isi folder (adapter dipilih otomatis)."""
    if (p / "onnx" / "vector_estimator.onnx").exists() and (p / "onnx" / "vocoder.onnx").exists():
        # bobot hasil scripts/supertonic_konversi.py → engine Metal native; BIHABA_TTS_BACKEND=onnx memaksa jalur lama
        native = all((p / "bihaba" / f"{m}.safetensors").exists()
                     for m in ("text_encoder", "duration_predictor", "vector_estimator", "vocoder"))
        if native and os.environ.get("BIHABA_TTS_BACKEND", "").lower() != "onnx":
            return "supertonic-metal"
        return "supertonic-onnx"
    return None


def make_backend(spec: str, python: str | None = None) -> TtsBackend:
    """`--tts-model`: "system" atau folder model (adapter dipilih dari isi folder)."""
    if spec in ("system", "say", "macos"):
        return SystemSayBackend()
    p = Path(spec).expanduser()
    if p.is_dir():
        fam = detect_tts_family(p)
        if fam == "supertonic-metal":
            return SupertonicMetalBackend(p)
        if fam == "supertonic-onnx":
            return SupertonicOnnxBackend(p, python)
        raise TtsError(f"{p.name}: keluarga model TTS ini belum punya adapter (tersedia: system, Supertonic 3)")
    raise TtsError(f"--tts-model tidak dikenal: {spec}")


def pcm_to_wav(pcm: bytes, sr: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(pcm)
    return buf.getvalue()


def encode(pcm: bytes, sr: int, fmt: str) -> bytes:
    if fmt == "pcm":
        return pcm
    wav = pcm_to_wav(pcm, sr)
    if fmt == "wav":
        return wav
    args = {"flac": ["-f", "flac", "-d", "flac"], "aac": ["-f", "adts", "-d", "aac"]}.get(fmt)
    if not args:
        raise TtsError(f"response_format {fmt!r} tidak didukung (wav, pcm, flac, aac)")
    with tempfile.TemporaryDirectory(prefix="bihaba-tts-") as td:
        a, b = Path(td) / "a.wav", Path(td) / f"b.{fmt}"
        a.write_bytes(wav)
        try:
            r = subprocess.run(["afconvert", *args, str(a), str(b)], capture_output=True, text=True)
        except FileNotFoundError:
            raise TtsError(f"response_format {fmt} butuh afconvert (macOS); pakai wav atau pcm")
        if r.returncode != 0 or not b.exists():
            raise TtsError(f"konversi {fmt} gagal: {(r.stderr or r.stdout).strip()[:200]}")
        return b.read_bytes()


class TtsService:
    """Slot "tts": satu backend, satu sintesis pada satu waktu."""

    def __init__(self, spec: str, python: str | None = None):
        self.spec = spec
        self.backend = make_backend(spec, python)
        self.lock = threading.Lock()
        self.last_used = time.time()
        self.users = 0

    @property
    def name(self) -> str:
        return self.backend.name if self.spec in ("system", "say", "macos") else Path(self.spec).name

    def speech(self, text: str, voice: str | None, language: str | None, speed: float, fmt: str) -> tuple[bytes, dict]:
        text = (text or "").strip()
        if not text:
            raise TtsError("input kosong")
        if len(text) > MAX_INPUT_CHARS:
            raise TtsError(f"input lebih dari {MAX_INPUT_CHARS} karakter")
        if fmt not in FORMATS:
            raise TtsError(f"response_format {fmt!r} tidak didukung (wav, pcm, flac, aac)")
        if not 0.25 <= float(speed) <= 4.0:
            raise TtsError("speed harus 0.25–4.0")
        with self.lock:
            self.last_used = time.time()
            t0 = time.perf_counter()
            pcm = self.backend.synthesize(text, voice, language, float(speed))
            ms = (time.perf_counter() - t0) * 1000
        sr = self.backend.sample_rate
        dur = len(pcm) / 2 / sr
        return encode(pcm, sr, fmt), {"duration": round(dur, 3), "synth_ms": round(ms, 1), "sample_rate": sr,
                                      "rtf": round(dur * 1000 / ms, 1) if ms else None}

    def check(self, text: str, speed: float) -> str:
        text = (text or "").strip()
        if not text:
            raise TtsError("input kosong")
        if len(text) > MAX_INPUT_CHARS:
            raise TtsError(f"input lebih dari {MAX_INPUT_CHARS} karakter")
        if not 0.25 <= float(speed) <= 4.0:
            raise TtsError("speed harus 0.25–4.0")
        return text

    def stream(self, text: str, voice: str | None, language: str | None, speed: float):
        """PCM16 bertahap pada backend.sample_rate (slot dikunci selama generator hidup)."""
        text = self.check(text, speed)
        with self.lock:
            self.users += 1
            try:
                for pcm in self.backend.stream(text, voice, language, float(speed)):
                    self.last_used = time.time()
                    if pcm:
                        yield pcm
            finally:
                self.users -= 1
                self.last_used = time.time()

    def close(self) -> None:
        self.backend.close()
