#!/usr/bin/env python3
"""Uji regresi suara OTOMATIS (tanpa mikrofon, stdlib saja): TTS → STT → asisten suara, dengan LULUS/GAGAL.

Server dinyalakan sendiri (port terpisah, --models-dir agar STT Qwen3-ASR & TTS Supertonic ditemukan), lalu:
  1. TTS   /v1/audio/speech: kalimat Indonesia & Inggris → WAV valid, durasi masuk akal, RTF (sintesis/durasi) ≤ 0.5
  2. STT   audio TTS di-resample ke 16 kHz → /v1/audio/transcriptions → WER ≤ 20% (kedua bahasa)
  3. ASISTEN  pertanyaan lisan "Apa ibu kota Jepang?" dialirkan ke ws /v1/audio/assistant →
           transkrip terisi, jawaban memuat "Tokyo", audio balasan ≥ 0.3 s, audio pertama ≤ 3 s sejak reply.start
Patokan ditetapkan sebelum diukur. Baris terakhir keluaran: JSON ringkasan (dibaca uji_semua.py).

    python3 scripts/cek_suara.py [--model ~/models/Qwythos-9B-Claude] [--models-dir ~/models] [--port 8098]
"""
from __future__ import annotations

import argparse
import array
import base64
import io
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cek_asr_live import frame, read_frame   # noqa: E402

KAL = [("id", "Kapal cepat ke Sabang berangkat setiap pagi pukul delapan dari pelabuhan Ulee Lheue."),
       ("en", "The quick brown fox jumps over the lazy dog near the river bank.")]
TANYA = ("id", "Apa ibu kota Jepang? Jawab dengan satu kata.", "tokyo")
WER_MAKS, RTF_MAKS, AUDIO_PERTAMA_MAKS_MS, AUDIO_MIN_S = 0.20, 0.5, 3000, 0.3


def norm_words(t: str) -> list[str]:
    return re.sub(r"[^\w\s]", " ", t.lower()).split()


def wer(ref: str, hyp: str) -> float:
    r, h = norm_words(ref), norm_words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))


def to_16k_pcm(wav_bytes: bytes) -> tuple[bytes, float]:
    """WAV apa pun (PCM16, mono/stereo) → PCM16 mono 16 kHz (interpolasi linear) + durasi detik."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if sw != 2:
        raise ValueError(f"WAV {sw * 8}-bit tidak didukung uji ini")
    x = array.array("h", raw)
    if ch > 1:
        x = array.array("h", (sum(x[i:i + ch]) // ch for i in range(0, len(x), ch)))
    dur = len(x) / sr
    m = int(len(x) * 16000 / sr)
    step = sr / 16000
    y = array.array("h", bytes(2 * m))
    for i in range(m):
        p = i * step
        j = int(p)
        f = p - j
        a = x[j]
        b = x[j + 1] if j + 1 < len(x) else a
        y[i] = int(a + (b - a) * f)
    return y.tobytes(), dur


def wav16k(pcm: bytes) -> bytes:
    bio = io.BytesIO()
    with wave.open(bio, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(pcm)
    return bio.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="~/models/Qwythos-9B-Claude")
    ap.add_argument("--models-dir", default="~/models")
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--banding", type=int, default=0, help="N putaran A/B pemanasan prompt sistem (dingin vs hangat)")
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    env = dict(os.environ, PYTHONPATH=str(ROOT / "python"), BIHABA_SHADER_DIR=str(ROOT / "build"))
    log = open("/tmp/cek_suara_server.log", "w")
    srv = subprocess.Popen([sys.executable, "-m", "bihaba_serve.cli", "serve", "--models-dir", str(Path(a.models_dir).expanduser()),
                            "--model", str(Path(a.model).expanduser()), "--port", str(a.port)],
                           cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    res = {"ok": True, "checks": {}}

    def check(name, cond, extra=""):
        res["ok"] &= bool(cond)
        res["checks"][name] = bool(cond)
        print(f"  {'✓' if cond else '✗'} {name}{(' — ' + extra) if extra else ''}", flush=True)

    def post_json(path, body):
        r = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=300) as resp:
            return resp.read(), dict(resp.headers)

    def transcribe(wav: bytes, lang: str) -> str:
        bd = uuid.uuid4().hex
        parts = [(f'--{bd}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n'
                  f"Content-Type: audio/wav\r\n\r\n").encode() + wav + b"\r\n",
                 f'--{bd}\r\nContent-Disposition: form-data; name="language"\r\n\r\n{lang}\r\n'.encode(),
                 f"--{bd}--\r\n".encode()]
        r = urllib.request.Request(base + "/v1/audio/transcriptions", data=b"".join(parts),
                                   headers={"Content-Type": f"multipart/form-data; boundary={bd}"})
        with urllib.request.urlopen(r, timeout=300) as resp:
            return json.loads(resp.read())["text"]

    try:
        for _ in range(600):
            try:
                urllib.request.urlopen(base + "/health", timeout=1)
                break
            except Exception:
                if srv.poll() is not None:
                    raise SystemExit("server berhenti — lihat /tmp/cek_suara_server.log")
                time.sleep(0.1)
        print(f"▸ server suara di :{a.port} ({Path(a.model).name})")
        # pemanasan: STT & TTS dimuat saat pertama dipakai (tidak ikut diukur)
        wv, _ = post_json("/v1/audio/speech", {"input": "Halo.", "language": "id", "response_format": "wav"})
        transcribe(wav16k(to_16k_pcm(wv)[0]), "id")

        # 1–2. TTS lalu STT per bahasa
        wers, rtfs, tanya_pcm = {}, [], None
        for lang, text in KAL + [(TANYA[0], TANYA[1])]:
            wv, h = post_json("/v1/audio/speech", {"input": text, "language": lang, "response_format": "wav"})
            pcm, dur = to_16k_pcm(wv)
            synth = float(h.get("X-Bihaba-Synth-Ms") or 0)
            if text == TANYA[1]:
                tanya_pcm = pcm
                continue
            rtf = synth / 1000 / max(dur, 1e-6)
            rtfs.append(rtf)
            check(f"TTS {lang}: WAV valid, durasi masuk akal, RTF ≤ {RTF_MAKS}",
                  0.3 * len(text) / 15 <= dur <= 3 * len(text) / 15 and rtf <= RTF_MAKS,
                  f"{dur:.2f} s audio, sintesis {synth:.0f} ms, RTF {rtf:.3f}")
            hyp = transcribe(wav16k(pcm), lang)
            wers[lang] = wer(text, hyp)
            check(f"STT {lang}: WER ≤ {WER_MAKS:.0%}", wers[lang] <= WER_MAKS, f"WER {wers[lang]:.0%} — «{hyp.strip()}»")

        # 3. asisten suara end-to-end
        def ask(warm=True):
            sock = socket.create_connection(("127.0.0.1", a.port), timeout=120)
            k = base64.b64encode(os.urandom(16)).decode()
            sock.sendall((f"GET /v1/audio/assistant HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                          f"Sec-WebSocket-Key: {k}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
            hs = b""
            while b"\r\n\r\n" not in hs:
                hs += sock.recv(4096)
            check("asisten: handshake WebSocket", b" 101 " in hs.split(b"\r\n")[0] + b" ")
            sock.sendall(frame(1, json.dumps({"type": "start", "language": TANYA[0], "temperature": 0, "warm": warm}).encode()))

            def pump():
                raw = b"\0\0" * 8000 + tanya_pcm            # 0.5 s hening di depan (lantai derau VAD)
                for i in range(0, len(raw), 3200):          # 100 ms per frame, 4× lebih cepat dari realtime
                    sock.sendall(frame(2, raw[i:i + 3200]))
                    time.sleep(0.025)
                sock.sendall(frame(2, b"\0\0" * 16000))     # 1 s hening → VAD menutup segmen
                sock.sendall(frame(1, json.dumps({"type": "stop"}).encode()))
            threading.Thread(target=pump, daemon=True).start()
            final, reply, audio, sr, t_start, t_audio, stats = "", "", b"", 0, None, None, {}
            while True:
                op, data = read_frame(sock)
                if op == 8:
                    break
                if op == 2:
                    audio += data
                    continue
                m = json.loads(data)
                t = m.get("type")
                if t == "final" and m.get("text"):
                    final += m["text"]
                elif t == "reply.start":
                    t_start = time.monotonic()
                elif t == "reply.delta":
                    reply += m.get("text", "")
                elif t == "audio":
                    sr = m.get("sample_rate") or sr
                    t_audio = t_audio or time.monotonic()
                elif t == "reply.done":
                    stats = m.get("stats") or {}
                elif t == "error":
                    print(f"  ✗ server: {m.get('message')}")
            sock.close()
            dur_audio = len(audio) / 2 / sr if sr else 0.0
            first_audio = (t_audio - t_start) * 1000 if (t_audio and t_start) else None
            return final, reply, audio, sr, first_audio, stats, dur_audio

        final, reply, audio, sr, first_audio, stats, dur_audio = ask()
        check("asisten: transkrip pertanyaan terisi", bool(final.strip()), f"«{final.strip()}»")
        check(f"asisten: jawaban memuat '{TANYA[2]}'", TANYA[2] in reply.lower(), f"«{reply.strip()[:80]}»")
        check(f"asisten: audio balasan ≥ {AUDIO_MIN_S} s", dur_audio >= AUDIO_MIN_S, f"{dur_audio:.2f} s")
        check(f"asisten: audio pertama ≤ {AUDIO_PERTAMA_MAKS_MS} ms sejak reply.start",
              first_audio is not None and first_audio <= AUDIO_PERTAMA_MAKS_MS,
              f"{first_audio:.0f} ms (token pertama {stats.get('first_token_ms')} ms)" if first_audio else "tidak ada audio")
        res["ket"] = (f"WER id {wers.get('id', 1):.0%} en {wers.get('en', 1):.0%}, TTS RTF {max(rtfs or [9]):.2f}, "
                      f"audio pertama {first_audio:.0f} ms" if first_audio else "tidak ada audio balasan")
        if a.banding:
            # A/B pemanasan prompt sistem (patokan sebelum diukur: token pertama turun ≥ 100 ms, jawaban identik).
            # Tiap putaran mulai dari state kosong (/v1/state/clear) agar giliran pertama benar-benar dingin.
            ft = {False: [], True: []}
            replies = set()
            for _ in range(a.banding):
                for warm in (False, True):
                    post_json("/v1/state/clear", {})
                    _, rep_, _, _, fa, st_, _ = ask(warm)
                    ft[warm].append(st_.get("first_token_ms") or 0)
                    replies.add(rep_.strip())
                    llm = st_.get("llm") or {}
                    new = (llm.get("prompt_tokens") or 0) - (llm.get("reused") or 0)
                    per = (llm.get("prefill_ms") or 0) / new if new > 0 else 0
                    print(f"    {'hangat' if warm else 'dingin'}: token pertama {st_.get('first_token_ms')} ms, audio pertama "
                          f"{fa or 0:.0f} ms, prefill {llm.get('prefill_ms')} ms, reused {llm.get('reused')}, "
                          f"token baru {new} → {per:.2f} ms/token", flush=True)
            md = {w: sorted(v)[len(v) // 2] for w, v in ft.items()}
            check("pemanasan: token pertama turun ≥ 100 ms (median)", md[False] - md[True] >= 100,
                  f"dingin {md[False]} ms → hangat {md[True]} ms (−{md[False] - md[True]} ms)")
            check("pemanasan: jawaban identik di semua putaran", len(replies) == 1, " | ".join(sorted(replies))[:160])
    except Exception as exc:                          # noqa: BLE001
        res["ok"] = False
        res["ket"] = f"{type(exc).__name__}: {exc}"
        print(f"  ✗ {res['ket']}")
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=15)
        except subprocess.TimeoutExpired:
            srv.kill()
    print("LULUS" if res["ok"] else "GAGAL (log server: /tmp/cek_suara_server.log)")
    print(json.dumps(res, ensure_ascii=False))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
