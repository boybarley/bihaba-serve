#!/usr/bin/env python3
"""Apakah STT live / TTS memperlambat chat pengguna lain? (stdlib saja)

  python3 scripts/cek_beban.py [--url http://127.0.0.1:8090] [--key …] [--token 300] [--ulang 2]

Kecepatan decode chat (tok/s engine, median dari --ulang jalan) diukur dalam empat kondisi:
  1. chat sendirian (acuan)
  2. + STT live: satu pengguna berbicara — WAV dialirkan realtime ke /v1/audio/live (partial ±300 ms)
  3. + TTS realtime: satu pengguna mendengarkan — satu kalimat disintesis, lalu jeda sepanjang audionya
  4. + TTS terus-menerus: beban maksimum (puluhan pendengar sekaligus)
WAV untuk STT dibuat dari TTS server sendiri (tidak butuh mikrofon).
Ambang keputusan (ditetapkan sebelum mengukur): turun < 5% → tidak perlu tindakan; 5–15% → jarangkan partial STT saat
ada chat berjalan; > 15% → prioritas.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import socket
import statistics
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cek_asr_live import frame, read_frame   # noqa: E402

PANJANG = "Tuliskan cerita sekitar 250 kata tentang petani kopi di Gayo yang belajar memakai aplikasi cuaca."
UCAPAN = ("Selamat pagi. Saya ingin menanyakan jadwal kereta dari Bandung ke Yogyakarta untuk hari Sabtu depan, "
          "kalau bisa yang berangkat pagi dan ada kursi dekat jendela. Terima kasih banyak atas bantuannya.")
KALIMAT_TTS = "Kereta pagi dari Bandung ke Yogyakarta berangkat pukul tujuh lewat lima belas menit dari stasiun utama."


def hdrs(key, js=True):
    h = {"Content-Type": "application/json"} if js else {}
    if key:
        h["Authorization"] = f"Bearer {key}"
    return h


def post(url, key, path, body, timeout=600):
    r = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers=hdrs(key))
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return resp.read()


def chat_tps(url, key, n_tok):
    """Satu chat stream panjang → (tok/s decode engine, tok/s di klien)."""
    body = {"messages": [{"role": "user", "content": PANJANG}], "max_tokens": n_tok, "temperature": 0,
            "stream": True, "user": "beban-chat"}
    r = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers=hdrs(key))
    times, st = [], {}
    with urllib.request.urlopen(r, timeout=600) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            j = json.loads(line[6:])
            if "error" in j:
                sys.exit(f"✗ chat: {j['error']}")
            if j["choices"] and j["choices"][0]["delta"].get("content"):
                times.append(time.monotonic())
            if j.get("bihaba_stats"):
                st = j["bihaba_stats"]
    client = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 2 else None
    eng = st.get("decode_tps") or st.get("tps")
    return eng, client


def wav_16k(wav_bytes: bytes) -> bytes:
    """WAV apa pun (PCM16) → PCM16 mono 16 kHz (interpolasi linear; cukup untuk beban STT)."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if sw != 2:
        sys.exit(f"✗ WAV TTS {sw * 8}-bit, butuh 16-bit")
    s = struct.unpack(f"<{len(raw) // 2}h", raw)
    if ch > 1:
        s = [sum(s[i:i + ch]) // ch for i in range(0, len(s), ch)]
    m = int(len(s) * 16000 / sr)
    out = []
    for i in range(m):
        x = i * sr / 16000
        j = int(x)
        f = x - j
        a = s[j]
        b = s[j + 1] if j + 1 < len(s) else a
        out.append(int(a + (b - a) * f))
    return struct.pack(f"<{len(out)}h", *out)


class Beban:
    """Beban latar di thread terpisah sampai stop()."""

    def __init__(self, fn):
        self.stop_ev, self.info = threading.Event(), {}
        self.th = threading.Thread(target=fn, args=(self.stop_ev, self.info), daemon=True)

    def __enter__(self):
        self.th.start()
        time.sleep(1.0)                      # biarkan beban stabil dulu
        return self

    def __exit__(self, *a):
        self.stop_ev.set()
        self.th.join(30)


def tts_loop(url, key, realtime):
    def run(stop, info):
        n, audio_s, synth_s = 0, 0.0, 0.0
        while not stop.is_set():
            t0 = time.monotonic()
            wav_b = post(url, key, "/v1/audio/speech", {"input": KALIMAT_TTS, "language": "id", "response_format": "wav"})
            dt = time.monotonic() - t0
            with wave.open(io.BytesIO(wav_b), "rb") as w:
                dur = w.getnframes() / w.getframerate()
            n, audio_s, synth_s = n + 1, audio_s + dur, synth_s + dt
            info.update(n=n, rtf=audio_s / synth_s if synth_s else None)
            if realtime:
                stop.wait(max(0.0, dur - dt))
    return run


def stt_loop(url, key, pcm16k):
    u = urlsplit(url)

    def run(stop, info):
        n_part = 0
        while not stop.is_set():
            sock = socket.create_connection((u.hostname, u.port or 80), timeout=120)
            k = base64.b64encode(os.urandom(16)).decode()
            path = "/v1/audio/live" + (f"?key={key}" if key else "")
            sock.sendall((f"GET {path} HTTP/1.1\r\nHost: {u.hostname}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                          f"Sec-WebSocket-Key: {k}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
            resp = b""
            while b"\r\n\r\n" not in resp:
                resp += sock.recv(4096)
            if b" 101 " not in resp.split(b"\r\n", 1)[0] + b" ":
                info["error"] = "STT live tidak tersedia"
                return
            sock.sendall(frame(1, json.dumps({"type": "start", "strategy": "stream", "language": "id"}).encode()))
            read_frame(sock)                                    # ready
            done = threading.Event()

            def reader():
                nonlocal n_part
                try:
                    while True:
                        op, data = read_frame(sock)
                        if op == 8:
                            break
                        t = json.loads(data).get("type")
                        if t == "partial":
                            n_part += 1
                            info["partials"] = n_part
                        elif t in ("end", "error"):
                            break
                except OSError:
                    pass
                finally:
                    done.set()
            threading.Thread(target=reader, daemon=True).start()
            t0, step = time.monotonic(), 6400                    # 200 ms per frame, realtime
            for i in range(0, len(pcm16k), step):
                if stop.is_set():
                    break
                d = t0 + i / 32000 - time.monotonic()
                if d > 0:
                    time.sleep(d)
                sock.sendall(frame(2, pcm16k[i:i + step]))
            try:
                sock.sendall(frame(1, json.dumps({"type": "stop"}).encode()))
            except OSError:
                pass
            done.wait(30)
            sock.close()
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--key", default=os.environ.get("BIHABA_API_KEY"))
    ap.add_argument("--token", type=int, default=300)
    ap.add_argument("--ulang", type=int, default=2)
    a = ap.parse_args()
    try:
        m = json.loads(urllib.request.urlopen(urllib.request.Request(a.url + "/v1/metrics", headers=hdrs(a.key, False)),
                                              timeout=10).read())
    except Exception as exc:
        sys.exit(f"✗ server tidak terjangkau di {a.url}: {exc}")
    print(f"▸ model chat {m['models']['chat']}; {a.ulang}× chat {a.token} token per skenario")
    try:
        ucapan = post(a.url, a.key, "/v1/audio/speech", {"input": UCAPAN, "language": "id", "response_format": "wav"})
    except urllib.error.HTTPError as e:
        sys.exit(f"✗ TTS tidak aktif ({e.code}); jalankan server dengan model TTS")
    pcm = wav_16k(ucapan)
    print(f"▸ ucapan uji untuk STT: {len(pcm) / 32000:.1f} s (dari TTS server)")
    chat_tps(a.url, a.key, 32)                                   # pemanasan

    def ukur(label, ctx=None):
        vals = []
        if ctx is None:
            for _ in range(a.ulang):
                vals.append(chat_tps(a.url, a.key, a.token))
            return label, vals, {}
        with ctx as b:
            for _ in range(a.ulang):
                vals.append(chat_tps(a.url, a.key, a.token))
            return label, vals, dict(b.info)

    rows = [ukur("1. chat sendirian"),
            ukur("2. + STT live (1 pembicara)", Beban(stt_loop(a.url, a.key, pcm))),
            ukur("3. + TTS realtime (1 pendengar)", Beban(tts_loop(a.url, a.key, True))),
            ukur("4. + TTS terus-menerus (maks)", Beban(tts_loop(a.url, a.key, False))),
            ukur("5. chat sendirian (ulang)")]
    base = statistics.median([v[0] for v in rows[0][1] + rows[-1][1] if v[0]])
    print(f"\n{'Skenario':34} {'decode engine':>14} {'relatif':>8} {'di klien':>9}  beban")
    worst = 0.0
    for label, vals, info in rows:
        eng = statistics.median([v[0] for v in vals if v[0]])
        cli = statistics.median([v[1] for v in vals if v[1]])
        rel = eng / base
        if label.startswith(("2.", "3.")):
            worst = max(worst, 1 - rel)
        extra = ""
        if "partials" in info:
            extra = f"{info['partials']} partial STT"
        if "rtf" in info and info["rtf"]:
            extra = f"{info['n']} kalimat TTS, {info['rtf']:.0f}× realtime"
        if "error" in info:
            extra = f"✗ {info['error']}"
        print(f"{label:34} {eng:10.1f} tok/s {rel * 100:7.1f}% {cli:7.1f}/s  {extra}")
    verdict = ("tidak perlu tindakan" if worst < 0.05 else
               "pertimbangkan menjarangkan partial STT saat ada chat berjalan" if worst < 0.15 else "prioritas: perlu tindakan")
    print(f"\n▸ penurunan terburuk pada beban realistis (2–3): {worst * 100:.1f}% → {verdict}")


if __name__ == "__main__":
    main()
