#!/usr/bin/env python3
"""Uji asisten suara: ws://…/v1/audio/assistant (STT live → LLM → TTS per kalimat), stdlib saja.

  python3 scripts/cek_asisten_suara.py ~/bihaba-acuan/asr/id_30s.wav [--url ws://127.0.0.1:8090/v1/audio/assistant]
        [--language id] [--key KUNCI] [--kali 1.0]
  python3 scripts/cek_asisten_suara.py --teks "Jam berapa kapal ke Sabang berangkat?" [--language id]

Dengan WAV (16 kHz mono PCM16): file dialirkan secepat mikrofon (--kali), lalu "stop". Dengan --teks: giliran teks.
Dicetak per giliran: transkrip, balasan, dan latensi yang dirasakan pengguna:
  akhir ucapan → final (STT), → token pertama (LLM), → audio pertama (suara pertama mulai diputar), total.
Audio balasan disimpan ke /tmp/asisten_balasan_<n>.wav untuk didengar.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import socket
import sys
import threading
import time
import wave
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cek_asr_live import frame, read_frame   # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("wav", nargs="?")
    ap.add_argument("--teks", default=None)
    ap.add_argument("--url", default="ws://127.0.0.1:8090/v1/audio/assistant")
    ap.add_argument("--language", default="id")
    ap.add_argument("--key", default=os.environ.get("BIHABA_API_KEY"))
    ap.add_argument("--kali", type=float, default=1.0)
    a = ap.parse_args()
    if not a.wav and not a.teks:
        print(__doc__)
        return 2
    u = urlsplit(a.url)
    sock = socket.create_connection((u.hostname, u.port or 80), timeout=120)
    k = base64.b64encode(os.urandom(16)).decode()
    path = u.path + (f"?key={a.key}" if a.key else "")
    sock.sendall((f"GET {path} HTTP/1.1\r\nHost: {u.hostname}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                  f"Sec-WebSocket-Key: {k}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
    resp = b""
    while b"\r\n\r\n" not in resp:
        resp += sock.recv(4096)
    if b" 101 " not in resp.split(b"\r\n")[0] + b" ":
        print("✗ handshake:", resp.decode("latin-1").split("\r\n\r\n")[0])
        return 1
    sock.sendall(frame(1, json.dumps({"type": "start", "language": a.language}).encode()))
    t0 = time.monotonic()
    speech_end = None

    def pump():
        nonlocal speech_end
        if a.teks:
            speech_end = time.monotonic()
            sock.sendall(frame(1, json.dumps({"type": "text", "text": a.teks}).encode()))
        else:
            with wave.open(a.wav, "rb") as w:
                if w.getframerate() != 16000 or w.getnchannels() != 1 or w.getsampwidth() != 2:
                    print("✗ WAV harus 16 kHz mono PCM16 (afconvert -f WAVE -d LEI16@16000 -c 1 in out.wav)")
                    os._exit(1)
                raw = w.readframes(w.getnframes())
            step = 3200   # 100 ms
            for i in range(0, len(raw), step):
                sock.sendall(frame(2, raw[i:i + step]))
                time.sleep(0.1 / a.kali)
            speech_end = time.monotonic()
            sock.sendall(frame(2, b"\0\0" * 16000))   # 1 s hening agar segmen terakhir ditutup VAD
        sock.sendall(frame(1, json.dumps({"type": "stop"}).encode()))

    threading.Thread(target=pump, daemon=True).start()
    turns, cur, hdr = {}, None, None
    rel = lambda: time.monotonic() - t0   # noqa: E731
    while True:
        op, data = read_frame(sock)
        if op == 8:
            break
        if op == 2:
            if cur is not None:
                turns[cur]["audio"].append(data)
            continue
        m = json.loads(data)
        t = m.get("type")
        if t == "ready":
            print(f"▸ siap: STT {m.get('stt')}, TTS {m.get('tts')} ({m.get('sample_rate')} Hz)")
        elif t == "final":
            print(f"  [{rel():6.2f}s] final: {m.get('text')}")
            if m.get("text"):
                turns.setdefault("_final_at", []).append(time.monotonic())
        elif t == "reply.start":
            cur = m["turn"]
            turns[cur] = {"user": m["user"], "t": time.monotonic(), "audio": [], "first_tok": None, "first_audio": None,
                          "text": "", "sr": None}
            print(f"  [{rel():6.2f}s] giliran {cur}: «{m['user']}»")
        elif t == "reply.delta" and cur is not None:
            tr = turns[cur]
            tr["first_tok"] = tr["first_tok"] or time.monotonic()
            tr["text"] += m["text"]
        elif t == "audio" and cur is not None:
            tr = turns[cur]
            tr["first_audio"] = tr["first_audio"] or time.monotonic()
            tr["sr"] = m["sample_rate"]
        elif t in ("reply.done", "reply.cancelled"):
            tr = turns.get(m["turn"])
            if tr:
                tr["end"] = time.monotonic()
                tr["state"] = t
                tr["stats"] = m.get("stats")
        elif t == "error":
            print(f"  ✗ {m.get('message')}")
        elif t == "end":
            pass
    sock.close()
    finals = turns.pop("_final_at", [])
    for n, tr in sorted(turns.items()):
        pcm = b"".join(tr["audio"])
        dur = len(pcm) / 2 / tr["sr"] if tr["sr"] else 0.0
        ms = lambda x: f"{(x - tr['t']) * 1000:.0f} ms" if x else "—"   # noqa: E731
        print(f"\n▸ giliran {n} ({tr.get('state', '?')}): «{tr['user']}»\n  balasan: {tr['text'].strip()}")
        if speech_end and finals and n == 1:
            print(f"  akhir ucapan → final STT: {(finals[0] - speech_end) * 1000:.0f} ms" if finals[0] > speech_end
                  else "  final STT tiba sebelum aliran selesai (jeda di tengah klip)")
        print(f"  dari reply.start: token pertama {ms(tr['first_tok'])}, audio pertama {ms(tr['first_audio'])}, "
              f"selesai {ms(tr.get('end'))} | audio {dur:.2f} s")
        if pcm:
            out = f"/tmp/asisten_balasan_{n}.wav"
            with wave.open(out, "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(tr["sr"]); w.writeframes(pcm)
            print(f"  → {out}")
    return 0 if turns else 1


if __name__ == "__main__":
    sys.exit(main())
