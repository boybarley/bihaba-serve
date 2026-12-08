#!/usr/bin/env python3
"""Uji STT live: alirkan WAV 16 kHz ke ws://…/v1/audio/live secepat mikrofon, catat event dan latensinya.

  python3 scripts/cek_asr_live.py ~/bihaba-acuan/asr/id_30s.wav [--url ws://127.0.0.1:8099/v1/audio/live]
        [--strategy segment|stream] [--final exact|fast] [--tanpa-awalan] [--language id] [--kali 1.0] [--key KUNCI]

--kali: kecepatan aliran relatif waktu nyata (1.0 = seperti mikrofon; 4 = empat kali lebih cepat).
Dilaporkan: tiap partial/final dengan waktu terima relatif awal aliran, latensi final = waktu terima − akhir segmen
(detik audio), WER gabungan final terhadap teks acuan klip (banding_asr.py) bila klipnya dikenal.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import socket
import struct
import sys
import threading
import time
import wave
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import banding_asr as B   # noqa: E402


def frame(op: int, data: bytes) -> bytes:
    mask, n = os.urandom(4), len(data)
    head = bytes([0x80 | op]) + (bytes([0x80 | n]) if n < 126 else
                                 (bytes([0x80 | 126]) + struct.pack(">H", n) if n < 65536 else bytes([0x80 | 127]) + struct.pack(">Q", n)))
    return head + mask + bytes(b ^ mask[i & 3] for i, b in enumerate(data))


def read_frame(sock) -> tuple[int, bytes]:
    def rd(n):
        b = b""
        while len(b) < n:
            c = sock.recv(n - len(b))
            if not c:
                raise ConnectionError("koneksi ditutup")
            b += c
        return b
    h = rd(2)
    op, ln = h[0] & 0x0F, h[1] & 0x7F
    if ln == 126:
        ln = struct.unpack(">H", rd(2))[0]
    elif ln == 127:
        ln = struct.unpack(">Q", rd(8))[0]
    return op, rd(ln)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--url", default="ws://127.0.0.1:8099/v1/audio/live")
    ap.add_argument("--strategy", default="stream")
    ap.add_argument("--language", default=None)
    ap.add_argument("--final", default="exact", choices=["exact", "fast"],
                    help="exact: final di-decode ulang penuh; fast: final memakai awalan yang sudah disepakati partial")
    ap.add_argument("--tanpa-awalan", action="store_true", help="partial di-decode penuh (perilaku lama), untuk banding")
    ap.add_argument("--kali", type=float, default=1.0)
    ap.add_argument("--key", default=os.environ.get("BIHABA_API_KEY"))
    a = ap.parse_args()
    with wave.open(a.wav, "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, "WAV harus 16 kHz mono PCM16"
        raw = w.readframes(w.getnframes())
    dur = len(raw) / 32000
    u = urlsplit(a.url)
    sock = socket.create_connection((u.hostname, u.port or 80), timeout=120)
    k = base64.b64encode(os.urandom(16)).decode()
    path = u.path + (f"?key={a.key}" if a.key else "")
    sock.sendall((f"GET {path} HTTP/1.1\r\nHost: {u.hostname}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                  f"Sec-WebSocket-Key: {k}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
    resp = b""
    while b"\r\n\r\n" not in resp:
        resp += sock.recv(4096)
    if b" 101 " not in resp.split(b"\r\n", 1)[0] + b" ":
        print(resp.decode("latin-1", "replace"))
        return 1
    start = {"type": "start", "strategy": a.strategy, "final": a.final, "agree": not a.tanpa_awalan}
    if a.language:
        start["language"] = a.language
    sock.sendall(frame(1, json.dumps(start).encode()))
    print("▸", json.loads(read_frame(sock)[1]))

    t0 = time.perf_counter()
    events, done = [], threading.Event()

    def reader():
        try:
            while True:
                op, data = read_frame(sock)
                if op == 8:
                    break
                ev = json.loads(data)
                ev["_t"] = time.perf_counter() - t0
                events.append(ev)
                if ev["type"] == "final":
                    lat = ev["_t"] - ev["end"] / a.kali
                    print(f"  {ev['_t']:6.2f} s  FINAL  seg {ev['segment']:<3} [{ev['start']:6.2f}–{ev['end']:6.2f}] "
                          f"latensi {lat:+.2f} s, {ev.get('ms', '?')} ms (awalan {ev.get('forced', 0)} kar) | {ev['text'][:80]!r}")
                elif ev["type"] == "partial":
                    print(f"  {ev['_t']:6.2f} s  partial seg {ev['segment']:<3} {ev.get('ms', '?'):>4} ms "
                          f"(awalan {ev.get('forced', 0):>3} kar) | {ev['text'][-60:]!r}")
                elif ev["type"] in ("end", "error"):
                    print(f"  {ev['_t']:6.2f} s  {ev['type'].upper()}" + (f": {ev.get('message')}" if ev["type"] == "error" else ""))
        finally:
            done.set()

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    step = 6400   # 200 ms
    for i in range(0, len(raw), step):
        target = t0 + (i / 32000) / a.kali
        delay = target - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        sock.sendall(frame(2, raw[i:i + step]))
    t_send = time.perf_counter() - t0
    sock.sendall(frame(1, json.dumps({"type": "stop"}).encode()))
    done.wait(300)
    sock.close()
    finals = [e for e in events if e["type"] == "final"]
    end = next((e for e in events if e["type"] == "end"), None)
    text = end["text"] if end else " ".join(e["text"] for e in finals)
    lats = [e["_t"] - e["end"] / a.kali for e in finals if e["end"] / a.kali <= t_send]
    print(f"\n▸ audio {dur:.1f} s dialirkan dalam {t_send:.1f} s (×{a.kali}) | {len(finals)} final, "
          f"{sum(e['type'] == 'partial' for e in events)} partial | latensi final median "
          f"{sorted(lats)[len(lats) // 2]:.2f} s, maks {max(lats):.2f} s" if lats else "")
    nama = Path(a.wav).stem
    ref = B.TEKS[nama][2] if nama in B.TEKS else (B.kalimat_panjang(nama[:2], 60) if nama in ("id_5m", "en_5m") else "")
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else None   # noqa: E731
    pm = [e["ms"] for e in events if e["type"] == "partial" and "ms" in e]
    fm = [e["ms"] for e in finals if "ms" in e]
    if pm or fm:
        print(f"▸ waktu transkripsi: partial median {med(pm)} ms (maks {max(pm) if pm else None}), "
              f"final median {med(fm)} ms (maks {max(fm) if fm else None}) | final={a.final}")
    for jenis in ("partial", "final"):   # rincian engine: encoder (+mel), prefill, decode, jumlah token teks
        es = [e for e in events if e["type"] == jenis and e.get("decode_ms") is not None]
        if es:
            print(f"  {jenis:<7} median: encoder {med([e['enc_ms'] for e in es]):.0f} ms, prefill {med([e['prefill_ms'] for e in es]):.0f} ms, "
                  f"decode {med([e['decode_ms'] for e in es]):.0f} ms ({med([e['tokens'] for e in es])} token)")
    if ref:
        print(f"▸ WER gabungan final: {B.wer(ref, text):.1f}%")
    print(f"▸ teks: {text[:300]!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
