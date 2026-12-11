"""STT live lewat WebSocket `/v1/audio/live` (stdlib saja: handshake & framing RFC 6455 ditulis di sini).

Protokol (satu sesi = satu koneksi):
  klien → {"type":"start","language":"id","prompt":"…","strategy":"segment"|"stream","silence_ms":500,
            "max_segment_s":12,"final":"exact"|"fast","agree":true}   (opsional)
  klien → frame biner: PCM 16-bit little-endian mono 16 kHz, potongan berapa saja (disarankan 100–200 ms)
  klien → {"type":"stop"}   (sisa audio ditranskripsi, lalu "end")
  server → {"type":"ready","model":…,"sample_rate":16000}
  server → {"type":"partial","segment":n,"text":…,"stable":…,"ms":…}  (strategy "stream": teks sementara; "stable" =
            awal teks yang sudah disepakati dua partial berturut-turut dan tidak akan berubah lagi di partial berikutnya)
  server → {"type":"final","segment":n,"text":…,"start":s,"end":s,"language":…}
  server → {"type":"end","text":<semua final>} | {"type":"error","message":…}

Segmentasi di server (semua klien berperilaku sama): energi per frame 20 ms terhadap lantai derau adaptif; ucapan
dimulai setelah 60 ms di atas ambang (dengan 200 ms sebelum onset ikut disimpan) dan berakhir setelah `silence_ms`
hening. Segmen lebih dari LIVE_MAX detik dipotong di titik paling hening (asr.quietest). Strategi "segment" = tingkat 1
(final per jeda); "stream" = tingkat 2 di tingkat API: segmen terbuka ditranskripsi ulang tiap PARTIAL_EVERY detik selama
pekerja sedang menganggur. Streaming inkremental (kesepakatan lokal): kata awal yang sama pada dua partial berturut-turut
disepakati dan dipaksakan sebagai awal transkrip partial berikutnya, sehingga decoder hanya menulis lanjutannya — decode
(token demi token) adalah bagian termahal, prefill awalan murah. "final":"fast" memakai awalan itu juga untuk final.
"""
from __future__ import annotations

import array
import base64
import hashlib
import json
import math
import os
import queue
import struct
import tempfile
import threading
import time
from pathlib import Path

from .asr import SAMPLE_RATE, AsrError, quietest, write_pcm16

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
FRAME = 320                 # 20 ms
LIVE_MAX = 12.0             # detik per segmen live sebelum dipotong paksa (start: "max_segment_s"); 20 s terlalu
                            # lama untuk teks live bila pembicara tidak berhenti (uji: final pertama +2.1–3.2 s)
PARTIAL_EVERY = 0.8         # detik antar teks sementara (strategy "stream")
# 1.8.6.dev2: anggaran GPU untuk partial selama engine chat sibuk (cek_beban, M1 Max, Bihaba MoE: satu pembicara
# menurunkan decode chat pengguna lain 20% — partial ±300 ms GPU tiap 0,8 s ≈ 27% waktu GPU). Saat chat berjalan, jarak
# antar partial = max(PARTIAL_EVERY, biaya partial terakhir / PARTIAL_BUDGET). Final, VAD dan barge-in tidak berubah;
# hanya teks berjalan di layar yang lebih jarang diperbarui ketika ada chat. Engine kosong → tetap tiap 0,8 s.
PARTIAL_BUDGET = float(os.environ.get("BIHABA_PARTIAL_BUDGET", "0.10"))
MAX_MSG = 4 * 1024 * 1024   # batas satu pesan WebSocket


def ws_accept(key: str) -> str:
    return base64.b64encode(hashlib.sha1((key + WS_GUID).encode()).digest()).decode()


class WsClosed(Exception):
    pass


class WsConn:
    """Satu koneksi WebSocket server-side di atas rfile/wfile BaseHTTPRequestHandler."""

    def __init__(self, rfile, wfile):
        self.r, self.w = rfile, wfile
        self.wlock = threading.Lock()
        self.closed = False

    def _read(self, n: int) -> bytes:
        b = self.r.read(n)
        if b is None or len(b) < n:
            raise WsClosed()
        return b

    def recv(self) -> tuple[int, bytes]:
        """→ (opcode, payload) untuk pesan teks (1) / biner (2) lengkap; ping dijawab, close → WsClosed."""
        parts, op0 = [], None
        while True:
            h = self._read(2)
            fin, op = h[0] & 0x80, h[0] & 0x0F
            masked, ln = h[1] & 0x80, h[1] & 0x7F
            if ln == 126:
                ln = struct.unpack(">H", self._read(2))[0]
            elif ln == 127:
                ln = struct.unpack(">Q", self._read(8))[0]
            if ln > MAX_MSG:
                self.close(1009)
                raise WsClosed()
            mask = self._read(4) if masked else b"\0\0\0\0"
            data = bytearray(self._read(ln))
            if masked:
                for i in range(len(data)):
                    data[i] ^= mask[i & 3]
            if op == 8:
                self.close(1000)
                raise WsClosed()
            if op == 9:
                self._send(10, bytes(data))
                continue
            if op == 10:
                continue
            if op in (1, 2):
                op0, parts = op, [bytes(data)]
            elif op == 0 and op0 is not None:
                parts.append(bytes(data))
            if fin and op0 is not None:
                return op0, b"".join(parts)

    @staticmethod
    def _frame(op: int, data: bytes) -> bytes:
        n = len(data)
        head = bytes([0x80 | op]) + (bytes([n]) if n < 126 else
                                     (bytes([126]) + struct.pack(">H", n) if n < 65536 else bytes([127]) + struct.pack(">Q", n)))
        return head + data

    def _send(self, op: int, data: bytes) -> None:
        self._send_many([(op, data)])

    def _send_many(self, frames: list[tuple[int, bytes]]) -> None:
        """Beberapa frame berurutan tanpa disela benang lain (mis. header JSON audio + PCM-nya)."""
        with self.wlock:
            if self.closed:
                return
            try:
                self.w.write(b"".join(self._frame(op, d) for op, d in frames))
                self.w.flush()
            except OSError:
                self.closed = True

    def send_json(self, obj: dict) -> None:
        self._send(1, json.dumps(obj, ensure_ascii=False).encode())

    def send_json_bytes(self, obj: dict, data: bytes) -> None:
        """Pesan JSON lalu frame biner miliknya, berdempetan."""
        self._send_many([(1, json.dumps(obj, ensure_ascii=False).encode()), (2, data)])

    def close(self, code: int = 1000) -> None:
        if not self.closed:
            self._send(8, struct.pack(">H", code))
            self.closed = True


def agreed_words(prev: list[str], cur: list[str]) -> int:
    """Kesepakatan lokal (LocalAgreement-2): jumlah kata awal yang sama pada dua hipotesis berturut-turut. Kata
    terakhir hipotesis terbaru tidak pernah disepakati (audio bisa terpotong di tengah kata)."""
    k = 0
    for a, b in zip(prev, cur):
        if a != b:
            break
        k += 1
    return min(k, max(0, len(cur) - 1))


def _vad_energy(pcm: array.array, f0: int) -> float:
    s = 0
    for x in pcm[f0:f0 + FRAME:2]:
        s += x * x
    return math.sqrt(s / (FRAME // 2))


class LiveSession:
    def __init__(self, ws: WsConn, asr, opts: dict, engine_busy=None):
        self.ws, self.asr = ws, asr
        self.engine_busy = engine_busy      # callable → engine chat sedang dipakai? (anggaran partial)
        self.partial_cost = 0.0             # detik transkripsi partial terakhir
        self.language = opts.get("language") or None
        self.context = opts.get("prompt") or None
        self.strategy = "stream" if opts.get("strategy") == "stream" else "segment"
        # "fast": final segmen memakai teks yang sudah disepakati partial sebagai awalan paksa (hanya sisanya di-decode);
        # "exact" (bawaan): final di-decode ulang penuh, sama persis dengan jalur file.
        self.final_mode = "fast" if opts.get("final") == "fast" else "exact"
        self.agree = opts.get("agree", True) is not False      # false: partial selalu di-decode penuh (banding A/B)
        self.agree_sid, self.committed, self.prev_words, self.seg_lang = -1, "", [], None
        self.silence_frames = max(5, int(int(opts.get("silence_ms", 500)) / 20))
        self.max_seg = min(30.0, max(4.0, float(opts.get("max_segment_s", LIVE_MAX))))
        self.buf = array.array("h")        # audio sejak `base` (indeks sampel absolut)
        self.base = 0
        self.pos = 0                        # frame berikutnya yang belum diperiksa (indeks absolut)
        self.noise = None
        self.speech_start = None            # indeks absolut awal segmen terbuka
        self.above = self.silent = self.voiced = 0
        self.seg_id = 0
        self.finals: list[str] = []
        self.jobs: "queue.Queue[tuple | None]" = queue.Queue()
        self.busy = threading.Event()
        self.last_partial = 0.0
        self.on_final = None                # kait opsional (asisten suara): on_final(teks, bahasa)
        self.on_speech = None               # kait opsional: ucapan baru sudah ≥ 300 ms (barge-in)
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()

    # ── pekerja transkripsi ──
    def _transcribe(self, pcm: array.array, prefix: str | None = None, language: str | None = None) -> dict:
        with tempfile.TemporaryDirectory(prefix="bihaba-live-") as td:
            wav = Path(td) / "seg.wav"
            write_pcm16(wav, pcm)
            kw = {"prefix": prefix} if prefix else {}
            return self.asr.transcribe_wav16k(wav, language=language or self.language, context=self.context, **kw)

    def _prefix_for(self, sid: int, kind: str) -> tuple[str | None, str | None]:
        """(awalan paksa, bahasa) untuk job ini; awalan hanya bila bahasa sudah diketahui dan segmennya sama."""
        if sid != self.agree_sid:
            self.agree_sid, self.committed, self.prev_words, self.seg_lang = sid, "", [], None
        lang = self.language or self.seg_lang
        use = (self.agree and self.strategy == "stream" and self.committed and lang
               and (kind == "partial" or self.final_mode == "fast"))
        return (self.committed if use else None), lang

    def _work(self) -> None:
        while True:
            job = self.jobs.get()
            if job is None:
                return
            kind, sid, pcm, t0, t1 = job
            self.busy.set()
            try:
                prefix, lang = self._prefix_for(sid, kind)
                ts = time.monotonic()
                r = self._transcribe(pcm, prefix, lang if prefix else None)
                ms = round((time.monotonic() - ts) * 1000)
                if kind == "partial":
                    self.partial_cost = ms / 1000.0
                st = r.get("stats") or {}
                brk = {"enc_ms": st.get("audio_ms"), "prefill_ms": st.get("prefill_ms"), "decode_ms": st.get("ms"),
                       "tokens": st.get("tokens")}   # rincian dari engine: encoder+mel, prefill, decode
                if kind == "final":
                    if not self.language and r.get("language"):
                        self.language = r["language"]          # bahasa segmen pertama dipakai seterusnya
                    if r["text"]:
                        self.finals.append(r["text"])
                    self.ws.send_json({"type": "final", "segment": sid, "text": r["text"], "start": round(t0, 2),
                                       "end": round(t1, 2), "language": r.get("language") or self.language,
                                       "ms": ms, "forced": len(prefix or ""), **brk})
                    if self.on_final and r["text"]:
                        self.on_final(r["text"], r.get("language") or self.language)
                elif sid == self.seg_id and self.speech_start is not None:   # partial basi dibuang
                    self.seg_lang = self.seg_lang or r.get("language")
                    words = r["text"].split()
                    k = agreed_words(self.prev_words, words)
                    if k > len(self.committed.split()):
                        self.committed = " ".join(words[:k])
                    self.prev_words = words
                    self.ws.send_json({"type": "partial", "segment": sid, "text": r["text"], "stable": self.committed,
                                       "ms": ms, "forced": len(prefix or ""), **brk})
            except AsrError as exc:
                self.ws.send_json({"type": "error", "message": str(exc)})
            finally:
                self.busy.clear()

    # ── segmentasi ──
    def _emit(self, end: int) -> None:
        s0 = self.speech_start
        if s0 is not None and self.voiced >= 15:          # ≥ 300 ms ucapan; lebih pendek = derau
            pcm = self.buf[s0 - self.base:end - self.base]
            self.jobs.put(("final", self.seg_id, pcm, s0 / SAMPLE_RATE, end / SAMPLE_RATE))
        self.seg_id += 1
        self.speech_start = None
        self.voiced = self.silent = self.above = 0
        keep = max(0, end - self.base - 10 * FRAME)       # sisakan 200 ms sebagai pra-onset segmen berikutnya
        del self.buf[:keep]
        self.base += keep

    def feed(self, data: bytes) -> None:
        a = array.array("h")
        a.frombytes(data[: len(data) // 2 * 2])
        self.buf.extend(a)
        end_abs = self.base + len(self.buf)
        while self.pos + FRAME <= end_abs:
            e = _vad_energy(self.buf, self.pos - self.base)
            if self.noise is None:
                self.noise = e
            thr = max(300.0, self.noise * 3.0)
            if self.speech_start is None:
                if e > thr:
                    self.above += 1
                    if self.above >= 3:
                        self.speech_start = max(self.base, self.pos - 12 * FRAME)   # 3 frame onset + 200 ms
                        self.voiced, self.silent = self.above, 0
                else:
                    self.above = 0
                    self.noise = 0.95 * self.noise + 0.05 * e
                    keep = max(0, self.pos - self.base - 10 * FRAME)
                    if keep > 5 * SAMPLE_RATE:                 # hening panjang: buang audio lama
                        del self.buf[:keep]
                        self.base += keep
            else:
                if e > thr:
                    self.voiced += 1
                    self.silent = 0
                    if self.voiced == 15 and self.on_speech:   # ≥ 300 ms ucapan (bukan batuk/klik): barge-in
                        self.on_speech()
                else:
                    self.silent += 1
                    if self.silent >= self.silence_frames:
                        self._emit(self.pos + FRAME)
                        self.pos += FRAME
                        continue
                if self.pos - self.speech_start > self.max_seg * SAMPLE_RATE:   # terlalu panjang: potong di titik hening
                    lo = self.pos - self.base - int(min(4.0, self.max_seg / 3) * SAMPLE_RATE)
                    cut = quietest(self.buf, max(0, lo), self.pos - self.base) + self.base
                    self._emit(cut)
                    self.speech_start, self.voiced = cut, 15
            self.pos += FRAME
        if (self.strategy == "stream" and self.speech_start is not None and not self.busy.is_set()
                and self.jobs.empty() and time.monotonic() - self.last_partial >= self._partial_every()
                and end_abs - self.speech_start >= SAMPLE_RATE):
            self.last_partial = time.monotonic()
            pcm = self.buf[self.speech_start - self.base:]
            self.jobs.put(("partial", self.seg_id, pcm, 0.0, 0.0))

    def _partial_every(self) -> float:
        """Jarak antar partial: PARTIAL_EVERY, atau lebih jarang selama engine chat sibuk (anggaran GPU)."""
        if self.engine_busy is None or PARTIAL_BUDGET <= 0 or not self.partial_cost:
            return PARTIAL_EVERY
        try:
            busy = self.engine_busy()
        except Exception:
            busy = False
        if not busy:
            return PARTIAL_EVERY
        return max(PARTIAL_EVERY, self.partial_cost / PARTIAL_BUDGET)

    def finish(self, send_end: bool = True) -> None:
        if self.speech_start is not None:
            self.voiced = max(self.voiced, 15)
            self._emit(self.base + len(self.buf))
        self.jobs.put(None)
        self.worker.join()
        if send_end:
            self.ws.send_json({"type": "end", "text": " ".join(self.finals)})


def serve_live(ws: WsConn, asr, engine_busy=None) -> None:
    """Loop satu koneksi: pesan teks = kontrol, biner = audio."""
    sess = None
    asr.users = getattr(asr, "users", 0) + 1   # selama sesi terbuka, slot STT tidak dilepas pemantau idle
    try:
        while True:
            op, data = ws.recv()
            if op == 1:
                try:
                    msg = json.loads(data.decode("utf-8", "replace"))
                except ValueError:
                    ws.send_json({"type": "error", "message": "pesan kontrol harus JSON"})
                    continue
                t = msg.get("type")
                if t == "start" and sess is None:
                    sess = LiveSession(ws, asr, msg, engine_busy)
                    ws.send_json({"type": "ready", "model": asr.info.name, "sample_rate": SAMPLE_RATE,
                                  "strategy": sess.strategy})
                elif t == "stop":
                    if sess:
                        sess.finish()
                        sess = None
                    else:
                        ws.send_json({"type": "end", "text": ""})
                    ws.close(1000)
                    return
            elif op == 2:
                if sess is None:   # audio tanpa "start": pakai default
                    sess = LiveSession(ws, asr, {}, engine_busy)
                    ws.send_json({"type": "ready", "model": asr.info.name, "sample_rate": SAMPLE_RATE,
                                  "strategy": sess.strategy})
                sess.feed(data)
    except WsClosed:
        if sess:
            sess.jobs.put(None)
    finally:
        asr.users = max(0, getattr(asr, "users", 1) - 1)
