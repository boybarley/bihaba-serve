"""Gerbang engine chat: antrean berprioritas, adil, terbatas, dengan timeout (stdlib saja).

Satu engine = satu GPU stream, jadi request chat dilayani satu per satu. Gerbang ini menentukan SIAPA berikutnya:

- Prioritas: "voice" (giliran asisten suara) > "chat" > "background" (cadangan untuk pekerjaan latar nanti).
- Adil antar klien dalam prioritas yang sama: dari tiap klien hanya tiket tertuanya yang ikut bersaing, dan klien yang
  paling lama tidak dilayani menang (round-robin). Klien yang membanjiri tidak bisa memotong klien lain, dan klien yang
  mengirim satu per satu tidak bisa membuat klien lain kelaparan.
- Terbatas: antrean penuh, atau satu klien sudah punya terlalu banyak request → Busy (HTTP 429) dengan Retry-After.
- Timeout: menunggu lebih lama dari batas → Busy (HTTP 503).
- Batal: bila cancelled() bernilai benar selama menunggu (klien putus / barge-in), tiket dibuang tanpa memakai engine.
- Preemption (1.8.6.dev1): bila tiket berprioritas lebih tinggi menunggu — atau, dengan slice_s > 0, klien lain
  berprioritas sama menunggu dan pemegang sudah memegang ≥ slice_s — should_yield(tk) benar. Pemegang yang bisa
  berhenti di batas token (daemon) memanggil resume_wait(tk): slot dilepas, tiketnya kembali ke antrean di depan
  kelasnya, lalu menunggu giliran lagi. Pemegang yang tidak bisa disela cukup mengabaikannya.

Biaya: satu Condition; antrean berisi paling banyak max_queue tiket, jadi pemilihan linear sudah sangat murah.
"""
from __future__ import annotations

import itertools
import math
import threading
import time
from collections import deque
from contextlib import contextmanager

PRIO = {"voice": 0, "chat": 1, "background": 2}
POLL_S = 0.25                    # selang cek batal/timeout selama menunggu (pembebasan slot membangunkan langsung)


class Busy(Exception):
    """Ditolak sebelum memakai engine. status: 429 (penuh / batas klien) atau 503 (timeout menunggu)."""

    def __init__(self, status: int, code: str, message: str, retry_after: int):
        super().__init__(message)
        self.status, self.code, self.message, self.retry_after = status, code, message, retry_after


class Cancelled(Exception):
    """Pemilik tiket membatalkan selama menunggu (klien putus, barge-in)."""


class Ticket:
    __slots__ = ("seq", "prio", "client", "t0", "wait_ms", "g0", "held_s", "resumed", "yields")

    def __init__(self, seq: int, prio: int, client: str):
        self.seq, self.prio, self.client, self.t0 = seq, prio, client, time.monotonic()
        self.wait_ms = 0.0
        self.g0 = 0.0           # awal pegangan sekarang
        self.held_s = 0.0       # total pegangan sebelum disela
        self.resumed = False    # disela → kembali di depan kelasnya
        self.yields = 0


class EngineGate:
    def __init__(self, max_queue: int = 16, timeout_s: float = 120.0, per_client: int = 4, slice_s: float = 0.0):
        self.max_queue = max_queue        # 0 = tanpa batas
        self.timeout_s = timeout_s        # 0 = tanpa batas
        self.per_client = per_client      # request (antre + berjalan) per klien; 0 = tanpa batas
        self.slice_s = slice_s            # >0: chat panjang disela tiap slice_s bila klien lain berprioritas sama menunggu
        self._cv = threading.Condition()
        self._q: list[Ticket] = []
        self._seq = itertools.count()
        self._holder: Ticket | None = None
        self._owner: int | None = None    # thread pemegang (reentran: sesi bersarang di thread sama tidak macet)
        self._depth = 0
        self._served_at: dict[str, float] = {}
        self._hold_ewma: float | None = None
        self._waits: deque = deque(maxlen=500)
        self.counts = {"served": 0, "queue_full": 0, "client_limit": 0, "timeout": 0, "cancelled": 0, "preempted": 0}

    # ── pemilihan ──────────────────────────────────────────────────────────────────────────────
    def _next(self) -> Ticket | None:
        if not self._q:
            return None
        best = min(t.prio for t in self._q)
        heads: dict[str, Ticket] = {}
        for t in self._q:                                   # _q urut seq → yang pertama per klien = tertua
            if t.prio == best and t.client not in heads:
                heads[t.client] = t
        return min(heads.values(), key=lambda t: (not t.resumed, self._served_at.get(t.client, 0.0), t.seq))

    def _position(self, tk: Ticket) -> int:
        """Perkiraan posisi (1 = berikutnya): tiket berprioritas lebih tinggi atau sama yang lebih tua."""
        return 1 + sum(1 for t in self._q if t is not tk and (t.prio, t.seq) < (tk.prio, tk.seq))

    def _retry_after(self, ahead: int) -> int:
        hold = self._hold_ewma or 5.0
        return max(1, min(300, math.ceil(hold * (ahead + 1))))

    # ── masuk / keluar ────────────────────────────────────────────────────────────────────────
    @contextmanager
    def slot(self, prio: str = "chat", client: str | None = None, cancelled=None, on_queued=None):
        me = threading.get_ident()
        with self._cv:
            if self._owner == me:                           # reentran
                self._depth += 1
                reent = True
            else:
                reent = False
        if reent:
            try:
                yield self._holder
            finally:
                with self._cv:
                    self._depth -= 1
            return
        tk = self._enter(PRIO.get(prio, PRIO["chat"]), client or "-", cancelled, on_queued)
        try:
            yield tk
        finally:
            self._leave(tk)

    def _enter(self, prio: int, client: str, cancelled, on_queued) -> Ticket:
        with self._cv:
            tk = Ticket(next(self._seq), prio, client)
            if self._holder is None and not self._q:        # jalur cepat: engine kosong
                return self._grant(tk)
            mine = sum(1 for t in self._q if t.client == client) + (self._holder is not None
                                                                    and self._holder.client == client)
            if self.per_client and mine >= self.per_client:
                self.counts["client_limit"] += 1
                raise Busy(429, "client_limit", f"terlalu banyak request bersamaan dari klien ini "
                           f"(batas {self.per_client}); tunggu yang berjalan selesai", self._retry_after(len(self._q)))
            if self.max_queue and len(self._q) >= self.max_queue:
                self.counts["queue_full"] += 1
                raise Busy(429, "queue_full", f"server sibuk: antrean penuh ({self.max_queue} request menunggu)",
                           self._retry_after(len(self._q)))
            self._q.append(tk)
            pos = self._position(tk)
        if on_queued is not None:
            try:
                on_queued(pos)
            except Exception:
                pass
        deadline = tk.t0 + self.timeout_s if self.timeout_s else None
        with self._cv:
            try:
                while True:
                    if self._holder is None and self._next() is tk:
                        self._q.remove(tk)
                        return self._grant(tk)
                    if cancelled is not None and cancelled():
                        self.counts["cancelled"] += 1
                        raise Cancelled()
                    now = time.monotonic()
                    if deadline is not None and now >= deadline:
                        self.counts["timeout"] += 1
                        raise Busy(503, "queue_timeout", f"server sibuk: menunggu giliran lebih dari "
                                   f"{self.timeout_s:.0f} s", self._retry_after(self._position(tk)))
                    self._cv.wait(POLL_S if deadline is None else max(0.0, min(POLL_S, deadline - now)))
            except BaseException:
                if tk in self._q:
                    self._q.remove(tk)
                    self._cv.notify_all()                   # bisa jadi tiket lain kini terdepan
                raise

    def _grant(self, tk: Ticket) -> Ticket:
        tk.g0 = time.monotonic()
        first = tk.yields == 0
        if first:
            tk.wait_ms = (tk.g0 - tk.t0) * 1000.0
            self._waits.append(tk.wait_ms)
        tk.resumed = False
        self._holder, self._owner, self._depth = tk, threading.get_ident(), 0
        return tk

    # ── preemption ────────────────────────────────────────────────────────────────────────────
    def should_yield(self, tk: Ticket) -> bool:
        """Dipanggil pemegang per token (murah): ada yang lebih berhak memakai engine sekarang?"""
        with self._cv:
            if self._holder is not tk or not self._q:
                return False
            if any(t.prio < tk.prio for t in self._q):
                return True
            return bool(self.slice_s) and time.monotonic() - tk.g0 >= self.slice_s and \
                any(t.prio == tk.prio and t.client != tk.client for t in self._q)

    def resume_wait(self, tk: Ticket, cancelled=None) -> None:
        """Pemegang melepas engine sementara lalu menunggu giliran lagi. Tanpa timeout: request
        ini sudah dilayani sebagian. Melempar Cancelled bila cancelled() benar selama menunggu (slot tidak dipegang)."""
        with self._cv:
            if self._holder is not tk:
                return
            now = time.monotonic()
            tk.held_s += now - tk.g0
            # Disela oleh prioritas lebih tinggi → kembali di depan kelasnya. Disela oleh slice → giliran round-robin
            # biasa (dianggap baru dilayani), agar klien lain berprioritas sama benar-benar mendapat giliran.
            tk.resumed = any(t.prio < tk.prio for t in self._q)
            if not tk.resumed:
                self._served_at[tk.client] = now
            tk.yields += 1
            self.counts["preempted"] += 1
            self._holder, self._owner = None, None
            self._q.append(tk)
            self._cv.notify_all()
            try:
                while not (self._holder is None and self._next() is tk):
                    if cancelled is not None and cancelled():
                        self.counts["cancelled"] += 1
                        raise Cancelled()
                    self._cv.wait(POLL_S)
                self._q.remove(tk)
                self._grant(tk)
            except BaseException:
                if tk in self._q:
                    self._q.remove(tk)
                    self._cv.notify_all()
                raise

    def _leave(self, tk: Ticket) -> None:
        with self._cv:
            if self._holder is not tk:              # dibatalkan saat menunggu lanjutan: slot bukan miliknya lagi
                return
            held_s = tk.held_s + time.monotonic() - tk.g0
            self._holder, self._owner = None, None
            self.counts["served"] += 1
            self._served_at[tk.client] = time.monotonic()
            if len(self._served_at) > 1024:                 # batasi memori: buang klien yang paling lama diam
                for k, _ in sorted(self._served_at.items(), key=lambda kv: kv[1])[:512]:
                    del self._served_at[k]
            self._hold_ewma = held_s if self._hold_ewma is None else 0.8 * self._hold_ewma + 0.2 * held_s
            self._cv.notify_all()

    @property
    def busy(self) -> bool:
        """Engine chat sedang dipegang (tanpa kunci: cukup untuk keputusan heuristik seperti anggaran partial STT)."""
        return self._holder is not None

    @property
    def queued(self) -> int:
        return len(self._q)

    # ── status ────────────────────────────────────────────────────────────────────────────────
    def snapshot(self) -> dict:
        from .metrics import _pct
        now = time.monotonic()
        with self._cv:
            h = self._holder
            q = [{"prio": next(k for k, v in PRIO.items() if v == t.prio), "client": t.client,
                  "wait_s": round(now - t.t0, 1)} for t in sorted(self._q, key=lambda t: (t.prio, t.seq))]
            waits = list(self._waits)
            out = {"busy": h is not None, "queued": len(q), "queue": q[:32],
                   "running": None if h is None else {"prio": next(k for k, v in PRIO.items() if v == h.prio),
                                                      "client": h.client,
                                                      "held_s": round(h.held_s + now - h.g0, 1), "yields": h.yields},
                   "limits": {"max_queue": self.max_queue, "timeout_s": self.timeout_s, "per_client": self.per_client,
                              "slice_s": self.slice_s},
                   "hold_avg_s": round(self._hold_ewma, 2) if self._hold_ewma is not None else None,
                   **self.counts}
        out["wait_p50_ms"], out["wait_p95_ms"] = _pct(waits, 0.5), _pct(waits, 0.95)
        return out
