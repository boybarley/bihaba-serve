"""Metrik server untuk mode server Web Console dan `/v1/metrics` (stdlib saja, ringan).

Setiap request /v1/* dicatat sekali saat selesai: endpoint, status, durasi, dan bila ada model, token masuk/keluar,
waktu ke token/audio pertama (TTFT). Simpanan: penghitung total per endpoint + ring buffer RECENT entri terakhir +
durasi per endpoint (PER_EP terakhir) untuk p50/p95. Biaya per request: satu kunci, beberapa penjumlahan, satu append
— mikrodetik. Ringkasan dihitung hanya saat /v1/metrics diminta.
"""
from __future__ import annotations

import os
import subprocess
import threading
import time
from collections import deque

RECENT = 200
PER_EP = 500


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return round(s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))], 1)


class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.started = time.time()
        self.total = 0
        self.errors = 0
        self.active = 0
        self.tokens_in = 0
        self.tokens_out = 0
        self.recent: deque = deque(maxlen=RECENT)
        self.ep: dict[str, dict] = {}

    def begin(self, method: str, path: str) -> dict:
        with self.lock:
            self.active += 1
        return {"t": time.time(), "m": time.monotonic(), "method": method, "path": path}

    def end(self, tok: dict, status: int, model: str | None = None, tokens_in: int | None = None,
            tokens_out: int | None = None, ttft_ms: float | None = None, tps: float | None = None,
            queue_ms: float | None = None) -> None:
        ms = (time.monotonic() - tok["m"]) * 1000.0
        err = not (100 <= int(status or 0) < 400)
        rec = {"t": round(tok["t"], 3), "method": tok["method"], "path": tok["path"], "status": int(status or 0),
               "ms": round(ms, 1), "model": model, "tokens_in": tokens_in, "tokens_out": tokens_out,
               "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None, "tps": tps,
               "queue_ms": round(queue_ms, 1) if queue_ms is not None else None}
        with self.lock:
            self.active = max(0, self.active - 1)
            self.total += 1
            self.errors += err
            self.tokens_in += int(tokens_in or 0)
            self.tokens_out += int(tokens_out or 0)
            self.recent.append(rec)
            e = self.ep.get(tok["path"])
            if e is None:
                e = self.ep[tok["path"]] = {"count": 0, "errors": 0, "ms": deque(maxlen=PER_EP),
                                            "ttft": deque(maxlen=PER_EP), "tps": deque(maxlen=PER_EP)}
            e["count"] += 1
            e["errors"] += err
            if not err:
                e["ms"].append(ms)
                if ttft_ms is not None:
                    e["ttft"].append(ttft_ms)
                if tps:
                    e["tps"].append(float(tps))

    def summary(self, n_recent: int = 50) -> dict:
        now = time.time()
        with self.lock:
            recent = list(self.recent)
            eps = {k: {"count": v["count"], "errors": v["errors"], "ms": list(v["ms"]), "ttft": list(v["ttft"]),
                       "tps": list(v["tps"])} for k, v in self.ep.items()}
            out = {"uptime_s": round(now - self.started, 1), "requests_total": self.total, "errors_total": self.errors,
                   "active": self.active, "tokens_in_total": self.tokens_in, "tokens_out_total": self.tokens_out}
        out["rpm_1m"] = sum(1 for r in recent if now - r["t"] <= 60)
        out["rpm_15m"] = round(sum(1 for r in recent if now - r["t"] <= 900) / 15.0, 1)
        out["endpoints"] = {
            k: {"count": v["count"], "errors": v["errors"], "p50_ms": _pct(v["ms"], 0.5), "p95_ms": _pct(v["ms"], 0.95),
                "ttft_p50_ms": _pct(v["ttft"], 0.5), "ttft_p95_ms": _pct(v["ttft"], 0.95),
                "tps_avg": round(sum(v["tps"]) / len(v["tps"]), 1) if v["tps"] else None}
            for k, v in sorted(eps.items(), key=lambda kv: -kv[1]["count"])}
        out["recent"] = list(reversed(recent[-n_recent:]))
        return out


def process_rss(pids: list[int]) -> dict[int, int]:
    """RSS (byte) per PID lewat satu panggilan `ps` (macOS & Linux); {} bila gagal."""
    pids = [int(p) for p in pids if p]
    if not pids:
        return {}
    try:
        out = subprocess.run(["ps", "-o", "pid=,rss=", "-p", ",".join(map(str, pids))],
                             capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    res = {}
    for line in out.splitlines():
        a = line.split()
        if len(a) == 2 and a[0].isdigit() and a[1].isdigit():
            res[int(a[0])] = int(a[1]) * 1024
    return res


def engine_processes(pool) -> list[dict]:
    """Proses engine yang hidup per slot (chat / stt / tts) + RSS-nya, ditambah proses server ini."""
    items = []
    act = getattr(pool, "active", None)
    if act is not None and getattr(act, "proc", None) is not None:
        items.append(("chat", act.model_name, act.proc.pid))
    asr = getattr(pool, "asr", None)
    if asr is not None and getattr(getattr(asr, "d", None), "proc", None) is not None:
        items.append(("stt", asr.info.name, asr.d.proc.pid))
    tts = getattr(pool, "tts", None)
    proc = getattr(getattr(tts, "backend", None), "proc", None)
    if tts is not None and proc is not None:
        items.append(("tts", tts.name, proc.pid))
    items.append(("server", "bihaba-serve (Python)", os.getpid()))
    rss = process_rss([p for _, _, p in items])
    return [{"slot": s, "name": n, "pid": p, "rss_bytes": rss.get(p)} for s, n, p in items]
