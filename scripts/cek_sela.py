#!/usr/bin/env python3
"""Uji preemption di server yang sedang berjalan (stdlib saja): chat panjang sedang berjalan, lalu masuk
(1) chat singkat dari pengguna lain dan (2) giliran asisten suara (teks). Diukur berapa lama yang baru masuk menunggu,
berapa jeda yang dirasakan chat panjang, dan apakah teks chat panjang tetap utuh.

  python3 scripts/cek_sela.py [--url http://127.0.0.1:8090] [--key …] [--token 400] [--tanpa-suara]

Giliran suara selalu boleh menyela chat (engine qwen35). Chat menyela chat hanya bila server dijalankan dengan
--queue-slice N (detik); tanpa itu chat singkat menunggu chat panjang selesai — itu juga dilaporkan.
Teks chat panjang dibandingkan dengan jalannya sendirian (temperature 0, tanpa seed): sama = lanjutan mulus. Tanpa seed
engine membawa estimasi spekulatif antar request, jadi beda di token nyaris-seri mungkin (dilaporkan, bukan gagal).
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
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cek_asr_live import frame, read_frame   # noqa: E402

PANJANG = "Tuliskan cerita pendek sekitar 300 kata tentang nelayan di Sabang yang menemukan botol berisi surat."


def hdrs(key):
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = f"Bearer {key}"
    return h


def chat_stream(url, key, content, max_tokens, user, out):
    """SSE: catat waktu tiap delta, teks, dan bihaba_stats terakhir."""
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 0,
            "stream": True, "user": user}
    r = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers=hdrs(key))
    out.update(times=[], text="", stats=None, t0=time.monotonic(), err=None)
    try:
        with urllib.request.urlopen(r, timeout=600) as resp:
            for raw in resp:
                line = raw.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                j = json.loads(line[6:])
                if "error" in j:
                    out["err"] = j["error"].get("message")
                    continue
                d = j["choices"][0]["delta"].get("content")
                if d:
                    out["times"].append(time.monotonic())
                    out["text"] += d
                if j.get("bihaba_stats"):
                    out["stats"] = j["bihaba_stats"]
    except urllib.error.HTTPError as e:
        out["err"] = f"HTTP {e.code}: {e.read()[:200]!r}"
    out["t1"] = time.monotonic()


def chat_once(url, key, content, max_tokens, user):
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 0, "user": user}
    r = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers=hdrs(key))
    t0 = time.monotonic()
    with urllib.request.urlopen(r, timeout=600) as resp:
        j = json.loads(resp.read())
    return time.monotonic() - t0, j


def voice_turn(url, key, text):
    """Satu giliran teks ke /v1/audio/assistant → (ms ke token pertama, ms ke audio pertama, stats) atau None."""
    u = urlsplit(url)
    sock = socket.create_connection((u.hostname, u.port or 80), timeout=120)
    k = base64.b64encode(os.urandom(16)).decode()
    path = "/v1/audio/assistant" + (f"?key={key}" if key else "")
    sock.sendall((f"GET {path} HTTP/1.1\r\nHost: {u.hostname}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                  f"Sec-WebSocket-Key: {k}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
    resp = b""
    while b"\r\n\r\n" not in resp:
        resp += sock.recv(4096)
    if b" 101 " not in resp.split(b"\r\n")[0] + b" ":
        sock.close()
        return None
    sock.sendall(frame(1, json.dumps({"type": "start", "language": "id"}).encode()))
    t0 = time.monotonic()
    sock.sendall(frame(1, json.dumps({"type": "text", "text": text}).encode()))
    first_tok = first_audio = None
    stats, queued = None, None
    while True:
        op, data = read_frame(sock)
        if op == 8:
            break
        if op == 2:
            continue
        m = json.loads(data)
        t = m.get("type")
        if t == "reply.queued":
            queued = m.get("position")
        elif t == "reply.delta" and first_tok is None:
            first_tok = time.monotonic()
        elif t == "audio" and first_audio is None:
            first_audio = time.monotonic()
        elif t in ("reply.done", "reply.cancelled"):
            stats = m.get("stats") or {}
            sock.sendall(frame(1, json.dumps({"type": "stop"}).encode()))
        elif t == "error":
            stats = {"error": m.get("message")}
            sock.sendall(frame(1, json.dumps({"type": "stop"}).encode()))
        elif t == "end":
            break
    sock.close()
    ms = lambda x: round((x - t0) * 1000) if x else None   # noqa: E731
    return {"first_tok_ms": ms(first_tok), "first_audio_ms": ms(first_audio), "stats": stats, "queued": queued}


def gaps(times):
    return max((b - a for a, b in zip(times, times[1:])), default=0.0) * 1000


def same_prefix(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--key", default=os.environ.get("BIHABA_API_KEY"))
    ap.add_argument("--token", type=int, default=400)
    ap.add_argument("--jeda", type=float, default=1.0, help="detik setelah chat panjang mulai, sebelum yang baru masuk")
    ap.add_argument("--tanpa-suara", action="store_true")
    a = ap.parse_args()
    try:
        m = json.loads(urllib.request.urlopen(urllib.request.Request(a.url + "/v1/metrics", headers=hdrs(a.key)),
                                              timeout=10).read())
    except Exception as exc:
        sys.exit(f"✗ server tidak terjangkau di {a.url}: {exc}")
    q = m.get("queue") or {}
    sl = (q.get("limits") or {}).get("slice_s")
    if sl is None:
        sys.exit("✗ server ini belum punya preemption (queue.limits.slice_s); jalankan dari bihaba-next")
    print(f"▸ server: --queue-slice {sl} s; model {m['models']['chat']}")
    ok = True

    # 0) acuan: chat panjang sendirian
    solo = {}
    chat_stream(a.url, a.key, PANJANG, a.token, "panjang", solo)
    if solo["err"]:
        sys.exit(f"✗ chat panjang gagal: {solo['err']}")
    t_solo = solo["t1"] - solo["t0"]
    n_solo = len(solo["times"])
    print(f"▸ sendirian: {t_solo:.1f} s, {n_solo} potongan teks, jeda antar-token terbesar {gaps(solo['times']):.0f} ms")

    def scenario(label, intruder):
        nonlocal ok
        res = {}
        th = threading.Thread(target=chat_stream, args=(a.url, a.key, PANJANG, a.token, "panjang", res))
        th.start()
        time.sleep(a.jeda)
        t_in = time.monotonic()
        info = intruder()
        t_in_done = time.monotonic()
        th.join()
        st = res.get("stats") or {}
        p = same_prefix(solo["text"], res["text"])
        utuh = res["text"] == solo["text"]
        print(f"\n▸ {label}")
        print(f"  {info}")
        print(f"  chat panjang: {res['t1'] - res['t0']:.1f} s (sendirian {t_solo:.1f}), disela {st.get('preempted', 0)}×, "
              f"jeda total {st.get('paused_ms', 0)} ms, jeda antar-token terbesar {gaps(res['times']):.0f} ms")
        sisa = max(0.0, res["t1"] - t_in)
        print(f"  yang baru masuk selesai {t_in_done - t_in:.2f} s setelah masuk (tanpa sela ia menunggu ±{sisa:.1f} s)")
        if res["err"]:
            ok = False
            print(f"  ✗ chat panjang error: {res['err']}")
        elif utuh:
            print("  ✓ teks chat panjang identik dengan jalannya sendirian")
        else:
            print(f"  ~ teks chat panjang berbeda mulai karakter {p} dari {len(solo['text'])} "
                  f"(tanpa seed: token nyaris-seri boleh beda) …{res['text'][max(0, p - 30):p + 30]!r}")
        return st

    # 1) chat singkat dari pengguna lain
    def intrude_chat():
        dt, j = chat_once(a.url, a.key, "Apa ibu kota Jepang? Jawab satu kata.", 16, "pendek")
        qm = (j.get("bihaba_stats") or {}).get("queue_ms")
        return f"chat singkat: total {dt * 1000:.0f} ms, antre {qm if qm is not None else '—'} ms"
    st1 = scenario("chat singkat masuk saat chat panjang berjalan", intrude_chat)
    if sl and not st1.get("preempted"):
        ok = False
        print("  ✗ --queue-slice aktif tetapi chat panjang tidak disela")

    # 2) giliran asisten suara
    if not a.tanpa_suara:
        holder = {}

        def intrude_voice():
            r = voice_turn(a.url, a.key, "Sebutkan satu warna pelangi.")
            holder["r"] = r
            if r is None:
                return "asisten suara tidak tersedia (server tanpa STT/TTS?) — dilewati"
            s = r["stats"] or {}
            return (f"giliran suara: token pertama {r['first_tok_ms']} ms, audio pertama {r['first_audio_ms']} ms, "
                    f"antre {s.get('queue_ms', '—')} ms" + (f" (posisi {r['queued']})" if r["queued"] else "")
                    + (f" ✗ {s['error']}" if s.get("error") else ""))
        st2 = scenario("giliran asisten suara masuk saat chat panjang berjalan", intrude_voice)
        r = holder.get("r")
        if r is not None:
            q_ms = (r["stats"] or {}).get("queue_ms")
            good = bool(st2.get("preempted")) and q_ms is not None and q_ms < 500
            print(f"  {'✓' if good else '✗'} suara menyela chat (disela {st2.get('preempted', 0)}×, antre {q_ms} ms < 500)")
            ok &= good
    mq = json.loads(urllib.request.urlopen(urllib.request.Request(a.url + "/v1/metrics", headers=hdrs(a.key)),
                                           timeout=10).read())["queue"]
    print(f"\n▸ antrean: dilayani {mq['served']}, disela {mq['preempted']}, batal {mq['cancelled']}")
    print("LULUS" if ok else "GAGAL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
