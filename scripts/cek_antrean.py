#!/usr/bin/env python3
"""Uji antrean engine chat di server yang sedang berjalan (stdlib saja).

  python3 scripts/cek_antrean.py [--url http://127.0.0.1:8090] [--key …] [--pengguna 3] [--per 2] [--token 48]

1. Acuan: tiap pengguna mengirim promptnya sendiri SATU PER SATU (temperature 0) → jawaban acuan.
2. Serbu: semua pengguna mengirim --per request bersamaan (field OpenAI 'user' berbeda).
   Diperiksa: semua 200, jawaban identik dengan acuan (session cache tidak tercampur antar pengguna),
   urutan dilayani bergantian antar pengguna (adil), queue_ms tercatat.
3. Batas: kirim lebih banyak dari --queue-per-client dari satu pengguna → harus ada 429 + Retry-After.
Hasil: LULUS / GAGAL per bagian.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.request

PROMPTS = [
    "Sebutkan tiga nama buah tropis, satu kalimat saja.",
    "Apa ibu kota Jepang? Jawab singkat.",
    "Hitung 17 kali 3 dan jelaskan singkat.",
    "Sebutkan dua planet terdekat dengan matahari.",
    "Terjemahkan 'selamat pagi' ke bahasa Inggris.",
    "Apa warna langit saat cerah? Satu kalimat.",
]


def post(url, key, body, timeout=600):
    r = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    if key:
        r.add_header("Authorization", f"Bearer {key}")
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            j = json.loads(resp.read())
            return resp.status, j, None, time.monotonic() - t0
    except urllib.error.HTTPError as e:
        try:
            j = json.loads(e.read())
        except ValueError:
            j = {}
        return e.code, j, e.headers.get("Retry-After"), time.monotonic() - t0


def get(url, key, path):
    r = urllib.request.Request(url + path)
    if key:
        r.add_header("Authorization", f"Bearer {key}")
    with urllib.request.urlopen(r, timeout=10) as resp:
        return json.loads(resp.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--key", default=None)
    ap.add_argument("--pengguna", type=int, default=3)
    ap.add_argument("--per", type=int, default=2, help="request bersamaan per pengguna (≤ --queue-per-client)")
    ap.add_argument("--token", type=int, default=48)
    a = ap.parse_args()
    users = [f"uji-{i}" for i in range(a.pengguna)]
    body = lambda u, i: {"messages": [{"role": "user", "content": PROMPTS[(users.index(u) * a.per + i) % len(PROMPTS)]}],
                         "max_tokens": a.token, "temperature": 0, "seed": 7, "user": u}
    try:
        q0 = get(a.url, a.key, "/v1/metrics").get("queue")
    except Exception as exc:
        sys.exit(f"✗ server tidak terjangkau di {a.url}: {exc}")
    if not q0:
        sys.exit("✗ server ini belum punya antrean (/v1/metrics tanpa 'queue'); jalankan dari bihaba-next")
    lim = q0["limits"]
    print(f"▸ batas server: antrean {lim['max_queue']}, timeout {lim['timeout_s']} s, per klien {lim['per_client']}")
    ok_all = True

    # 1) acuan berurutan
    ref = {}
    t0 = time.monotonic()
    for u in users:
        for i in range(a.per):
            st, j, _, _ = post(a.url, a.key, body(u, i))
            if st != 200:
                sys.exit(f"✗ acuan gagal ({st}): {j}")
            ref[(u, i)] = j["choices"][0]["message"]["content"]
    t_seq = time.monotonic() - t0
    print(f"▸ acuan: {len(ref)} request berurutan dalam {t_seq:.1f} s")

    # 2) serbu bersamaan
    res, order, lock = {}, [], threading.Lock()

    def run(u, i):
        st, j, ra, dt = post(a.url, a.key, body(u, i))
        with lock:
            res[(u, i)] = (st, j, dt)
            order.append(u)
    ths = [threading.Thread(target=run, args=(u, i)) for i in range(a.per) for u in users]
    t0 = time.monotonic()
    for th in ths:                     # semua request pengguna 0 dulu, lalu 1, … (paling tidak adil kalau FIFO murni)
        th.start()
        time.sleep(0.02)
    for th in ths:
        th.join()
    t_par = time.monotonic() - t0
    bad = {k: v for k, v in res.items() if v[0] != 200}
    diff = [k for k, v in res.items() if v[0] == 200 and v[1]["choices"][0]["message"]["content"] != ref[k]]
    print(f"▸ serbu: {len(res)} request bersamaan dalam {t_par:.1f} s, urutan selesai: {' '.join(o[-1] for o in order)}")
    if bad:
        ok_all = False
        print(f"  ✗ {len(bad)} gagal: " + "; ".join(f"{k}: {v[0]} {v[1].get('error', {}).get('message')}" for k, v in bad.items()))
    if diff:
        ok_all = False
        print(f"  ✗ {len(diff)} jawaban BERBEDA dari acuan berurutan: {diff}")
        for k in diff[:2]:
            print(f"    acuan : {ref[k]!r}\n    serbu : {res[k][1]['choices'][0]['message']['content']!r}")
    # adil: dalam setiap jendela sepanjang jumlah pengguna, tiap pengguna muncul paling banyak sekali (toleransi 1 slot)
    longest, cur = 1, 1
    for x, y in zip(order, order[1:]):
        cur = cur + 1 if x == y else 1
        longest = max(longest, cur)
    fair = longest <= 2 if a.pengguna > 1 else True
    print(f"  {'✓' if not bad and not diff else '✗'} jawaban identik dengan acuan: {len(res) - len(bad) - len(diff)}/{len(res)}")
    print(f"  {'✓' if fair else '✗'} bergantian antar pengguna (deret terpanjang pengguna sama: {longest})")
    ok_all &= fair

    # 3) batas per klien → 429
    if lim["per_client"]:
        n = lim["per_client"] + 2
        out = []
        ths = [threading.Thread(target=lambda: out.append(post(a.url, a.key, dict(body(users[0], 0), max_tokens=16))))
               for _ in range(n)]
        for th in ths:
            th.start()
            time.sleep(0.02)
        for th in ths:
            th.join()
        n429 = [o for o in out if o[0] == 429]
        good = len(n429) >= 1 and all(o[2] and int(o[2]) >= 1 for o in n429) and all(o[0] in (200, 429) for o in out)
        print(f"  {'✓' if good else '✗'} batas per klien: {n} request dari satu pengguna → "
              f"{sum(o[0] == 200 for o in out)}×200, {len(n429)}×429"
              + (f" (Retry-After {n429[0][2]} s: {n429[0][1].get('error', {}).get('message')})" if n429 else ""))
        ok_all &= good

    q = get(a.url, a.key, "/v1/metrics")["queue"]
    print(f"▸ antrean: dilayani {q['served']}, tunggu p50 {q['wait_p50_ms']} ms / p95 {q['wait_p95_ms']} ms, "
          f"rata-rata pegang {q['hold_avg_s']} s, ditolak {q['queue_full']} penuh + {q['client_limit']} per klien + "
          f"{q['timeout']} timeout, {q['cancelled']} batal")
    print("LULUS" if ok_all else "GAGAL")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
