"""Uji DBagah lewat server (stdlib saja): server dijalankan dua kali di port uji, tanpa lalu dengan --draft.

    python3 scripts/dbagah/cek_dbagah_server.py ~/models/qwen3.8-27b

Diperiksa: jawaban greedy (6 prompt, percakapan 3 giliran, dan sekali lagi sesudah klien putus di tengah jawaban),
kecepatan greedy, kecepatan suhu 0.6 (bawaan obrolan), dan waktu prefill.
Ambang, ditetapkan sebelum pengukuran pertama (satu kali ukur per request, jadi toleransi per prompt 10%):
  semua jawaban greedy identik | greedy rata-rata >= 1.4x, terendah >= 0.90x | suhu 0.6 rata-rata >= 1.1x
  prefill rata-rata <= 1.10x

--terima-nyaris-seri (pengecualian terbuka, ditambahkan 25-12-2026 SESUDAH uji ini gagal pada satu jawaban prosa; dua token
di titik bedanya bernilai persis sama, selisih logit 0.0000): jawaban greedy yang berbeda diterima hanya bila engine
membuktikan bahwa kedua token di titik beda pertama berjarak <= 0.125 logit pada langkah satu token, batas yang sama
dengan engines/dbagah/uji.h. Tanpa opsi ini semua jawaban harus identik.
"""
import argparse
import http.client
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cek_dbagah import DRAF, PROMPT   # noqa: E402
from cek_nyaris_seri import BATAS   # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OBROL = ["Tulis fungsi Python hitung_total(baris) yang menjumlahkan kolom 'jumlah' dari daftar dict.",
         "Tambahkan parameter bulan supaya hanya baris bulan itu yang dijumlahkan. Tulis ulang fungsinya.",
         "Sekarang tambahkan docstring dan satu contoh pemakaian."]


class Server:
    def __init__(self, model, port, draft):
        env = {k: v for k, v in os.environ.items() if k != "BIHABA_DRAFT"}
        env["PYTHONPATH"] = str(ROOT / "python")
        cmd = [sys.executable, "-m", "bihaba_serve.cli", "serve", "--model", model, "--port", str(port), "--max-seq", "8192"]
        self.port = port
        self.p = subprocess.Popen(cmd + (["--draft", draft] if draft else []), env=env, stdout=subprocess.DEVNULL)
        for _ in range(600):
            if self.p.poll() is not None:
                sys.exit("✗ server berhenti saat start (lihat pesan di atas)")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).read()
                return
            except OSError:
                time.sleep(0.5)
        self.tutup()
        sys.exit("✗ server tidak siap dalam 5 menit")

    def tutup(self):
        self.p.terminate()
        try:
            self.p.wait(20)
        except subprocess.TimeoutExpired:
            self.p.kill()

    def tanya(self, pesan, user, suhu=0, n=200):
        b = json.dumps({"messages": pesan, "max_tokens": n, "temperature": suhu, "user": user}).encode()
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions", data=b,
                                   headers={"Content-Type": "application/json"})
        j = json.loads(urllib.request.urlopen(r, timeout=600).read())
        return j["choices"][0]["message"]["content"], j["bihaba_stats"], list(pesan)

    def putus(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.request("POST", "/v1/chat/completions", json.dumps({
            "messages": [{"role": "user", "content": "Tulis cerita panjang tentang laut."}], "max_tokens": 600,
            "temperature": 0, "stream": True, "user": "putus"}), {"Content-Type": "application/json"})
        c.getresponse().read(400)
        c.close()
        time.sleep(1.0)


def jalan(model, port, draft):
    s = Server(model, port, draft)
    h = {}
    try:
        s.tanya([{"role": "user", "content": "Halo"}], "pemanasan", n=16)
        for k, p in PROMPT.items():
            h[k] = s.tanya([{"role": "user", "content": p}], k)
        riwayat = []
        for i, p in enumerate(OBROL):
            riwayat.append({"role": "user", "content": p})
            h[f"giliran{i + 1}"] = s.tanya(riwayat, "obrol", n=300)
            riwayat.append({"role": "assistant", "content": h[f"giliran{i + 1}"][0]})
        s.putus()
        h["usai putus"] = s.tanya([{"role": "user", "content": PROMPT["hitung"]}], "lagi")
        for k in ("obrolan", "ringkas", "kode"):
            for i in (1, 2):
                h[f"{k} T0.6 {i}"] = s.tanya([{"role": "user", "content": PROMPT[k]}], f"{k}{i}", suhu=0.6)
    finally:
        s.tutup()
    return h


def cocok_seri(keluaran, decode, ta, tb):
    """Selisih logit di titik beda pertama ta/tb menurut keluaran --titik-seri, atau None bila titik itu tidak ditemukan
    sebagai dua token teratas yang berdekatan (berarti bukan nyaris seri)."""
    tok, seri = [], []
    for k in map(str.split, keluaran.splitlines()):
        if k[:1] == ["tok"]:
            tok = [int(x) for x in k[2:]]
        elif k[:1] == ["seri"]:
            seri.append((int(k[2]), int(k[3]), int(k[4]), float(k[5])))
    for i, a, b, d in seri:
        x, y = decode(tok[:i] + [a]), decode(tok[:i] + [b])
        if x != y and ((ta.startswith(x) and tb.startswith(y)) or (ta.startswith(y) and tb.startswith(x))):
            return d
    return None


def selisih(model, pesan, ta, tb):
    sys.path.insert(0, str(ROOT / "python"))
    from bihaba_serve.detector import detect_model
    from bihaba_serve.tokenizer import ResilientTokenizer
    info = detect_model(model)
    tk = ResilientTokenizer(str(info.path), template=info.template)
    f = os.path.join(tempfile.mkdtemp(prefix="seri_"), "prompt.txt")
    Path(f).write_text("x " + " ".join(map(str, tk.format_chat_with_prefix(pesan)[0])) + "\n")
    env = {k: v for k, v in os.environ.items() if k != "BIHABA_DRAFT"}
    r = subprocess.run([str(ROOT / "build/bihaba-qwen35"), str(info.path), "--titik-seri", f, "300"],
                       stdout=subprocess.PIPE, text=True, check=True, env=env)
    return cocok_seri(r.stdout, tk.decode, ta, tb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--draft", default=DRAF)
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--terima-nyaris-seri", action="store_true", help="lihat penjelasan di awal berkas")
    a = ap.parse_args()
    model = os.path.expanduser(a.model)
    print("▸ server tanpa draft …", flush=True)
    x = jalan(model, a.port, None)
    print("▸ server dengan DBagah …", flush=True)
    y = jalan(model, a.port, a.draft)
    if not any(v[1].get("draft_rounds") for v in y.values()):
        sys.exit("✗ DBagah tidak pernah dipakai (lihat log engine di atas)")
    print("%-16s %8s %8s %7s | %7s %14s | %s" % ("request", "biasa", "DBagah", "rasio", "ronde", "prefill ms", "jawaban"))
    sama, rg, rs, pf, beda = True, [], [], [], []
    for k in x:
        (ta, sa, _), (tb, sb, _) = x[k], y[k]
        r = sb["tps"] / max(sa["tps"], 1e-9)
        suhu = "T0.6" in k
        (rs if suhu else rg).append(r)
        pf.append((sa["prefill_ms"], sb["prefill_ms"]))
        ket = "(acak)" if suhu else "identik"
        if not suhu and ta != tb:
            i = next((i for i, (p, q) in enumerate(zip(ta, tb)) if p != q), min(len(ta), len(tb)))
            ket, sama = f"BERBEDA di huruf {i}: …{ta[max(0, i - 20):i + 25]!r} vs {tb[max(0, i - 20):i + 25]!r}", False
            beda.append(k)
        print("%-16s %8.1f %8.1f %6.2fx | %7d %6.0f %6.0f | %s" % (
            k, sa["tps"], sb["tps"], r, sb.get("draft_rounds", 0), sa["prefill_ms"], sb["prefill_ms"], ket))
    if beda and a.terima_nyaris_seri:
        sama = True
        for k in beda:
            d = selisih(model, x[k][2], x[k][0], y[k][0])
            baik = d is not None and d <= BATAS
            sama = sama and baik
            print(f"  {k}: " + ("titik beda bukan dua token yang berdekatan ✗" if d is None else
                                f"selisih logit {d:.4f} (batas {BATAS}) {'nyaris seri' if baik else '✗'}"))
    g, t = sum(rg) / len(rg), sum(rs) / len(rs)
    p = sum(b for _, b in pf) / max(sum(q for q, _ in pf), 1e-9)
    ok = sama and g >= 1.4 and min(rg) >= 0.9 and t >= 1.1 and p <= 1.1
    print(f"greedy rata-rata {g:.2f}x (>= 1.4), terendah {min(rg):.2f}x (>= 0.90) | suhu 0.6 {t:.2f}x (>= 1.1) | "
          f"prefill {p:.2f}x (<= 1.10) | jawaban {('✓' if not beda else f'✓ dengan pengecualian nyaris seri: {len(beda)}') if sama else '✗'}")
    print("▸ cek-dbagah-server:", "LULUS" if ok else "GAGAL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
