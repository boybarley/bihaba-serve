"""Krea 2 di samping model chat besar, lewat server sungguhan. Berat: dua gambar, 1024x1024 sekitar 7 menit, 512x512 sekitar 3.

    python3 scripts/krea/cek_krea_server.py ~/models/krea2 ~/models/Bihaba-bagus-pakai --top-k 4 [--ukuran 512x512]

Argumen lain diteruskan ke `serve`. BIHABA_IMAGE_REST=0 di depannya: chat tidak diistirahatkan (pembanding).

Ambang (ditetapkan sebelum mengukur; acuan: 159.6 s per gambar dari teks tanpa model chat):
  gambar   dua prompt berbeda, keduanya 200. Pada 1024x1024 gambar pertama DiT + VAE <= 184 s (1.15x)
  kontrol  satu percakapan greedy tiga giliran, diulang tiga kali dari state kosong TANPA gambar: jawaban harus sama persis.
           Kalau tidak, uji ini tidak bisa menyimpulkan apa pun dan dinyatakan GAGAL
  chat     percakapan yang sama, giliran 1 sebelum, 2 saat, dan 3 sesudah menggambar: sama persis dengan kontrol, giliran 2 dan 3
           memakai ulang cache (KV selamat dari istirahat), giliran 2 selesai <= 60 s. Diuji pada kedua gambar

Percobaan pertama (2026-12-25) tidak punya kontrol: ia membandingkan permintaan dingin dengan permintaan yang memakai cache,
sementara lebar spekulasi menyesuaikan diri antar permintaan. Keduanya mengubah pembagian langkah, dan pada logit yang nyaris seri
juga jawabannya. Karena itu di sini spekulasi dimatikan (--spec 0) dan setiap percakapan mulai dari state kosong.
"""
import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PORT = 8796
URL = "http://127.0.0.1:%d" % PORT


def post(path, body, timeout=1200):
    r = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read()), time.perf_counter() - t
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}"), time.perf_counter() - t


TANYA = ("Sebutkan tiga kota di Aceh dan satu ciri khasnya.", "Mana yang paling cocok untuk pencinta kopi, dan kenapa?",
         "Ringkas jawabanmu dalam satu kalimat.")


def giliran(riwayat):
    """Tambahkan pertanyaan berikut dan jawabannya ke riwayat -> (jawaban, detik, token yang dipakai ulang)."""
    riwayat.append({"role": "user", "content": TANYA[len(riwayat) // 2]})
    c, r, dt = post("/v1/chat/completions", {"messages": riwayat, "temperature": 0, "max_tokens": 80, "user": "uji"})
    if c != 200:
        raise RuntimeError("chat %d: %s" % (c, r))
    j = r["choices"][0]["message"]["content"]
    riwayat.append({"role": "assistant", "content": j})
    return j, dt, int((r.get("bihaba_stats") or {}).get("reused") or 0)


def kosongkan():
    c, r, _ = post("/v1/state/clear", {})
    if c != 200:
        raise RuntimeError("state/clear %d: %s" % (c, r))


def langkah():
    try:
        j = json.loads(urllib.request.urlopen(URL + "/v1/services", timeout=5).read())
        p = next((x for x in j["data"] if x.get("slot") == "image"), {}).get("progress") or {}
        return p.get("step", 0) if p.get("phase") == "draw" else 0
    except Exception:
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("krea")
    ap.add_argument("chat")
    ap.add_argument("--ukuran", default="1024x1024")
    a, lain = ap.parse_known_args()
    env = dict(os.environ, PYTHONPATH=str(ROOT / "python"), BIHABA_SERVE_HOME=str(ROOT), BIHABA_SHADER_DIR=str(ROOT / "build"))
    srv = subprocess.Popen([sys.executable, "-m", "bihaba_serve.cli", "serve", "--model", os.path.expanduser(a.chat), "--image-model",
                            os.path.expanduser(a.krea), "--port", str(PORT), *lain, "--spec", "0"], env=env)
    ok = True

    def nilai(teks, lulus):
        nonlocal ok
        ok &= bool(lulus)
        print("%s  %s" % (teks, "OK" if lulus else "GAGAL"), flush=True)
    try:
        for _ in range(600):
            if srv.poll() is not None:
                sys.exit("✗ server berhenti sebelum siap (kode %s)" % srv.returncode)
            try:
                urllib.request.urlopen(URL + "/health", timeout=1)
                break
            except Exception:
                time.sleep(0.5)
        kontrol = []
        for _ in range(3):
            kosongkan()
            h = []
            kontrol.append([giliran(h) for _ in TANYA])
        acuan = [g[0] for g in kontrol[0]]
        nilai("kontrol (tanpa gambar, 3 kali): %s" % ("sama" if all([g[0] for g in k] == acuan for k in kontrol) else "BERBEDA"),
              all([g[0] for g in k] == acuan for k in kontrol))
        for i, prompt in enumerate(("Pelabuhan Sabang saat matahari terbit, foto realistis", "Secangkir kopi Gayo di meja kayu, cahaya pagi")):
            kosongkan()
            h, hasil = [], []
            g = [giliran(h)]
            th = threading.Thread(target=lambda: hasil.append(post("/v1/images/generations", {"prompt": prompt, "seed": 42 + i, "size": a.ukuran})))
            th.start()
            while th.is_alive() and langkah() < 3:
                time.sleep(0.5)
            tengah = th.is_alive()
            g.append(giliran(h))
            th.join()
            g.append(giliran(h))
            c, r, dt = hasil[0] if hasil else (0, "tidak ada jawaban", 0.0)
            t = r.get("timing", {}) if c == 200 else {}
            cepat = a.ukuran != "1024x1024" or i > 0 or t.get("dit_s", 1e9) + t.get("vae_s", 0) <= 184
            nilai("gambar %d: %s, %.1f s, %s" % (i + 1, c, dt, t or r), c == 200 and cepat)
            for k, nama in enumerate(("sebelum", "saat", "sesudah")):
                j, dt, ulang = g[k]
                sama = j == acuan[k]
                nilai("  chat %s: %.1f s, cache %d token, %s" % (nama, dt, ulang, "sama" if sama else "BERBEDA"),
                      sama and (k == 0 or ulang > 0) and (k != 1 or (tengah and dt <= 60)))
                if not sama:
                    print("    kontrol: %r\n    dapat  : %r" % (acuan[k], j))
            if c == 200:
                f = Path(tempfile.gettempdir()) / ("krea_server_%d.png" % (i + 1))
                f.write_bytes(base64.b64decode(r["data"][0]["b64_json"]))
                print("   ", f)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=30)
        except subprocess.TimeoutExpired:
            srv.kill()
    print("LULUS" if ok else "GAGAL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
