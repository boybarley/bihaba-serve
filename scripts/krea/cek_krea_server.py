"""Krea 2 di samping model chat besar, lewat server sungguhan. Berat: dua gambar 1024x1024, sekitar 7 menit.

    python3 scripts/krea/cek_krea_server.py ~/models/krea2 ~/models/Bihaba-bagus-pakai --top-k 4

Argumen sesudah kedua model diteruskan ke `serve`. BIHABA_IMAGE_REST=0 di depannya: chat tidak diistirahatkan (pembanding).

Ambang (ditetapkan sebelum mengukur; acuan: 159.6 s per gambar dari teks tanpa model chat):
  gambar   dua prompt berbeda, keduanya 200; gambar pertama DiT + VAE <= 184 s (1.15x). Gambar kedua sengaja disela satu
           chat, jadi waktunya hanya dilaporkan
  chat     jawaban greedy sama persis sebelum, saat, dan sesudah menggambar; yang saat menggambar selesai <= 60 s
"""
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


def chat():
    c, r, dt = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Sebutkan tiga kota di Aceh dan satu ciri khasnya."}],
                                             "temperature": 0, "max_tokens": 80})
    return (r["choices"][0]["message"]["content"] if c == 200 else "GALAT %d %s" % (c, r)), dt


def langkah():
    try:
        j = json.loads(urllib.request.urlopen(URL + "/v1/services", timeout=5).read())
        p = next((x for x in j["data"] if x.get("slot") == "image"), {}).get("progress") or {}
        return p.get("step", 0) if p.get("phase") == "draw" else 0
    except Exception:
        return 0


def main() -> int:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    krea, model = (os.path.expanduser(a) for a in sys.argv[1:3])
    env = dict(os.environ, PYTHONPATH=str(ROOT / "python"), BIHABA_SERVE_HOME=str(ROOT), BIHABA_SHADER_DIR=str(ROOT / "build"))
    srv = subprocess.Popen([sys.executable, "-m", "bihaba_serve.cli", "serve", "--model", model, "--image-model", krea, "--port", str(PORT),
                            *sys.argv[3:]], env=env)
    ok = True
    try:
        for _ in range(600):
            if srv.poll() is not None:
                sys.exit("✗ server berhenti sebelum siap (kode %s)" % srv.returncode)
            try:
                urllib.request.urlopen(URL + "/health", timeout=1)
                break
            except Exception:
                time.sleep(0.5)
        awal, dt = chat()
        print("chat sebelum: %.1f s" % dt, flush=True)
        ok &= not awal.startswith("GALAT")
        for i, prompt in enumerate(("Pelabuhan Sabang saat matahari terbit, foto realistis", "Secangkir kopi Gayo di meja kayu, cahaya pagi")):
            h = []
            th = threading.Thread(target=lambda: h.append(post("/v1/images/generations", {"prompt": prompt, "seed": 42 + i, "size": "1024x1024"})))
            th.start()
            if i == 1:                                     # chat di tengah gambar kedua
                while th.is_alive() and langkah() < 3:
                    time.sleep(1)
                j, dt = chat()
                lulus = j == awal and dt <= 60
                ok &= lulus
                print("chat saat menggambar: %.1f s, %s  %s" % (dt, "sama" if j == awal else "BERBEDA", "OK" if lulus else "GAGAL"), flush=True)
            th.join()
            c, r, dt = h[0] if h else (0, "tidak ada jawaban", 0.0)
            t = r.get("timing", {}) if c == 200 else {}
            gambar_s = t.get("dit_s", 1e9) + t.get("vae_s", 0)
            lulus = c == 200 and (gambar_s <= 184 or i == 1)            # gambar kedua disela chat: waktunya dilaporkan
            ok &= lulus
            print("gambar %d: %s, %.1f s, %s  %s" % (i + 1, c, dt, t or r, "OK" if lulus else "GAGAL"), flush=True)
            if c == 200:
                f = Path(tempfile.gettempdir()) / ("krea_server_%d.png" % (i + 1))
                f.write_bytes(base64.b64decode(r["data"][0]["b64_json"]))
                print("   ", f)
        akhir, dt = chat()
        ok &= akhir == awal
        print("chat sesudah: %.1f s, %s" % (dt, "sama" if akhir == awal else "BERBEDA"))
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
