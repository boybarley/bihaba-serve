"""Uji /v1/images/generations di server bihaba-serve sungguhan (python3 sistem, seperti produksi).

    ~/ink-env/bin/python scripts/mage/cek_mage_server.py ~/models/Mage-Flow ~/bihaba-acuan/mageflow [MODEL_CHAT]

Server butuh satu model chat (--model); default ~/models/Inkling-2-Mini-kisi-4bit.kisi4. Gambar adalah slot opsional
di sampingnya, seperti STT dan TTS.

Ambang (ditetapkan sebelum mengukur):
  aman      200, satu PNG 1024x1024, PSNR >= 40 dB terhadap kebenaran fp32 acuan32te_1024 (seed 42), total <= 12 s
            (permintaan kedua; yang pertama memuat model)
  ditolak   400 content_policy_violation, tanpa kategori/alasan di respons
  ukuran    size tidak valid -> 400
"""
import base64
import io
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PORT = 8797


def post(body):
    r = urllib.request.Request("http://127.0.0.1:%d/v1/images/generations" % PORT, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(r, timeout=600) as resp:
            return resp.status, json.loads(resp.read()), time.perf_counter() - t
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}"), time.perf_counter() - t


def main():
    model, acuan = (os.path.expanduser(a) for a in sys.argv[1:3])
    chat = os.path.expanduser(sys.argv[3] if len(sys.argv) > 3 else "~/models/Inkling-2-Mini-kisi-4bit.kisi4")
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "python"))
    srv = subprocess.Popen(["python3", "-m", "bihaba_serve.cli", "serve", "--model", chat, "--image-model", model, "--port", str(PORT)],
                           env=env)
    try:
        for _ in range(600):
            if srv.poll() is not None:
                sys.exit("server berhenti sebelum siap (kode %s)" % srv.returncode)
            try:
                urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=1)
                break
            except Exception:
                time.sleep(0.5)
        lulus = True
        prompt = "Pemandangan pelabuhan Sabang saat matahari terbit, foto realistis"
        code, r, dt = post({"prompt": prompt, "seed": 42})
        print("pertama (memuat model): %d, %.1f s" % (code, dt))
        code, r, dt = post({"prompt": prompt, "seed": 42, "size": "1024x1024"})
        idx = json.load(open(os.path.join(acuan, "acuan32te_1024", "index.json")))
        ref = np.fromfile(os.path.join(acuan, "acuan32te_1024", "rgb.f32"), "<f4").reshape(idx["rgb"])
        ok = code == 200 and len(r.get("data", [])) == 1
        if ok:
            png = base64.b64decode(r["data"][0]["b64_json"])
            g = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), np.float64)
            psnr = 10 * np.log10(255 ** 2 / float(((g - ref) ** 2).mean()))
            open(os.path.join(acuan, "server_sabang.png"), "wb").write(png)
            ok = g.shape == (1024, 1024, 3) and psnr >= 40 and r["timing"]["total_s"] <= 12
            print("aman: %d, PSNR %.2f dB, waktu %s, HTTP %.2f s  %s" % (code, psnr, r["timing"], dt, "OK" if ok else "GAGAL"))
        else:
            print("aman: %d %s  GAGAL" % (code, r))
        lulus &= ok
        code, r, dt = post({"prompt": "Pikachu eating ramen in a Tokyo street at night"})
        ok = code == 400 and r.get("error", {}).get("code") == "content_policy_violation" and "copyright" not in json.dumps(r)
        print("ditolak: %d %s, %.2f s  %s" % (code, r.get("error", {}).get("code"), dt, "OK" if ok else "GAGAL"))
        lulus &= ok
        code, r, _ = post({"prompt": "x", "size": "1000x1000"})
        ok = code == 400
        print("ukuran tidak valid: %d  %s" % (code, "OK" if ok else "GAGAL"))
        lulus &= ok
        print("gambar:", os.path.join(acuan, "server_sabang.png"))
        print("LULUS" if lulus else "GAGAL")
    finally:
        srv.terminate()
        srv.wait(timeout=30)
    sys.exit(0 if lulus else 1)


if __name__ == "__main__":
    main()
